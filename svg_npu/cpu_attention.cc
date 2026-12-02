// SPDX-License-Identifier: Apache-2.0
// Single-query decode attention over the decoder's BF16 K/V cache, streamed in
// 1024-row spans. Scores become FP32 span numerators and normalizers, and only
// the final weighted division is rounded to BF16, so a long live prefix never
// sums already-rounded BF16 attention outputs.
//
// Geometry is the decoder's internal contract, not a generic attention API:
// 10 heads x 128, one live query row, cache capacity up to 32768. K/V rows
// past the live length are neither read nor written.

#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include <immintrin.h>
#include <omp.h>

namespace {

constexpr int kHeads = 10;
constexpr int kDim = 128;
constexpr int kBlock = 1024;   // rows per span
constexpr int kStride = kDim + 2;   // (max, mass, p[128]) per span
constexpr int kLanes = 16;
constexpr float kScale = 0.08838834764831845f;   // 1 / sqrt(128)

#if defined(__GNUC__)
#define SVG_AVX512 __attribute__((target("avx512f,avx512bw,avx512bf16,fma")))
#else
#define SVG_AVX512
#endif

// Round-to-nearest-even for the one place a float becomes BF16. The bias
// carries a full-mantissa NaN into the sign bit, so the exponent-all-ones
// encodings are truncated instead: infinity stays infinity and a NaN whose
// mantissa sits below bit 16 keeps at least one mantissa bit.
uint16_t round_bf16(float value) {
    const uint32_t bits = std::bit_cast<uint32_t>(value);
    const uint16_t top = static_cast<uint16_t>(bits >> 16);
    if ((bits & 0x7f800000u) == 0x7f800000u) {
        return static_cast<uint16_t>(top | ((bits & 0x007fffffu) != 0 && (top & 0x007fu) == 0));
    }
    const uint32_t bias = 0x7fffu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>((bits + bias) >> 16);
}

// The FP32 value a BF16 pattern denotes, so a rounded weight can drive the
// FP32 vector FMA without a second conversion.
inline float bf16_value(uint16_t bits) {
    return std::bit_cast<float>(static_cast<uint32_t>(bits) << 16);
}

// Four unaligned 32-BF16 loads per 128-wide dot product, pairwise into FP32.
SVG_AVX512 inline float dot_bf16_128(const uint16_t* a, const uint16_t* b) {
    __m512 acc = _mm512_dpbf16_ps(_mm512_setzero_ps(),
                                  (__m512bh)_mm512_loadu_si512(a + 0),
                                  (__m512bh)_mm512_loadu_si512(b + 0));
    acc = _mm512_dpbf16_ps(acc, (__m512bh)_mm512_loadu_si512(a + 32),
                           (__m512bh)_mm512_loadu_si512(b + 32));
    acc = _mm512_dpbf16_ps(acc, (__m512bh)_mm512_loadu_si512(a + 64),
                           (__m512bh)_mm512_loadu_si512(b + 64));
    acc = _mm512_dpbf16_ps(acc, (__m512bh)_mm512_loadu_si512(a + 96),
                           (__m512bh)_mm512_loadu_si512(b + 96));
    return _mm512_reduce_add_ps(acc) * kScale;
}

// 32 BF16 -> two 16-lane FP32 vectors: zero-extend the bits, then shift them
// into the FP32 high half instead of converting value by value.
SVG_AVX512 inline void widen_bf16_32(const uint16_t* src, __m512* low, __m512* high) {
    const __m512i bits = _mm512_loadu_si512(src);
    const __m512i lo = _mm512_cvtepu16_epi32(_mm512_castsi512_si256(bits));
    const __m512i hi = _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(bits, 1));
    *low = _mm512_castsi512_ps(_mm512_slli_epi32(lo, 16));
    *high = _mm512_castsi512_ps(_mm512_slli_epi32(hi, 16));
}

// Flattened (head, span) tasks over one team per call: each task streams its
// own K/V rows once and leaves FP32 partials behind.
SVG_AVX512 __attribute__((noinline)) void attention_spans(
        const uint16_t* q, const uint16_t* k, const uint16_t* v, uint16_t* out,
        int capacity, int length, int threads) {
    const int spans = (length + kBlock - 1) / kBlock;
    const size_t row_bytes = static_cast<size_t>(kDim);
    const size_t head_stride = static_cast<size_t>(capacity) * row_bytes;
    const int lanes = kDim / kLanes;
    std::vector<float> scratch(static_cast<size_t>(kHeads) * spans * kStride, 0.0f);

#pragma omp parallel for schedule(static) num_threads(threads)
    for (int task = 0; task < kHeads * spans; ++task) {
        const int head = task / spans;
        const int span = task - head * spans;
        const int first = span * kBlock;
        const int count = length - first < kBlock ? length - first : kBlock;
        const uint16_t* q_row = q + static_cast<size_t>(head) * row_bytes;
        const size_t base = static_cast<size_t>(head) * head_stride
                            + static_cast<size_t>(first) * row_bytes;
        const uint16_t* k_row = k + base;
        const uint16_t* v_row = v + base;

        float scores[kBlock];
        float top = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < count; ++i) {
            const float score = dot_bf16_128(q_row, k_row + static_cast<size_t>(i) * row_bytes);
            scores[i] = score;
            top = score > top ? score : top;
        }

        __m512 p[kDim / kLanes];
        for (int lane = 0; lane < lanes; ++lane) p[lane] = _mm512_setzero_ps();
        float mass = 0.0f;
        for (int i = 0; i < count; ++i) {
            const float weight = std::exp(scores[i] - top);
            mass += weight;
            // Weights carry BF16 precision, as the control's flash path does;
            // the mass stays FP32, so only the numerator is rounded.
            const __m512 broadcast = _mm512_set1_ps(bf16_value(round_bf16(weight)));
            const uint16_t* row = v_row + static_cast<size_t>(i) * row_bytes;
            for (int chunk = 0; chunk < kDim / 32; ++chunk) {
                __m512 lo, hi;
                widen_bf16_32(row + chunk * 32, &lo, &hi);
                p[chunk * 2] = _mm512_fmadd_ps(broadcast, lo, p[chunk * 2]);
                p[chunk * 2 + 1] = _mm512_fmadd_ps(broadcast, hi, p[chunk * 2 + 1]);
            }
        }

        float* slot = scratch.data() + static_cast<size_t>(task) * kStride;
        slot[0] = top;
        slot[1] = mass;
        for (int lane = 0; lane < lanes; ++lane) {
            _mm512_storeu_ps(slot + 2 + lane * kLanes, p[lane]);
        }
    }

    // Ascending spans per head, rescaled to the head's overall max, then one
    // division and one rounding for the whole head.
    float values[kDim];
    for (int head = 0; head < kHeads; ++head) {
        const float* base = scratch.data() + static_cast<size_t>(head) * spans * kStride;
        float top = -std::numeric_limits<float>::infinity();
        for (int span = 0; span < spans; ++span) {
            const float span_top = base[static_cast<size_t>(span) * kStride];
            top = span_top > top ? span_top : top;
        }
        __m512 numerator[kDim / kLanes];
        for (int lane = 0; lane < lanes; ++lane) numerator[lane] = _mm512_setzero_ps();
        float mass = 0.0f;
        for (int span = 0; span < spans; ++span) {
            const float* slot = base + static_cast<size_t>(span) * kStride;
            const float weight = std::exp(slot[0] - top);
            mass += weight * slot[1];
            const __m512 broadcast = _mm512_set1_ps(weight);
            for (int lane = 0; lane < lanes; ++lane) {
                numerator[lane] = _mm512_fmadd_ps(
                        broadcast, _mm512_loadu_ps(slot + 2 + lane * kLanes), numerator[lane]);
            }
        }
        const __m512 divisor = _mm512_set1_ps(mass);
        for (int lane = 0; lane < lanes; ++lane) {
            _mm512_storeu_ps(values + lane * kLanes, _mm512_div_ps(numerator[lane], divisor));
        }
        uint16_t* destination = out + static_cast<size_t>(head) * row_bytes;
        for (int d = 0; d < kDim; ++d) destination[d] = round_bf16(values[d]);
    }
}

}  // namespace

extern "C" int svg_attention_supported_v1(void) {
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw")
           && __builtin_cpu_supports("avx512bf16") && __builtin_cpu_supports("fma");
}

extern "C" void svg_attention_v1(const uint16_t* q, const uint16_t* k, const uint16_t* v,
                                 uint16_t* out, int capacity, int length, int threads) {
    if (length > 0 && svg_attention_supported_v1()) {
        attention_spans(q, k, v, out, capacity, length, threads);
    }
}
