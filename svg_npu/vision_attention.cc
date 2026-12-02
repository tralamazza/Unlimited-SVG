// SPDX-License-Identifier: Apache-2.0
// The four global SAM attention blocks of the 2048x2048 image prefix, fused:
// the decomposed relative-position bias is rebuilt from its separable form in
// registers instead of being materialized as a [128, 16384] mask per call.
//
// Geometry is the pinned tower's, not a generic attention API: 12 heads, head
// dimension 64, a 128x128 key grid, one image. The mask is separable, so for
// key k = i * 128 + j the score is q.k / 8 + rel_h[h][q][i] + rel_w[h][q][j];
// with 64-key tiles each tile is half a grid row, one scalar plus one 64-wide
// vector per query.
//
// Numerics follow the measured control: exp weights rounded to BF16 for the
// value product, the softmax mass in FP32, one round-to-nearest-even at the
// end. Nothing outside the live 12 heads x 16384 queries x 64 keys is read.

#include <bit>
#include <cmath>
#include <cstdint>
#include <vector>

#include <immintrin.h>
#include <omp.h>

namespace {

constexpr int kHeads = 12;
constexpr int kDim = 64;
constexpr int kGrid = 128;
constexpr int kKeys = kGrid * kGrid;      // 16384 keys, also 16384 queries
constexpr int kQ = 512;                   // queries per task
constexpr int kTasks = kKeys / kQ;        // 32 query blocks per head
constexpr int kTile = 64;                 // keys per tile: half a grid row
constexpr int kTiles = kKeys / kTile;     // 256
constexpr int kGroup = 4;                 // queries per inner block
constexpr int kVecs = kDim / 16;          // 4 zmm per 64-wide vector
constexpr float kScale = 0.125f;          // 1 / sqrt(64)
constexpr int kWindowGroup = 4;
constexpr int kWindowDim = 64;

#if defined(__GNUC__)
#define SVG_AVX512 __attribute__((target("avx512f,avx512bw,avx512bf16,fma")))
#else
#define SVG_AVX512
#endif

SVG_AVX512 inline __m512 exp_ps(__m512 x) {
    // 2^n * exp(r), |r| <= ln2/2, degree-6 Taylor: ~1e-8 relative.
    const __m512 hi = _mm512_set1_ps(88.0f);
    const __m512 lo = _mm512_set1_ps(-87.0f);
    x = _mm512_min_ps(hi, _mm512_max_ps(lo, x));
    const __m512 fx = _mm512_mul_ps(x, _mm512_set1_ps(1.44269504088896341f));
    const __m512 n = _mm512_roundscale_ps(fx, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.69314718055994530942f), x);
    __m512 p = _mm512_set1_ps(1.0f / 720.0f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 120.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 24.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 6.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    return _mm512_scalef_ps(p, n);
}

// 16 BF16 to 16 FP32 by zero-extending the bits into the FP32 high half.
SVG_AVX512 inline __m512 widen_bf16_16(const uint16_t* src) {
    const __m512i wide = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)src));
    return _mm512_castsi512_ps(_mm512_slli_epi32(wide, 16));
}

// Round-to-nearest-even to BF16 and back, so the value product sees BF16
// weights exactly like the control's flash path.
SVG_AVX512 inline __m512 round_bf16_ps(__m512 x) {
    const __m512i wide = _mm512_cvtepu16_epi32((__m256i)_mm512_cvtneps_pbh(x));
    return _mm512_castsi512_ps(_mm512_slli_epi32(wide, 16));
}

SVG_AVX512 inline float bf16_value(uint16_t bits) {
    return std::bit_cast<float>(static_cast<uint32_t>(bits) << 16);
}

SVG_AVX512 __attribute__((noinline)) void attention_blocks(
        const uint16_t* q, const float* kt, const float* vt,
        const uint16_t* rel_h, const uint16_t* rel_w, uint16_t* out,
        int row_stride, int head_stride, int threads) {
    const size_t acc_size = static_cast<size_t>(kQ) * kDim;
    const size_t per_thread = acc_size * 2 + static_cast<size_t>(kQ) * 2
                              + static_cast<size_t>(kGroup) * kTile;
    std::vector<float> scratch(static_cast<size_t>(threads) * per_thread);

#pragma omp parallel for schedule(static) num_threads(threads)
    for (int task = 0; task < kHeads * kTasks; ++task) {
        const int head = task / kTasks;
        const int q0 = (task - head * kTasks) * kQ;
        float* base = scratch.data() + static_cast<size_t>(omp_get_thread_num()) * per_thread;
        float* acc = base;
        float* mrow = acc + acc_size;
        float* zrow = mrow + kQ;
        float* qf = zrow + kQ;
        float* pbuf = qf + acc_size;
        const float* kt_head = kt + static_cast<size_t>(head) * kDim * kKeys;
        const float* vt_head = vt + static_cast<size_t>(head) * kKeys * kDim;
        const uint16_t* q_head = q + static_cast<size_t>(head) * head_stride;
        const uint16_t* rh_head = rel_h + static_cast<size_t>(head) * kKeys * kGrid;
        const uint16_t* rw_head = rel_w + static_cast<size_t>(head) * kKeys * kGrid;

        for (int t = 0; t < kQ; ++t) {
            const uint16_t* row = q_head + static_cast<size_t>(q0 + t) * row_stride;
            for (int d = 0; d < kDim; d += 16) {
                _mm512_storeu_ps(qf + static_cast<size_t>(t) * kDim + d, widen_bf16_16(row + d));
            }
            mrow[t] = -INFINITY;
            zrow[t] = 0.0f;
            for (int d = 0; d < kDim; ++d) acc[static_cast<size_t>(t) * kDim + d] = 0.0f;
        }

        for (int tile = 0; tile < kTiles; ++tile) {
            const int key0 = tile * kTile;
            const int row_index = key0 / kGrid;      // i: rel_h scalar
            const int col_index = key0 % kGrid;      // j0: rel_w vector
            for (int qb = 0; qb < kQ; qb += kGroup) {
                __m512 s[kGroup][kVecs];
                for (int g = 0; g < kGroup; ++g) {
                    for (int v = 0; v < kVecs; ++v) s[g][v] = _mm512_setzero_ps();
                }
                for (int d = 0; d < kDim; ++d) {
                    const float* krow = kt_head + static_cast<size_t>(d) * kKeys + key0;
                    const __m512 k0 = _mm512_loadu_ps(krow + 0);
                    const __m512 k1 = _mm512_loadu_ps(krow + 16);
                    const __m512 k2 = _mm512_loadu_ps(krow + 32);
                    const __m512 k3 = _mm512_loadu_ps(krow + 48);
                    for (int g = 0; g < kGroup; ++g) {
                        const __m512 qd = _mm512_set1_ps(
                                qf[static_cast<size_t>(qb + g) * kDim + d]);
                        s[g][0] = _mm512_fmadd_ps(qd, k0, s[g][0]);
                        s[g][1] = _mm512_fmadd_ps(qd, k1, s[g][1]);
                        s[g][2] = _mm512_fmadd_ps(qd, k2, s[g][2]);
                        s[g][3] = _mm512_fmadd_ps(qd, k3, s[g][3]);
                    }
                }

                __m512 a[kGroup][kVecs];
                for (int g = 0; g < kGroup; ++g) {
                    const size_t offset = static_cast<size_t>(qb + g) * kDim;
                    for (int v = 0; v < kVecs; ++v) {
                        a[g][v] = _mm512_loadu_ps(acc + offset + v * 16);
                    }
                }

                for (int g = 0; g < kGroup; ++g) {
                    const size_t t = static_cast<size_t>(qb + g);
                    const size_t rh_index = (static_cast<size_t>(q0) + t) * kGrid + row_index;
                    const size_t rw_index = (static_cast<size_t>(q0) + t) * kGrid + col_index;
                    const __m512 bias_h = _mm512_set1_ps(bf16_value(rh_head[rh_index]));
                    __m512 e[kVecs];
                    float tile_max = -INFINITY;
                    for (int v = 0; v < kVecs; ++v) {
                        const __m512 bias_w = widen_bf16_16(rw_head + rw_index + v * 16);
                        // The control materializes the mask as a BF16 sum of the
                        // two tables, so round that sum before adding it.
                        const __m512 bias = round_bf16_ps(_mm512_add_ps(bias_h, bias_w));
                        s[g][v] = _mm512_add_ps(
                                _mm512_mul_ps(s[g][v], _mm512_set1_ps(kScale)), bias);
                        tile_max = std::max(tile_max, _mm512_reduce_max_ps(s[g][v]));
                    }
                    if (tile_max > mrow[t]) {
                        const __m512 adjust = _mm512_set1_ps(
                                std::exp(mrow[t] - tile_max));
                        for (int v = 0; v < kVecs; ++v) a[g][v] = _mm512_mul_ps(a[g][v], adjust);
                        zrow[t] *= std::exp(mrow[t] - tile_max);
                        mrow[t] = tile_max;
                    }
                    const __m512 shift = _mm512_set1_ps(-mrow[t]);
                    float mass = 0.0f;
                    for (int v = 0; v < kVecs; ++v) {
                        e[v] = exp_ps(_mm512_add_ps(s[g][v], shift));
                        mass += _mm512_reduce_add_ps(e[v]);
                        _mm512_storeu_ps(pbuf + g * kTile + v * 16, round_bf16_ps(e[v]));
                    }
                    zrow[t] += mass;
                }

                for (int j = 0; j < kTile; ++j) {
                    const float* vrow = vt_head + static_cast<size_t>(key0 + j) * kDim;
                    const __m512 v0 = _mm512_loadu_ps(vrow + 0);
                    const __m512 v1 = _mm512_loadu_ps(vrow + 16);
                    const __m512 v2 = _mm512_loadu_ps(vrow + 32);
                    const __m512 v3 = _mm512_loadu_ps(vrow + 48);
                    for (int g = 0; g < kGroup; ++g) {
                        const __m512 p = _mm512_set1_ps(pbuf[g * kTile + j]);
                        a[g][0] = _mm512_fmadd_ps(p, v0, a[g][0]);
                        a[g][1] = _mm512_fmadd_ps(p, v1, a[g][1]);
                        a[g][2] = _mm512_fmadd_ps(p, v2, a[g][2]);
                        a[g][3] = _mm512_fmadd_ps(p, v3, a[g][3]);
                    }
                }

                for (int g = 0; g < kGroup; ++g) {
                    const size_t offset = static_cast<size_t>(qb + g) * kDim;
                    for (int v = 0; v < kVecs; ++v) {
                        _mm512_storeu_ps(acc + offset + v * 16, a[g][v]);
                    }
                }
            }
        }

        for (int t = 0; t < kQ; ++t) {
            const size_t source = static_cast<size_t>(t) * kDim;
            const __m512 mass = _mm512_set1_ps(zrow[t]);
            uint16_t* destination = out + (static_cast<size_t>(head) * kKeys
                                           + static_cast<size_t>(q0 + t)) * kDim;
            for (int v = 0; v < kVecs; ++v) {
                const __m512 value = _mm512_div_ps(_mm512_loadu_ps(acc + source + v * 16), mass);
                _mm256_storeu_si256((__m256i*)(destination + v * 16),
                                    (__m256i)_mm512_cvtneps_pbh(value));
            }
        }
    }
}

}  // namespace

extern "C" int svg_vision_attention_supported_v1(void) {
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw")
           && __builtin_cpu_supports("avx512bf16") && __builtin_cpu_supports("fma");
}

extern "C" void svg_vision_attention_v1(
        const uint16_t* q, const float* kt, const float* vt,
        const uint16_t* rel_h, const uint16_t* rel_w, uint16_t* out,
        int row_stride, int head_stride, int threads) {
    if (svg_vision_attention_supported_v1()) {
        attention_blocks(q, kt, vt, rel_h, rel_w, out, row_stride, head_stride, threads);
    }
}

// ---------------------------------------------------------------------------
// The eight windowed blocks: 100 windows of 14x14 tokens, same separable
// bias, [14]-wide tables. One fused pass per block instead of materializing
// a [100, 12, 196, 196] mask and running one SDPA per window batch.

namespace {

constexpr int kWindow = 14;
constexpr int kWindowTokens = kWindow * kWindow;   // 196
constexpr int kWindowPad = 208;                    // 196 rounded up to 16 lanes
constexpr int kWindows = 100;                      // a 140x140 padded grid
constexpr int kWindowHeads = 12;

inline float round_bf16_value(float x) {
    uint32_t bits = std::bit_cast<uint32_t>(x);
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return std::bit_cast<float>(bits & 0xffff0000u);
}

SVG_AVX512 __attribute__((noinline)) void window_blocks(
        const uint16_t* q, const uint16_t* k, const uint16_t* v,
        const uint16_t* rel_h, const uint16_t* rel_w, uint16_t* out,
        int window_stride, int head_stride, int row_stride,
        int out_window_stride, int out_row_stride, int out_head_stride, int threads) {
    const size_t per_thread_floats =
            static_cast<size_t>(kWindowGroup) * (kWindowPad + kWindowDim + 1);
    std::vector<float> scratch(static_cast<size_t>(threads) * per_thread_floats);
    std::vector<uint16_t> weights(static_cast<size_t>(threads) * kWindowGroup * kWindowPad);

#pragma omp parallel for schedule(static) num_threads(threads)
    for (int task = 0; task < kWindows * kWindowHeads; ++task) {
        const int thread = omp_get_thread_num();
        const int window = task / kWindowHeads;
        const int head = task - window * kWindowHeads;
        float* base = scratch.data() + static_cast<size_t>(thread) * per_thread_floats;
        float* s = base;                                   // kWindowGroup x 208
        float* qf = s + kWindowGroup * kWindowPad;         // kWindowGroup x 64
        float* masses = qf + kWindowGroup * kWindowDim;    // kWindowGroup
        uint16_t* pbuf = weights.data() + static_cast<size_t>(thread) * kWindowGroup * kWindowPad;
        const size_t offset = static_cast<size_t>(window) * window_stride
                              + static_cast<size_t>(head) * head_stride;
        const uint16_t* q_head = q + offset;
        const uint16_t* k_head = k + offset;
        const uint16_t* v_head = v + offset;
        const uint16_t* rh = rel_h + (static_cast<size_t>(window) * kWindowHeads + head)
                             * kWindowTokens * kWindow;
        const uint16_t* rw = rel_w + (static_cast<size_t>(window) * kWindowHeads + head)
                             * kWindowTokens * kWindow;

        for (int qb = 0; qb < kWindowTokens; qb += kWindowGroup) {
            for (int g = 0; g < kWindowGroup; ++g) {
                const uint16_t* row = q_head + static_cast<size_t>(qb + g) * row_stride;
                for (int d = 0; d < kWindowDim; d += 16) {
                    _mm512_storeu_ps(&qf[g * kWindowDim + d], widen_bf16_16(row + d));
                }
                for (int key = kWindowTokens; key < kWindowPad; ++key) {
                    s[g * kWindowPad + key] = -INFINITY;
                }
            }

            for (int key = 0; key < kWindowTokens; ++key) {
                const uint16_t* krow = k_head + static_cast<size_t>(key) * row_stride;
                __m512 kv[kWindowDim / 16];
                for (int vec = 0; vec < kWindowDim / 16; ++vec) {
                    kv[vec] = widen_bf16_16(krow + 16 * vec);
                }
                const int key_row = key / kWindow;
                const int key_col = key - key_row * kWindow;
                for (int g = 0; g < kWindowGroup; ++g) {
                    __m512 dot = _mm512_setzero_ps();
                    for (int vec = 0; vec < kWindowDim / 16; ++vec) {
                        dot = _mm512_fmadd_ps(
                                _mm512_loadu_ps(&qf[g * kWindowDim + 16 * vec]), kv[vec], dot);
                    }
                    const size_t index = static_cast<size_t>(qb + g) * kWindow;
                    const float bias = round_bf16_value(
                            bf16_value(rh[index + key_row]) + bf16_value(rw[index + key_col]));
                    s[g * kWindowPad + key] = _mm512_reduce_add_ps(dot) * kScale + bias;
                }
            }

            for (int g = 0; g < kWindowGroup; ++g) {
                const float* row = s + g * kWindowPad;
                __m512 peak = _mm512_set1_ps(-INFINITY);
                for (int key = 0; key < kWindowPad; key += 16) {
                    peak = _mm512_max_ps(peak, _mm512_loadu_ps(row + key));
                }
                const __m512 shift = _mm512_set1_ps(-_mm512_reduce_max_ps(peak));
                float mass = 0.0f;
                for (int key = 0; key < kWindowPad; key += 16) {
                    const __m512 e = exp_ps(_mm512_add_ps(_mm512_loadu_ps(row + key), shift));
                    mass += _mm512_reduce_add_ps(e);
                    _mm256_storeu_si256((__m256i*)(pbuf + g * kWindowPad + key),
                                        (__m256i)_mm512_cvtneps_pbh(e));
                }
                masses[g] = mass;
            }

            __m512 acc[kWindowGroup][kWindowDim / 16];
            for (int g = 0; g < kWindowGroup; ++g) {
                for (int vec = 0; vec < kWindowDim / 16; ++vec) {
                    acc[g][vec] = _mm512_setzero_ps();
                }
            }
            for (int key = 0; key < kWindowTokens; ++key) {
                const uint16_t* vrow = v_head + static_cast<size_t>(key) * row_stride;
                __m512 vv[kWindowDim / 16];
                for (int vec = 0; vec < kWindowDim / 16; ++vec) {
                    vv[vec] = widen_bf16_16(vrow + 16 * vec);
                }
                for (int g = 0; g < kWindowGroup; ++g) {
                    const __m512 p = _mm512_set1_ps(
                            bf16_value(pbuf[g * kWindowPad + key]));
                    for (int vec = 0; vec < kWindowDim / 16; ++vec) {
                        acc[g][vec] = _mm512_fmadd_ps(p, vv[vec], acc[g][vec]);
                    }
                }
            }

            for (int g = 0; g < kWindowGroup; ++g) {
                const __m512 divisor = _mm512_set1_ps(masses[g]);
                uint16_t* destination = out
                        + static_cast<size_t>(window) * out_window_stride
                        + static_cast<size_t>(head) * out_head_stride
                        + static_cast<size_t>(qb + g) * out_row_stride;
                for (int vec = 0; vec < kWindowDim / 16; ++vec) {
                    const __m512 value = _mm512_div_ps(acc[g][vec], divisor);
                    _mm256_storeu_si256((__m256i*)(destination + vec * 16),
                                        (__m256i)_mm512_cvtneps_pbh(value));
                }
            }
        }
    }
}

}  // namespace

extern "C" void svg_vision_window_v1(
        const uint16_t* q, const uint16_t* k, const uint16_t* v,
        const uint16_t* rel_h, const uint16_t* rel_w, uint16_t* out,
        int window_stride, int head_stride, int row_stride,
        int out_window_stride, int out_row_stride, int out_head_stride, int threads) {
    if (svg_vision_attention_supported_v1()) {
        window_blocks(q, k, v, rel_h, rel_w, out, window_stride, head_stride,
                      row_stride, out_window_stride, out_row_stride, out_head_stride,
                      threads);
    }
}
