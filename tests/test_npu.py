# SPDX-License-Identifier: Apache-2.0
"""Deterministic CPU-side checks for the XDNA2 path, plus the CLI's refusals.

No NPU is touched here: these cover the q4nx format against IRON's dequantizer,
the packing placement rules, the router/RoPE/attention arithmetic, the SVG and
image contracts, and the argument validation that must fail before any device
work or model download.
"""

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

import infer_npu as cli
import svg_npu.pack as pack_module
from svg_npu import cpu_attention, decode, encoder, layout, spec, vision_attention

IRON_Q4NX = "iron.operators.flm.q4nx"
IRON_LMHEAD = "iron.operators.flm.lm_head.reference"


# -- q4nx format ------------------------------------------------------------
def test_q4nx_constants_match_iron():
    import importlib
    iron = importlib.import_module(IRON_Q4NX)
    assert (layout.M_TILE, layout.K_TILE, layout.GROUP) == (iron.M_TILE, iron.K_TILE, iron.GROUP)
    assert layout.BLOCK_BYTES == iron.BLOCK_BYTES
    for n in (1280 * 1280, 4096 * 1280, 1536 * 1024):
        assert layout.packed_bytes(n) == iron.packed_bytes(n)


@pytest.mark.parametrize("dim,n_out", [(1280, 4096), (1280, 1536), (1024, 1536)])
def test_dequantize_matches_iron_reference(dim, n_out):
    import importlib
    iron = importlib.import_module(IRON_LMHEAD)
    rng = np.random.default_rng(7)
    weights = (rng.standard_normal((n_out, dim)) * 0.05).astype(np.float32)
    blob = encoder.encode_layout_fast(np.ascontiguousarray(weights.T), dim, n_out)
    assert blob.size == layout.packed_bytes(n_out * dim)
    ours = layout.dequantize_layout(blob, dim, n_out)
    theirs = iron.dequantize(blob, dim, n_out, layout.COLS, layout.ROWS)
    assert np.array_equal(ours, theirs), "the blob must round-trip through IRON's reader"
    # q4nx is 4-bit: npu-wrench documents 8.8 % routed-output error for this encoder.
    assert _cosine(ours, weights) > 0.995
    assert _relative_l2(ours, weights) < 0.12

    x = rng.standard_normal(dim)
    assert np.allclose(layout.gemv_reference(blob, dim, n_out, x), theirs @ x, atol=1e-9)


def test_every_round_and_column_lands_where_the_gemv_reads():
    """n_out=4096 is 8 rounds x 4 columns: each block's origin must round-trip."""
    dim, n_out = 1280, 4096
    origins = layout.block_origins(dim, n_out)
    assert len(origins) == n_out // layout.M_TILE * (dim // layout.K_TILE)
    for index, (n0, k0) in enumerate(origins):
        assert layout.dest_index(n0, k0, dim) == index
        assert n0 % layout.M_TILE == 0 and k0 % layout.K_TILE == 0
    rounds = [n0 // (layout.COLS * layout.ROWS * layout.M_TILE) for n0, _ in origins]
    assert max(rounds) == n_out // (layout.COLS * layout.ROWS * layout.M_TILE) - 1


def test_pack_roundtrip_zero_and_signed():
    dim, n_out = 1280, 1536
    zeros = np.zeros((n_out, dim), np.float32)
    blob = encoder.encode_layout_fast(np.ascontiguousarray(zeros.T), dim, n_out)
    assert not np.any(layout.dequantize_layout(blob, dim, n_out))

    rng = np.random.default_rng(3)
    signed = (rng.standard_normal((n_out, dim)) * 0.1 - 0.25).astype(np.float32)
    blob = encoder.encode_layout_fast(np.ascontiguousarray(signed.T), dim, n_out)
    got = layout.dequantize_layout(blob, dim, n_out)
    assert got.min() < -0.4 and got.max() > 0.05, "the sign must survive the encode"
    assert _cosine(got, signed) > 0.995


def test_padded_output_rows_are_exactly_zero():
    """The O projection has 1280 live rows in a 1536-row tile."""
    dim, n_out, live = spec.A_DIM, spec.O_N, spec.HIDDEN_SIZE
    mat = np.zeros((n_out, dim), np.float32)
    mat[:live] = np.random.default_rng(11).standard_normal((live, dim)).astype(np.float32)
    blob = encoder.encode_layout_fast(np.ascontiguousarray(mat.T), dim, n_out)
    got = layout.dequantize_layout(blob, dim, n_out)
    assert not np.any(got[live:]), "padding rows must not carry invented weights"
    assert _cosine(got[:live], mat[:live]) > 0.995


def test_per_token_weight_traffic_matches_the_packed_model():
    """The plan budgets ~408 MB streamed per decode step; the accounting must agree."""
    entry = spec.gu_bytes() + spec.down_bytes()
    traffic = (spec.NUM_LAYERS * spec.a_bytes(spec.QKV_N)
               + spec.NUM_LAYERS * spec.a_bytes(spec.O_N)
               + (spec.DENSE_CHUNKS + (spec.NUM_LAYERS - 1)
                  * (spec.N_EXPERTS_PER_TOK + spec.SHARED_ENTRIES)) * entry
               + spec.HEAD_TILES * spec.a_bytes(spec.HEAD_N))
    assert abs(traffic - 407_961_600) <= 1_000_000, traffic


class _Values:
    """An HRX buffer stand-in: float32 host values behind ``numpy()``."""

    def __init__(self, count):
        self.values = np.zeros(count, np.float32)

    def numpy(self):
        return self.values

    def numpy_view(self):
        return self.values


class _Chain:
    """A Device stand-in that records the chains a dispatch path submits."""

    def __init__(self, weights):
        from svg_npu import gemv
        self.handles = {(which, n_out, E): (which, n_out, E)
                        for which, n_out, E in gemv.VARIANTS}
        self.weights = weights
        self.bx = _Values(spec.A_DIM)
        self.bgu = [_Values(spec.FF_N) for _ in range(spec.DENSE_CHUNKS)]
        self.bd = [_Values(spec.FF_D_N) for _ in range(spec.DENSE_CHUNKS)]
        self.bgu3 = [_Values(3 * spec.FF_N) for _ in range(2)]
        self.bd3 = [_Values(3 * spec.FF_D_N) for _ in range(2)]
        self.blm = _Values(gemv.HEAD_N_OUT)
        self.head_weights = ["head-blob"]
        self.chain, self.kinds = [], []

    def load_activation(self, x):
        self.bx.values[:] = np.asarray(x, np.float32)

    def _run(self, chain, kind):
        self.chain, self.kinds = chain, self.kinds + [kind]

    def _read(self, buffer, live):
        return buffer.numpy().astype(np.float32)[:live]


def test_dense_ffn_batches_three_chunks_per_dispatch():
    """Dense layer 0 runs 3+3+1, so each chunk's down projection lands in its slot."""
    from svg_npu import gemv

    gu = [f"gu{chunk}" for chunk in range(spec.DENSE_CHUNKS)]
    down = [f"down{chunk}" for chunk in range(spec.DENSE_CHUNKS)]
    device = _Chain({0: {"gu": gu, "down": down}})
    # Chunk c contributes only component c, so a slot swap moves the value.
    for wide in range(2):
        for slot in range(gemv.DENSE_GROUP):
            chunk = wide * gemv.DENSE_GROUP + slot
            device.bd3[wide].values[slot * spec.FF_D_N + chunk] = chunk + 1
    device.bd[6].values[6] = 7

    routed, shared = gemv.Device.run_ffn(
        device, 0, np.zeros(spec.HIDDEN_SIZE, np.float32))

    assert device.kinds == ["ffn"], "gate|up and down stay in one chain"
    assert [(handle, args[2:]) for handle, args in device.chain] == [
        (("A", spec.FF_N, 3), gu[:3]),
        (("D", spec.FF_D_N, 3), down[:3]),
        (("A", spec.FF_N, 3), gu[3:6]),
        (("D", spec.FF_D_N, 3), down[3:6]),
        (("A", spec.FF_N, 1), gu[6:]),
        (("D", spec.FF_D_N, 1), down[6:]),
    ], "seven chunks must be 3+3+1 dispatches, not one per chunk"
    assert [args[0] for _, args in device.chain] == [
        device.bgu3[0], device.bd3[0], device.bgu3[1], device.bd3[1],
        device.bgu[6], device.bd[6]]
    assert [args[1] for _, args in device.chain] == [
        device.bx, device.bgu3[0], device.bx, device.bgu3[1], device.bx, device.bgu[6]]
    expected = np.zeros(spec.HIDDEN_SIZE, np.float32)
    expected[:spec.DENSE_CHUNKS] = np.arange(1, spec.DENSE_CHUNKS + 1, dtype=np.float32)
    assert np.array_equal(routed, expected), routed[:8]
    assert not shared.any()


def test_head_tiles_concatenate_into_the_wide_blob():
    """Packing the joined matrix must equal joining the per-tile blobs."""
    from svg_npu import pack

    tiles = 2
    wide = np.random.default_rng(11).standard_normal(
        (tiles * spec.HEAD_N, spec.A_DIM)).astype(np.float32)
    joined = np.concatenate([pack._stage_a(wide[tile * spec.HEAD_N:(tile + 1) * spec.HEAD_N])
                             for tile in range(tiles)], axis=0)
    assert np.array_equal(pack._stage_a(wide), joined), \
        "a concatenated head blob would not be the wide matrix's blob"


def test_head_runs_as_one_wide_stage_a_dispatch():
    """The vocabulary head is one 131072-wide entry, not 32 tile entries."""
    from svg_npu import gemv

    device = _Chain({})
    live = np.arange(spec.VOCAB_SIZE, dtype=np.float32)
    device.blm.values[:spec.VOCAB_SIZE] = live

    logits = gemv.Device.run_head(device, np.zeros(spec.HIDDEN_SIZE, np.float32))

    assert device.kinds == ["head"], "one chain"
    assert len(device.chain) == 1, "the whole head must be a single entry"
    handle, args = device.chain[0]
    assert handle == ("A", gemv.HEAD_N_OUT, 1)
    assert args == [device.blm, device.bx, device.head_weights[0]]
    assert gemv.HEAD_N_OUT >= spec.VOCAB_SIZE
    assert np.array_equal(logits, live), "only the live vocabulary comes back"


def test_head_tiles_cover_the_live_vocabulary():
    assert spec.HEAD_TILES * spec.HEAD_N >= spec.VOCAB_SIZE
    assert (spec.HEAD_TILES - 1) * spec.HEAD_N <= spec.VOCAB_SIZE
    assert spec.HEAD_N % (4 * 4 * layout.M_TILE) == 0


def _cosine(got, want) -> float:
    got = np.asarray(got, np.float64).ravel()
    want = np.asarray(want, np.float64).ravel()
    return float(got @ want / (np.linalg.norm(got) * np.linalg.norm(want)))


def _relative_l2(got, want) -> float:
    got = np.asarray(got, np.float64)
    want = np.asarray(want, np.float64)
    return float(np.linalg.norm(got - want) / max(np.linalg.norm(want), 1e-12))


# -- packing placement ------------------------------------------------------
def _bf16(value: float) -> float:
    return float(torch.tensor(value, dtype=torch.bfloat16).item())


class _FakeShard:
    """Checkpoint stand-in whose rows (in) or columns (down) carry their offset."""

    def __init__(self, shapes):
        self.shapes = shapes

    def get_tensor(self, name):
        rows, cols = self.shapes[name]
        out = torch.zeros(rows, cols, dtype=torch.bfloat16)
        if name.endswith("down_proj.weight"):
            out[0, :] = torch.arange(1, cols + 1, dtype=torch.float32)
        elif "_proj.weight" in name and "self_attn" not in name:
            scale = 2.0 if "up_proj.weight" in name else 1.0
            out[:, 0] = torch.arange(1, rows + 1, dtype=torch.float32) * scale
        return out


def _layer_shapes(layer: int) -> dict:
    hidden = spec.HIDDEN_SIZE
    shapes = {
        f"model.layers.{layer}.self_attn.{n}_proj.weight": (hidden, hidden)
        for n in ("q", "k", "v", "o")}
    if spec.layer_is_dense(layer):
        width = spec.DENSE_INTERMEDIATE
        shapes[f"model.layers.{layer}.mlp.gate_proj.weight"] = (width, hidden)
        shapes[f"model.layers.{layer}.mlp.up_proj.weight"] = (width, hidden)
        shapes[f"model.layers.{layer}.mlp.down_proj.weight"] = (hidden, width)
    else:
        for entry in range(spec.N_ROUTED_EXPERTS):
            for name in ("gate", "up"):
                shapes[f"model.layers.{layer}.mlp.experts.{entry}.{name}_proj.weight"] = (
                    spec.MOE_INTERMEDIATE, hidden)
            shapes[f"model.layers.{layer}.mlp.experts.{entry}.down_proj.weight"] = (
                hidden, spec.MOE_INTERMEDIATE)
        shared = spec.MOE_INTERMEDIATE * spec.SHARED_ENTRIES
        for name in ("gate", "up"):
            shapes[f"model.layers.{layer}.mlp.shared_experts.{name}_proj.weight"] = (shared, hidden)
        shapes[f"model.layers.{layer}.mlp.shared_experts.down_proj.weight"] = (hidden, shared)
    return shapes


def _pack_layer(monkeypatch, layer: int):
    capture = {"A": [], "D": []}

    def fake_encode(W, dim, n_out, cols=layout.COLS, rows=layout.ROWS):
        capture["A" if dim == spec.A_DIM else "D"].append(np.array(W, np.float32))
        return np.zeros(layout.packed_bytes(n_out * dim), np.uint8)

    monkeypatch.setattr(encoder, "encode_layout_fast", fake_encode)
    packed = pack_module._pack_layer(_FakeShard(_layer_shapes(layer)), layer)
    return packed, capture


def test_dense_chunks_pair_gate_up_and_down_at_one_offset(monkeypatch):
    packed, capture = _pack_layer(monkeypatch, 0)
    assert sorted(packed) == sorted(
        ["qkv", "o"] + [f"ff.{i}.{k}" for i in range(spec.DENSE_CHUNKS)
                        for k in ("gu", "down")])
    assert len(capture["A"]) == 2 + spec.DENSE_CHUNKS
    assert len(capture["D"]) == spec.DENSE_CHUNKS
    for entry in range(spec.DENSE_CHUNKS):
        offset = entry * spec.D_DIM
        gu = capture["A"][2 + entry]
        down = capture["D"][entry]
        assert gu.shape == (spec.A_DIM, spec.FF_N)
        assert down.shape == (spec.D_DIM, spec.FF_D_N)
        assert gu[0, 0] == _bf16(offset + 1), "gate rows must start at the chunk offset"
        assert gu[0, spec.D_DIM] == _bf16(2 * (offset + 1)), "up rows use the same offset"
        assert gu[0, spec.D_DIM + 1] == _bf16(2 * (offset + 2))
        assert down[0, 0] == _bf16(offset + 1), "down columns must use the same offset"
        live = min(spec.D_DIM, spec.DENSE_INTERMEDIATE - offset)
        assert not np.any(gu[:, live:spec.D_DIM]), "gate padding must be zero"
        assert not np.any(gu[:, spec.D_DIM + live:]), "up padding must be zero"
        assert not np.any(down[live:, :]), "down padding columns must be zero"


def test_sparse_experts_and_shared_halves(monkeypatch):
    layer = 1
    packed, capture = _pack_layer(monkeypatch, layer)
    assert len(packed) == 2 + 2 * spec.SPARSE_ENTRIES
    assert len(capture["A"]) == 2 + spec.SPARSE_ENTRIES
    assert len(capture["D"]) == spec.SPARSE_ENTRIES

    first = capture["A"][2]
    assert first[0, 0] == _bf16(1.0), "gate first"
    assert first[0, spec.D_DIM] == _bf16(2.0), "up second, marked x2"
    assert not np.any(first[spec.MOE_INTERMEDIATE:spec.D_DIM]), "gate padding must be zero"
    assert not np.any(first[spec.D_DIM + spec.MOE_INTERMEDIATE:]), "up padding must be zero"
    assert capture["D"][0][0, 0] == _bf16(1.0)
    assert not np.any(capture["D"][0][spec.MOE_INTERMEDIATE:, :])

    half_one = capture["A"][2 + spec.ROUTED_ENTRIES + 1]
    assert half_one[0, 0] == _bf16(spec.MOE_INTERMEDIATE + 1), \
        "shared entry 65 is the second 896-row half"
    assert capture["D"][spec.ROUTED_ENTRIES + 1][0, 0] == _bf16(spec.MOE_INTERMEDIATE + 1)


# -- router -----------------------------------------------------------------
def _decoder():
    decoder = object.__new__(decode.Decoder)
    decoder._cpu_attention = None
    return decoder


def test_router_keeps_unnormalized_probabilities():
    decoder = _decoder()
    targets = np.zeros(spec.N_ROUTED_EXPERTS, np.float32)
    targets[:6] = [4.0, 3.5, 3.0, 2.0, 1.0, 0.5]
    weight = torch.zeros(spec.N_ROUTED_EXPERTS, spec.HIDDEN_SIZE)
    weight[:, 0] = torch.from_numpy(targets)      # one-hot input -> these logits
    decoder.router = [weight]
    hidden = torch.zeros(spec.HIDDEN_SIZE, dtype=torch.bfloat16)
    hidden[0] = 1.0

    experts, weights = decoder.route(0, hidden)
    assert sorted(experts) == list(range(6))
    scores = torch.softmax(torch.from_numpy(targets), dim=-1).numpy()
    by_expert = dict(zip(experts, weights))
    for expert in range(6):
        assert by_expert[expert] == pytest.approx(scores[expert], rel=1e-6)
    discarded = float(scores[6:].sum())
    assert discarded > 0.05, "the fixture must leave significant mass outside the top-6"
    assert sum(by_expert.values()) == pytest.approx(1.0 - discarded, rel=1e-6)


# -- RoPE and attention -----------------------------------------------------
def test_rope_matches_hf_split_half():
    decoder = _decoder()
    decoder.cos, decoder.sin = decode.rope_tables(16)
    x = torch.randn(spec.NUM_HEADS, spec.HEAD_DIM).to(torch.bfloat16)
    got = decoder._rope(x, 9)
    half = spec.HEAD_DIM // 2
    rotate = torch.cat([-x[:, half:], x[:, :half]], dim=-1)
    assert torch.equal(got, x * decoder.cos[9] + rotate * decoder.sin[9])


def test_attention_reads_the_whole_prefix_not_a_top_left_slice():
    decoder = _decoder()
    length, capacity = 5, 8
    # A non-contiguous prefix view, as an incoming HF tensor can be.
    k = torch.randn(1, spec.NUM_HEADS, 2 * length, spec.HEAD_DIM,
                    dtype=torch.bfloat16)[:, :, ::2]
    v = torch.randn(1, spec.NUM_HEADS, 2 * length, spec.HEAD_DIM,
                    dtype=torch.bfloat16)[:, :, ::2]
    assert k.shape[2] == length and not k.is_contiguous()
    v[:, :, length - 1] = 8.0           # the newest value dominates any honest softmax

    decoder.seed([(k, v)] * spec.NUM_LAYERS, capacity)
    assert torch.equal(decoder.k[0][:, :, :length], k), "the prefix must land verbatim"
    assert torch.equal(decoder.v[0][:, :, :length], v)
    # Nothing past the prefix may be read, so soiling the tail cannot matter.
    for tensor in decoder.k + decoder.v:
        tensor[:, :, length:] = float("nan")

    query = torch.randn(spec.NUM_HEADS, spec.HEAD_DIM).to(torch.bfloat16)
    got = decoder._attention(0, query, length - 1)
    assert torch.isfinite(got).all(), "the decoder read an unwritten K/V slot"

    q = query.view(1, spec.NUM_HEADS, 1, spec.HEAD_DIM)
    live_k, live_v = decoder.k[0][:, :, :length], decoder.v[0][:, :, :length]
    scores = (q @ live_k.transpose(-1, -2)) / math.sqrt(spec.HEAD_DIM)
    expected = (scores.softmax(-1) @ live_v).view(-1)
    assert torch.allclose(got.float(), expected.float(), atol=0.05)

    causal = torch.nn.functional.scaled_dot_product_attention(
        q, live_k, live_v, dropout_p=0.0, is_causal=True).view(-1)
    assert not torch.allclose(got.float(), causal.float(), atol=0.5), \
        "top-left causal masking would drop the prefix"


def test_cache_advances_only_after_a_step_lands():
    decoder = _decoder()
    past = [(torch.zeros(1, spec.NUM_HEADS, 3, spec.HEAD_DIM, dtype=torch.bfloat16),
             torch.zeros(1, spec.NUM_HEADS, 3, spec.HEAD_DIM, dtype=torch.bfloat16))
            for _ in range(spec.NUM_LAYERS)]
    decoder.seed(past, 6)
    assert decoder.length == 3 and decoder.capacity == 6
    assert decoder.k[0].shape == (1, spec.NUM_HEADS, 6, spec.HEAD_DIM)
    with pytest.raises(ValueError):
        decoder.seed(past, 2)


# -- native CPU attention ---------------------------------------------------
def test_cpu_attention_is_absent_without_a_keyed_artifact(tmp_path):
    assert cpu_attention.load(tmp_path) is None


def test_decoder_without_a_native_callable_keeps_public_sdpa_exactly():
    live, capacity = 8250, 8256
    decoder = _decoder()
    generator = torch.Generator().manual_seed(21)
    k = torch.randn(1, spec.NUM_HEADS, live, spec.HEAD_DIM,
                    generator=generator).to(torch.bfloat16)
    v = torch.randn(1, spec.NUM_HEADS, live, spec.HEAD_DIM,
                    generator=generator).to(torch.bfloat16)
    decoder.seed([(k, v)] * spec.NUM_LAYERS, capacity)
    for tensor in decoder.k + decoder.v:
        tensor[:, :, live:] = float("nan")
    query = torch.randn(spec.NUM_HEADS, spec.HEAD_DIM,
                        generator=torch.Generator().manual_seed(7)).to(torch.bfloat16)
    # Above the split, but with no callable injected, so the branch falls through.
    assert live >= decode.NATIVE_ATTENTION_MIN
    got = decoder._attention(0, query, live - 1)
    want = torch.nn.functional.scaled_dot_product_attention(
        query.view(1, spec.NUM_HEADS, 1, spec.HEAD_DIM),
        decoder.k[0][:, :, :live], decoder.v[0][:, :, :live]).view(-1)
    assert torch.equal(got, want)


def _native_or_skip():
    cache = os.environ.get("SVG_NPU_TEST_CACHE")
    if cache is None:
        pytest.skip("set SVG_NPU_TEST_CACHE to exercise the native attention kernel")
    call = cpu_attention.load(Path(cache))
    assert call is not None, "SVG_NPU_TEST_CACHE is set but has no cpu attention artifact"
    return call


def _stress_attention():
    """One live query, three nonzero key rows, sparse values: 8191..8193 all matter."""
    capacity = 8196
    k = torch.zeros(1, spec.NUM_HEADS, capacity, spec.HEAD_DIM, dtype=torch.bfloat16)
    v = torch.zeros_like(k)
    query = torch.zeros(spec.NUM_HEADS, spec.HEAD_DIM, dtype=torch.bfloat16)
    for head in range(spec.NUM_HEADS):
        query[head, 0] = math.sqrt(spec.HEAD_DIM)
        k[0, head, :, 0] = -16.0
        k[0, head, 0, 0] = head / 4 + 2
        k[0, head, 7168, 0] = head / 4 + 2.5
        k[0, head, 8192, 0] = head / 4 + 3
        v[0, head, 0, 0] = 1.0
        v[0, head, 7168, 1] = 2.0
        v[0, head, 8192, 2] = 3.0
    return capacity, query, k, v


def _fp64_attention(query, k, v, live):
    keys = k[0, :, :live].double()
    values = v[0, :, :live].double()
    scores = torch.einsum("hd,hld->hl", query.double(), keys) / math.sqrt(spec.HEAD_DIM)
    return torch.einsum("hl,hld->hd", scores.softmax(-1), values).reshape(-1)


def _relative(got, want):
    return float((got - want).norm() / want.norm())


def test_native_attention_takes_over_exactly_at_the_split():
    call = _native_or_skip()
    split = decode.NATIVE_ATTENTION_MIN
    capacity = split + 8
    generator = torch.Generator().manual_seed(29)
    k = torch.randn(1, spec.NUM_HEADS, capacity, spec.HEAD_DIM,
                    generator=generator).to(torch.bfloat16)
    v = torch.randn(1, spec.NUM_HEADS, capacity, spec.HEAD_DIM,
                    generator=generator).to(torch.bfloat16)
    query = torch.randn(spec.NUM_HEADS, spec.HEAD_DIM,
                        generator=torch.Generator().manual_seed(7)).to(torch.bfloat16)
    calls = []

    def recorder(query_arg, keys, values, live):
        calls.append(live)
        return call(query_arg, keys, values, live)

    for live in (split - 1, split, split + 1):
        decoder = _decoder()
        decoder.seed([(k, v)] * spec.NUM_LAYERS, capacity)
        decoder.k[0][:, :, live:] = float("nan")
        decoder.v[0][:, :, live:] = float("nan")
        decoder._cpu_attention = recorder
        calls.clear()
        got = decoder._attention(0, query, live - 1)
        sdpa = torch.nn.functional.scaled_dot_product_attention(
            query.view(1, spec.NUM_HEADS, 1, spec.HEAD_DIM),
            k[:, :, :live], v[:, :, :live]).view(-1)
        assert torch.isfinite(got.float()).all()
        if live < split:
            assert calls == [], "the native kernel must not run below the split"
            assert torch.equal(got, sdpa), "below the split the SDPA call is untouched"
            continue
        assert calls == [live], "one native call per attention, on the live length"
        assert _relative(got.double(), sdpa.double()) <= 0.01
        oracle = _fp64_attention(query, k, v, live)
        assert _relative(got.double(), oracle) <= max(
            0.01, _relative(sdpa.double(), oracle) + 0.0025)


def test_native_attention_covers_a_full_cache():
    call = _native_or_skip()
    decoder = _decoder()
    generator = torch.Generator().manual_seed(23)
    k = torch.randn(1, spec.NUM_HEADS, spec.MAX_POSITIONS, spec.HEAD_DIM,
                    generator=generator).to(torch.bfloat16)
    v = torch.randn(1, spec.NUM_HEADS, spec.MAX_POSITIONS, spec.HEAD_DIM,
                    generator=generator).to(torch.bfloat16)
    decoder.seed([(k, v)] * spec.NUM_LAYERS, spec.MAX_POSITIONS)
    query = torch.randn(spec.NUM_HEADS, spec.HEAD_DIM,
                        generator=torch.Generator().manual_seed(7)).to(torch.bfloat16)
    decoder._cpu_attention = call
    live = spec.MAX_POSITIONS
    got = decoder._attention(0, query, live - 1)
    oracle = _fp64_attention(query, k, v, live)
    sdpa = torch.nn.functional.scaled_dot_product_attention(
        query.view(1, spec.NUM_HEADS, 1, spec.HEAD_DIM),
        k[:, :, :live], v[:, :, :live]).view(-1)
    assert torch.isfinite(got.float()).all()
    assert _relative(got.double(), sdpa.double()) <= 0.01
    assert _relative(got.double(), oracle) <= max(
        0.01, _relative(sdpa.double(), oracle) + 0.0025)


def test_the_attention_fixture_rejects_broken_span_merges():
    call = _native_or_skip()
    capacity, query, k, v = _stress_attention()
    live = 8193
    live_k, live_v = k.clone(), v.clone()
    live_k[:, :, live:] = float("nan")
    live_v[:, :, live:] = float("nan")
    got = call(query, live_k, live_v, live).double()

    dropped = _fp64_attention(query, live_k, live_v, live - 1)
    assert _relative(got, dropped) > 0.01, "dropping the 8193rd row must be detected"

    longer_k = torch.cat([live_k[:, :, :live], live_k[:, :, live - 1:live]], dim=2)
    longer_v = torch.cat([live_v[:, :, :live], live_v[:, :, live - 1:live]], dim=2)
    duplicated = _fp64_attention(query, longer_k, longer_v, live + 1)
    assert _relative(got, duplicated) > 0.01, "duplicating the 8193rd row must be detected"

    keys = live_k[0, :, :live].double()
    values = live_v[0, :, :live].double()
    scores = torch.einsum("hd,hld->hl", query.double(), keys) / math.sqrt(spec.HEAD_DIM)
    weights = scores.softmax(-1)
    spans = []
    for start in range(0, live, 1024):
        piece = weights[:, start:start + 1024]
        spans.append(torch.einsum("hl,hld->hd", piece / piece.sum(-1, keepdim=True),
                                  values[:, start:start + 1024]))
    uniform = torch.stack(spans).mean(0).reshape(-1)
    assert _relative(got, uniform) > 0.01, "a flat span mean must be detected"


# -- vision stage -----------------------------------------------------------
def test_vision_attention_is_absent_without_a_keyed_artifact(tmp_path):
    assert vision_attention.load(tmp_path) is None


def test_vision_attention_matches_the_chunked_control():
    cache = os.environ.get("SVG_NPU_TEST_CACHE")
    if cache is None:
        pytest.skip("set SVG_NPU_TEST_CACHE to exercise the fused vision kernel")
    kernel = vision_attention.load(Path(cache))
    assert kernel is not None, "SVG_NPU_TEST_CACHE is set but has no vision kernel"
    generator = torch.Generator().manual_seed(31)
    queries = vision_attention.QUERIES
    qkv = torch.randn(1, queries, 3, 12, 64, generator=generator).to(torch.bfloat16)
    q, k, v = qkv.permute(2, 0, 3, 1, 4).reshape(3, 12, queries, 64).unbind(0)
    qv, kv, vv = (tensor.view(1, 12, queries, 64) for tensor in (q, k, v))
    assert qv.stride(1) == 64 and qv.stride(2) == 2304, "the fixture must keep the model layout"
    rel_h = (torch.randn(12, queries, 128, generator=generator) * 0.5).to(torch.bfloat16)
    rel_w = (torch.randn(12, queries, 128, generator=generator) * 0.5).to(torch.bfloat16)
    got = kernel(qv, kv, vv, rel_h.view(1, 12, queries, 128, 1),
                 rel_w.view(1, 12, queries, 1, 128))
    assert got.shape == (1, 12, queries, 64) and torch.isfinite(got.float()).all()
    rows = got[0].permute(1, 0, 2)
    chunk = 128
    bias = (rel_h[:, :chunk].view(1, 12, chunk, 128, 1)
            + rel_w[:, :chunk].view(1, 12, chunk, 1, 128)).view(1, 12, chunk, queries)
    control = torch.nn.functional.scaled_dot_product_attention(
        qv[:, :, :chunk], kv, vv, attn_mask=bias)
    assert _relative(rows[:chunk].permute(1, 0, 2).double(), control[0].double()) <= 5e-3
    scores = torch.einsum("d,kd->k", qv[0, 0, 0].double(), kv[0, 0].double()) * 0.125
    exact = torch.softmax(scores + (rel_h[0, 0].view(128, 1) + rel_w[0, 0].view(1, 128))
                          .reshape(-1).double(), -1) @ vv[0, 0].double()
    assert _relative(rows[0, 0].double(), exact) <= 5e-3


def test_windowed_vision_attention_matches_the_control():
    cache = os.environ.get("SVG_NPU_TEST_CACHE")
    if cache is None:
        pytest.skip("set SVG_NPU_TEST_CACHE to exercise the fused vision kernel")
    kernel = vision_attention.load_window(Path(cache))
    assert kernel is not None, "SVG_NPU_TEST_CACHE is set but has no windowed kernel"
    generator = torch.Generator().manual_seed(37)
    windows, tokens, heads, dim = 100, 196, 12, 64
    qkv = torch.randn(windows, tokens, 3, heads, dim, generator=generator).to(torch.bfloat16)
    q, k, v = qkv.permute(2, 0, 3, 1, 4).reshape(3, windows, heads, tokens, dim).unbind(0)
    assert q.stride(1) == dim and q.stride(2) == 3 * heads * dim
    rel_h = (torch.randn(windows, heads, tokens, 14, generator=generator) * 0.5).to(torch.bfloat16)
    rel_w = (torch.randn(windows, heads, tokens, 14, generator=generator) * 0.5).to(torch.bfloat16)
    got = kernel(q, k, v, rel_h, rel_w)
    assert got.shape == (windows, 14, 14, 768) and torch.isfinite(got.float()).all()
    checked = 2
    bias = (rel_h[:checked].view(checked, heads, tokens, 14, 1)
            + rel_w[:checked].view(checked, heads, tokens, 1, 14)).view(checked, heads, tokens, tokens)
    control = torch.nn.functional.scaled_dot_product_attention(
        q[:checked], k[:checked], v[:checked], attn_mask=bias)
    ours = got[:checked].view(checked, tokens, heads, dim).permute(0, 2, 1, 3)
    assert _relative(ours.double(), control.double()) <= 5e-3


def test_cpu_stages_borrow_threads_without_leaking_them(monkeypatch):
    from svg_npu import decode

    calls = []
    monkeypatch.setattr(decode.os, "cpu_count", lambda: 32)
    monkeypatch.setattr(decode.torch, "get_num_threads", lambda: 8)
    monkeypatch.setattr(decode.torch, "set_num_threads", calls.append)
    with decode.borrow_threads(16):
        assert calls == [16], "the stage must raise the pool before it runs"
    assert calls == [16, 8], "the next stage must get the original count back"
    calls.clear()
    with decode.borrow_threads(8):
        pass
    assert calls == [], "an unchanged budget must not touch the process pool"
    monkeypatch.setattr(decode.torch, "get_num_threads", lambda: 32)
    with decode.borrow_threads(16):
        pass
    assert calls == [], "a caller that already has more threads keeps them"


def test_sixteen_bit_grayscale_is_scaled_not_clipped():
    from PIL import Image
    from svg_npu import model as oracle

    values = np.linspace(0, 4095, 64).astype(np.uint16).reshape(8, 8)
    image = Image.fromarray(values)
    assert image.mode.startswith("I;16")
    grey = oracle.normalize_grayscale_depth(image)
    assert grey.mode == "L"
    assert int(np.asarray(grey).max()) == 16, "4095 / 257 is 16, not 255"
    assert int(np.asarray(oracle.flatten_alpha(image)).max()) == 16, \
        "convert('RGB') clips 16-bit samples instead of scaling them"
    rgb = Image.new("RGB", (2, 2), (10, 20, 30))
    assert np.array_equal(np.asarray(oracle.flatten_alpha(rgb)), np.asarray(rgb))


# -- CLI contracts ----------------------------------------------------------
def test_extract_svg_accepts_a_nested_root_whole():
    nested = ("<svg xmlns='http://www.w3.org/2000/svg'><g><svg x='1' y='1'>"
              "<rect width='2' height='2'/></svg></g><rect width='4' height='4'/></svg>")
    assert cli.extract_svg(nested) == nested, "an inner close must not truncate the root"
    assert cli.extract_svg("here: " + nested + " done") == nested
    assert cli.extract_svg("<svg/>") == "<svg/>"


def test_extract_svg_accepts_only_complete_parseable_markup():
    assert cli.extract_svg("<svg xmlns='http://www.w3.org/2000/svg'><rect/></svg>") is not None
    assert cli.extract_svg("no markup here") is None
    assert cli.extract_svg("<svg><rect></svg>") is None, "malformed XML must not promote"
    assert cli.extract_svg("<svg><rect>") is None
    assert cli.extract_svg("<svgfoo></svgfoo>") is None, "root local name must be svg"
    assert cli.extract_svg("text <svg a='1'>ok</svg> tail") == "<svg a='1'>ok</svg>"


def test_serve_refuses_a_positional_image_and_requires_one_otherwise(capsys):
    assert cli.main(["--serve", "assets/logo.png"]) == 1
    assert "--serve reads image paths from stdin" in capsys.readouterr().err
    assert cli.main([]) == 1
    assert "an image is required" in capsys.readouterr().err


def test_check_limits():
    assert cli.check_limits(1) == 1
    assert cli.check_limits(spec.MAX_NEW_TOKENS) == spec.MAX_NEW_TOKENS
    assert cli.check_limits(8, 1000) == 1008
    for bad in (0, -1, spec.MAX_NEW_TOKENS + 1):
        with pytest.raises(cli.CliError):
            cli.check_limits(bad)
    with pytest.raises(cli.CliError):
        cli.check_limits(1, spec.MAX_POSITIONS)


def test_require_absent_refuses_existing_outputs(tmp_path):
    cli.require_absent(cli.output_targets(tmp_path, False))
    (tmp_path / cli.SVG_NAME).write_text("stale", encoding="utf-8")
    with pytest.raises(cli.CliError):
        cli.require_absent(cli.output_targets(tmp_path, False))
    with pytest.raises(cli.CliError):
        cli.require_absent(cli.output_targets(tmp_path, True))


def test_check_image_rejects_missing_and_unreadable(tmp_path):
    with pytest.raises(cli.CliError):
        cli.check_image(tmp_path / "absent.png")
    junk = tmp_path / "junk.png"
    junk.write_bytes(b"not an image")
    with pytest.raises(cli.CliError):
        cli.check_image(junk)


# -- image contract ---------------------------------------------------------
def test_prepare_image_pads_transparent_non_square_input(tmp_path):
    from PIL import Image
    source = Image.new("RGBA", (400, 200), (0, 0, 0, 0))
    source.paste((200, 30, 40, 255), (200, 0, 400, 200))
    path = tmp_path / "input.png"
    source.save(path)

    from svg_npu import model as oracle
    got = oracle.prepare_image(path)
    assert got.size == (2048, 2048) and got.mode == "RGB"
    pixels = np.asarray(got)
    assert tuple(pixels[0, 0]) == (127, 127, 127), "padding must be the gray canvas"
    assert tuple(pixels[1024, 1600])[:3] == (200, 30, 40), "the opaque half must survive"
    assert tuple(pixels[1024, 300])[:3] == (255, 255, 255), "alpha must composite onto white"
    assert pixels.min() > 0, "no transparent pixel may come out black"


def test_prepare_image_honours_exif_orientation(tmp_path):
    from PIL import Image
    source = Image.new("RGB", (400, 200), (10, 200, 30))
    exif = source.getexif()
    exif[274] = 6                      # rotate 90 CW on display -> 200 x 400
    path = tmp_path / "rotated.png"
    source.save(path, exif=exif)

    from svg_npu import model as oracle
    pixels = np.asarray(oracle.prepare_image(path))
    assert tuple(pixels[1024, 1024])[:3] == (10, 200, 30)
    assert tuple(pixels[1024, 100])[:3] == (127, 127, 127), \
        "the portrait orientation must leave gray at the sides"


def test_prefix_token_ids_place_1057_image_rows():
    class Tokenizer:
        def encode(self, text, add_special_tokens=False):
            assert add_special_tokens is False
            return [11, 12, 13]

    from svg_npu import model as oracle
    ids = oracle.prefix_token_ids(Tokenizer())
    assert spec.IMAGE_ROWS == 1057
    assert ids[0] == spec.BOS_TOKEN_ID
    assert ids[1:1 + spec.IMAGE_ROWS] == [spec.IMAGE_TOKEN_ID] * spec.IMAGE_ROWS
    assert ids[1 + spec.IMAGE_ROWS:] == [11, 12, 13]
    assert len(ids) == 1 + 1057 + 3


# -- packed artifacts fail closed -------------------------------------------
def _synthetic_pack(tmp_path):
    directory = spec.pack_dir(tmp_path)
    directory.mkdir(parents=True)
    manifest = spec.manifest_document()
    (directory / spec.MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")
    for name, tensors in manifest["shards"].items():
        with open(directory / name, "wb") as shard:
            shard.truncate(8 + sum(tensors.values()))
    return directory, manifest


def test_require_pack_fails_closed(tmp_path):
    directory, manifest = _synthetic_pack(tmp_path)
    assert spec.require_pack(tmp_path) == directory

    wrong = json.loads(json.dumps(manifest))
    wrong["revision"] = "0" * 40
    (directory / spec.MANIFEST).write_text(json.dumps(wrong), encoding="utf-8")
    with pytest.raises(spec.PackError, match="rebuild in an empty cache"):
        spec.require_pack(tmp_path)

    (directory / spec.MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")
    (directory / "head.safetensors").unlink()
    with pytest.raises(spec.PackError, match="missing shard"):
        spec.require_pack(tmp_path)

    (directory / "head.safetensors").write_bytes(b"\x00" * 8)
    with pytest.raises(spec.PackError, match="rebuild in an empty cache"):
        spec.require_pack(tmp_path)


def test_require_build_names_the_compile_command(tmp_path):
    from svg_npu import gemv
    with pytest.raises(gemv.BuildError, match="python -m svg_npu.gemv"):
        gemv.require_build(tmp_path)


def test_preflight_rejects_a_non_hrx_runtime(monkeypatch, tmp_path):
    from svg_npu import gemv
    monkeypatch.setenv("NPU_RUNTIME", "xrt")
    monkeypatch.setenv("LIBHRX_DIR", str(tmp_path))
    with pytest.raises(RuntimeError, match="only on HRX"):
        gemv.preflight()


# -- refusals that must precede device work and downloads -------------------
def test_help_needs_no_toolchain():
    script = (
        "import sys, infer_npu\n"
        "try:\n"
        "    infer_npu.main(['--help'])\n"
        "except SystemExit as exit_info:\n"
        "    assert exit_info.code == 0\n"
        "print(','.join(m for m in ('aie', 'iron', 'mlir_aie', 'torch') if m in sys.modules),\n"
        "      file=sys.stderr)\n")
    result = subprocess.run(
        [sys.executable, "-c", script], cwd=Path(__file__).resolve().parent.parent,
        capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr
    assert "usage: infer_npu.py" in result.stdout
    assert result.stderr.strip() == "", f"--help imported {result.stderr.strip()}"


@pytest.mark.skipif(not Path("/sys/class/accel").is_dir(), reason="no XDNA2 accel class")
def test_missing_librx_fails_before_any_download(tmp_path):
    from PIL import Image
    image = tmp_path / "x.png"
    Image.new("RGB", (64, 64), (1, 2, 3)).save(image)
    cache = tmp_path / "cache"
    environment = dict(os.environ, LIBHRX_DIR=str(tmp_path / "nowhere"), NPU_RUNTIME="hrx")
    result = subprocess.run(
        [sys.executable, "infer_npu.py", str(image), "--cache-dir", str(cache)],
        cwd=Path(__file__).resolve().parent.parent, env=environment,
        capture_output=True, text=True, timeout=900)
    assert result.returncode != 0, result.stdout
    assert "libhrx.so" in result.stderr, result.stderr
    assert not cache.exists(), "it must fail before the model download starts"


# -- per-image prefix cache and sampling -------------------------------------
def test_image_cache_is_a_bounded_lru():
    cache = cli.ImageCache(2)
    cache.put("a", 1)
    cache.put("b", 2)
    assert cache.get("a") == 1 and len(cache) == 2
    cache.put("c", 3)                      # "a" was just used, so "b" goes
    assert cache.get("b") is None
    assert cache.get("a") == 1 and cache.get("c") == 3 and len(cache) == 2
    disabled = cli.ImageCache(0)
    disabled.put("x", 1)
    assert len(disabled) == 0 and disabled.get("x") is None


def test_sample_token_is_greedy_at_zero_and_reproducible_above():
    logits = torch.tensor([0.1, 5.0, -2.0, 3.0])
    assert cli.sample_token(logits, 0.0) == 1
    assert cli.sample_token(logits, 0.0, torch.Generator().manual_seed(3)) == 1
    generator = torch.Generator().manual_seed(5)
    first = cli.sample_token(torch.zeros(64), 1.0, generator)
    second = cli.sample_token(torch.zeros(64), 1.0, generator)
    fresh = cli.sample_token(torch.zeros(64), 1.0, torch.Generator().manual_seed(5))
    assert fresh == first, "the same seed must reproduce the first draw"
    assert 0 <= first < 64 and 0 <= second < 64


def test_image_key_depends_on_the_pixels():
    from PIL import Image

    first = Image.new("RGB", (4, 4), (10, 20, 30))
    same = Image.new("RGB", (4, 4), (10, 20, 30))
    other = Image.new("RGB", (4, 4), (10, 20, 31))
    assert cli.image_key(first) == cli.image_key(same)
    assert cli.image_key(first) != cli.image_key(other)


def test_sample_dirs_keep_the_single_sample_layout():
    base = Path("out")
    assert cli.sample_dir(base, 0, 1) == base
    assert cli.sample_dir(base, 0, 3) == base / "sample-1"
    assert cli.sample_dir(base, 2, 3) == base / "sample-3"


def test_generation_flags_are_validated():
    parser = cli.build_parser()
    for extra in (["--temperature", "-1"], ["--samples", "0"], ["--cache-images", "-1"],
                  ["--max-new-tokens", "0"]):
        with pytest.raises(cli.CliError):
            cli.check_generation(parser.parse_args(["image.png", *extra]))
    cli.check_generation(parser.parse_args(["image.png", "--temperature", "0.8",
                                            "--samples", "4", "--cache-images", "2"]))
