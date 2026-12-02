# SPDX-License-Identifier: Apache-2.0
# Derived from npu-wrench npuwrench/layout.py (Copyright (C) 2026 boxwrench,
# Apache-2.0), itself derived from amd/IRON iron/operators/flm/*/reference.py
# (Copyright (C) 2026 Advanced Micro Devices, Inc., Apache-2.0). See NOTICE.
"""The q4nx block order ExpertGEMV reads, its inverse, and the dequantizer.

A q4nx blob holds ``M_TILE`` out-features by ``K_TILE`` in-features per block:
``GROUP``-wide bf16 scales, then bf16 minima, then 4-bit codes
(``min + scale * code``). The GEMV design fixes the block order: out-feature
``n`` is ``((round * cols + col) * rows + row) * 32 + m`` and its k-th block
sits at ``((round * cols + col) * k_blocks + k) * rows + row``. A column
therefore reads one contiguous run of ``k_blocks * rows`` blocks per round and
the rows pull one block each.

The constants match ``iron.operators.flm.q4nx`` at the pinned IRON revision;
``tests/test_npu.py`` asserts that equality so a format drift cannot pass
silently.
"""

import numpy as np

M_TILE, K_TILE, GROUP = 32, 256, 32
BITS_PER_WEIGHT = 4 + 2 * 16 // GROUP
BLOCK_BYTES = M_TILE * K_TILE * BITS_PER_WEIGHT // 8
GROUP_N = M_TILE
COLS, ROWS = 4, 4
BROWS = 8 * 32 * 2  # bf16 scale and min pairs per block


def packed_bytes(n_weights: int) -> int:
    """Bytes holding ``n_weights`` in q4nx packing."""
    return n_weights * BITS_PER_WEIGHT // 8


def dest_index(n0, k0, dim, cols=COLS, rows=ROWS) -> int:
    """Blob block index of the block whose first weight is ``(n0, k0)``."""
    k_blocks = dim // K_TILE
    slice_ = n0 // (rows * GROUP_N)
    rnd, col = divmod(slice_, cols)
    row = (n0 % (rows * GROUP_N)) // GROUP_N
    return ((rnd * cols + col) * k_blocks + k0 // K_TILE) * rows + row


def dest_origin(index, dim, cols=COLS, rows=ROWS):
    """``(n0, k0)`` of blob block ``index``."""
    k_blocks = dim // K_TILE
    q, row = divmod(index, rows)
    slice_, k = divmod(q, k_blocks)
    rnd, col = divmod(slice_, cols)
    return (rnd * cols + col) * rows * GROUP_N + row * GROUP_N, k * K_TILE


def block_origins(dim, n_out, cols=COLS, rows=ROWS):
    """``(n0, k0)`` per blob block, in blob order."""
    per_round = cols * rows * GROUP_N
    return [dest_origin(i, dim, cols, rows)
            for i in range(n_out // per_round * cols * (dim // K_TILE) * rows)]


def bf16_to_f32(u16):
    """bf16 bit patterns to their float32 values."""
    return (np.asarray(u16).astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16_bits(x):
    """Round to nearest even bf16, as the encoder and the device epilogue do."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32).copy()
    lsb = (u >> 16) & 1
    u = u + 0x7FFF + lsb
    return (u >> 16).astype(np.uint16)


def dequantize_block(block):
    """One q4nx block to its ``(M_TILE, K_TILE)`` float64 weights."""
    groups = K_TILE // GROUP
    params = bf16_to_f32(np.frombuffer(block[:4 * groups * M_TILE], "<u2"))
    scales, mins = params.reshape(2, groups, M_TILE).astype(np.float64)
    packed = np.frombuffer(block[4 * groups * M_TILE:], np.uint8)
    codes = np.empty(M_TILE * K_TILE, np.float64)
    codes[0::2], codes[1::2] = packed & 15, packed >> 4
    codes = codes.reshape(M_TILE // 16, K_TILE // 32, 32, 16)
    codes = codes.transpose(0, 3, 1, 2).reshape(M_TILE, K_TILE)
    k_group = np.arange(K_TILE) // GROUP
    return mins[k_group].T + scales[k_group].T * codes


def dequantize_layout(qw, dim, n_out, cols=COLS, rows=ROWS):
    """A blob in this layout to ``(n_out, dim)`` float64 weights, out-major."""
    b = np.asarray(qw).view(np.uint8).reshape(-1, BLOCK_BYTES)
    origins = block_origins(dim, n_out, cols, rows)
    if len(b) != len(origins):
        raise ValueError(f"blob holds {len(b)} blocks, layout wants {len(origins)}")
    out = np.empty((n_out, dim), np.float64)
    for i, (n0, k0) in enumerate(origins):
        out[n0:n0 + GROUP_N, k0:k0 + K_TILE] = dequantize_block(b[i])
    return out


def gemv_reference(qw, dim, n_out, x, cols=COLS, rows=ROWS):
    """Packed matrix times ``x`` in float64: the device GEMV's oracle."""
    return dequantize_layout(qw, dim, n_out, cols, rows) @ np.asarray(x, np.float64)
