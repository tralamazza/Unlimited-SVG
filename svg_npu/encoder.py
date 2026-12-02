# SPDX-License-Identifier: Apache-2.0
# Derived from npu-wrench npuwrench/encoder.py (Copyright (C) 2026 boxwrench,
# Apache-2.0). See NOTICE.
"""MSE-searched q4nx encoder: same block bytes as the plain fit, better scale/min.

Per (32-k group, out-feature): try scale candidates around ``(max-min)/15``,
quantize, refit (scale, min) by least squares on the codes, keep the lowest
squared error. No activation weighting: the packing runs on the checkpoint
alone, so there is no recorded importance vector to weight by.
"""

import numpy as np

from . import layout
from .layout import GROUP, GROUP_N, K_TILE, f32_to_bf16_bits


def _bf16_round(x):
    return (f32_to_bf16_bits(x).astype(np.uint32) << 16).view(np.float32)


def fit(wg, steps=np.linspace(-0.6, 0.6, 13)):
    """``wg`` (``dim//GROUP``, GROUP, n) -> codes, scale, min of shape (dim//GROUP, n)."""
    mn0, mx0 = wg.min(1), wg.max(1)
    rng = np.maximum(mx0 - mn0, 1e-12)
    best = None
    for st in steps:
        sc = rng / (15.0 + st)
        mn = mn0.copy()
        for _ in range(2):
            q = np.rint((wg - mn[:, None]) / sc[:, None]).clip(0, 15)
            sw, sq, sqq = GROUP, q.sum(1), (q * q).sum(1)
            sv, sqv = wg.sum(1), (q * wg).sum(1)
            det = sw * sqq - sq * sq
            ok = det > 1e-20
            safe = np.where(ok, det, 1)
            sc_new = np.where(ok, (sw * sqv - sq * sv) / safe, sc)
            mn = np.where(ok, (sqq * sv - sq * sqv) / safe, mn)
            sc = np.where(sc_new <= 0, rng / 15.0, sc_new)
        scb, mnb = _bf16_round(sc), _bf16_round(mn)
        q = np.rint((wg - mnb[:, None]) / scb[:, None]).clip(0, 15)
        err = ((mnb[:, None] + scb[:, None] * q - wg) ** 2).sum(1)
        if best is None:
            best = [err, q, scb, mnb]
        else:
            b = err < best[0]
            best[0] = np.where(b, err, best[0])
            best[1] = np.where(b[:, None], q, best[1])
            best[2] = np.where(b, scb, best[2])
            best[3] = np.where(b, mnb, best[3])
    return best[1].astype(np.uint8), best[2], best[3]


def encode_layout_fast(W, dim, n_out, cols=layout.COLS, rows=layout.ROWS):
    """``(dim, n_out)`` in-feature-major weights to a blob in this layout."""
    W = np.asarray(W, np.float32)
    if W.shape != (dim, n_out):
        raise ValueError(f"expected ({dim}, {n_out}) weights, got {W.shape}")
    q, sc, mn = fit(W.reshape(dim // GROUP, GROUP, n_out))
    out = np.empty((len(layout.block_origins(dim, n_out, cols, rows)), layout.BLOCK_BYTES), np.uint8)
    g = K_TILE // GROUP
    for i, (n0, k0) in enumerate(layout.block_origins(dim, n_out, cols, rows)):
        gs = slice(k0 // GROUP, k0 // GROUP + g)
        qb = q[gs, :, n0:n0 + GROUP_N]
        qs = np.empty((2, K_TILE, 8), dtype=np.uint8)
        for p in range(2):
            for j in range(8):
                qs[p, :, j] = (qb[:, :, p * 16 + 2 * j] | (qb[:, :, p * 16 + 2 * j + 1] << 4)).reshape(-1)
        out[i] = np.concatenate([
            f32_to_bf16_bits(sc[gs, n0:n0 + GROUP_N]).view(np.uint8).reshape(-1),
            f32_to_bf16_bits(mn[gs, n0:n0 + GROUP_N]).view(np.uint8).reshape(-1),
            qs.reshape(-1),
        ])
    return out.reshape(-1)
