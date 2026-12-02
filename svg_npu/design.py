# SPDX-License-Identifier: Apache-2.0
# Derived from npu-wrench npuwrench/design.py (Copyright (C) 2026 boxwrench,
# Apache-2.0), itself derived from amd/IRON iron/operators/flm/lm_head/design.py
# (Copyright (C) 2026 Advanced Micro Devices, Inc., Apache-2.0). See NOTICE.
"""Two resident q4nx GEMV stages, 4 columns each, serving every linear layer.

Stage A (cols 0-3, K=1280) is size-agnostic: each core handles ONE round per
activation it acquires, and the instruction stream re-sends the activation
every round, so the output size (qkv 4096, o 1536, gate|up 2048) lives only in
the instruction stream. Stage D (cols 4-7, K=1024) is the FFN down projection
with the SwiGLU prologue (N=1536). Both stages are built into every variant, so
all variants share one xclbin and differ only in their instruction stream.
"""
import numpy as np
from aie.helpers.npdtypes import np_ndarray_type_get_shape
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import Buffer, ObjectFifo, Program, Runtime, TaskGroup, Worker
from aie.iron.controlflow import range_
from aie.iron.device import Tile
from ml_dtypes import bfloat16

# Absolute: DesignGenerator execs this file as a standalone module.
from svg_npu import layout, spec

COLS = layout.COLS
STACK_SIZE = 10 * 1024
bf16 = np.dtype[bfloat16]


def _set(dev, tag, dim, col0, kern, swiglu, rounds_per_x, wdepth=2):
    """Workers of one stage. ``rounds_per_x``: rounds a core runs per activation."""
    ROWS = len(dev.core_rows)
    w_blk_ty, x_ty, y_acc_ty, sums_ty, _ = kern.k_block.arg_types()
    y_blk_ty, _ = kern.k_epi.arg_types()
    (w_blk,) = np_ndarray_type_get_shape(w_blk_ty)
    IT = [Tile(col0 + j, 0) for j in range(COLS)]

    def core_fn(x_in, w_in, y_out, k_sums, k_zero, k_block, k_epi, y_acc, sums, hbuf):
        x = x_in.acquire(1)
        if swiglu:
            k_sums(x, hbuf, sums)
            x = hbuf
        else:
            k_sums(x, sums)
        for _ in range_(rounds_per_x):
            k_zero(y_acc)
            for k in range_(dim // layout.K_TILE):
                w = w_in.acquire(1)
                k_block(w, x, y_acc, sums, k)
                w_in.release(1)
            y = y_out.acquire(1)
            k_epi(y, y_acc)
            y_out.release(1)
        x_in.release(1)

    xin = 2 * dim if swiglu else dim
    of_x = ObjectFifo(np.ndarray[(xin,), bf16], name=f"{tag}x")
    x_prod = of_x.prod(tile=IT[0])
    workers, w_prods, y_conses = [], [], []
    for j in range(COLS):
        of_w = ObjectFifo(np.ndarray[(ROWS, w_blk), bf16], depth=wdepth, name=f"{tag}w{j}")
        w_prods.append(of_w.prod(tile=IT[j]))
        w_cores = of_w.cons().split([w_blk * i for i in range(ROWS)], obj_types=[w_blk_ty] * ROWS,
                                    names=[f"{tag}w{j}_{i}" for i in range(ROWS)])
        of_y = ObjectFifo(np.ndarray[(ROWS, layout.M_TILE), bf16], name=f"{tag}y{j}")
        y_conses.append(of_y.cons(tile=IT[j]))
        y_cores = of_y.prod().join([layout.M_TILE * i for i in range(ROWS)], obj_types=[y_blk_ty] * ROWS,
                                   names=[f"{tag}y{j}_{i}" for i in range(ROWS)])
        for i, row in enumerate(dev.core_rows):
            workers.append(Worker(
                core_fn,
                [of_x.cons(), w_cores[i].cons(), y_cores[i].prod(),
                 kern.k_swiglu if swiglu else kern.k_sums, kern.k_zero, kern.k_block,
                 kern.k_epi, Buffer(type=y_acc_ty, name=f"{tag}yacc_{i}_{j}"),
                 Buffer(type=sums_ty, name=f"{tag}sums_{i}_{j}"),
                 Buffer(type=x_ty if swiglu else np.ndarray[(16,), bf16], name=f"{tag}h_{i}_{j}")],
                tile=Tile(col0 + j, row), stack_size=STACK_SIZE))
    return dict(workers=workers, eps=[x_prod, w_prods, y_conses], dim=dim, xin=xin, rpx=rounds_per_x)


def uni_multi(dev, which, n_out, E, wdepth=2, win=2, *, kerns):
    """``E`` matrices of one stage in one dispatch.

    ``which`` is ``"A"`` (K=1280, any ``n_out`` that is a multiple of 512) or
    ``"D"`` (K=1024, the SwiGLU down, ``n_out`` 1536). Arguments are
    ``(Y, X, W0, ... W{E-1})``: Y is ``E * n_out`` wide, X is one activation for
    stage A and ``E`` gate|up activations for stage D.
    """
    ROWS = len(dev.core_rows)
    per_round = COLS * ROWS * layout.M_TILE
    A = _set(dev, "A", spec.A_DIM, 0, kerns[(spec.A_DIM, False)], False, 1, wdepth)
    Dd = _set(dev, "D", spec.D_DIM, COLS, kerns[(spec.D_DIM, True)], True,
              spec.FF_D_N // per_round, wdepth)
    S = {"A": A, "D": Dd}[which]
    rounds = n_out // per_round
    assert rounds * per_round == n_out and (which == "A" or n_out == spec.FF_D_N)
    dim = S["dim"]
    xin = S["xin"]
    per_x = which == "D"
    M_PER_COL = ROWS * layout.M_TILE
    W_PER_COL = layout.packed_bytes(M_PER_COL * dim) // 4
    wt = [TensorAccessPattern((rounds * COLS, W_PER_COL), i * W_PER_COL, [1, 1, 1, W_PER_COL], [0, 0, 0, 1])
          for i in range(rounds * COLS)]
    yt = [[TensorAccessPattern((E * n_out,), e * n_out + i * M_PER_COL, [1, 1, 1, M_PER_COL], [0, 0, 0, 1])
           for i in range(rounds * COLS)] for e in range(E)]
    xt = [TensorAccessPattern(((E if per_x else 1) * xin,), (e * xin if per_x else 0), [1, 1, 1, xin], [0, 0, 0, 1])
          for e in range(E)]
    y_ty = np.ndarray[(E * n_out,), bf16]
    x_ty = np.ndarray[((E if per_x else 1) * xin,), bf16]
    w_ty = np.ndarray[(layout.packed_bytes(n_out * dim) // 4,), np.dtype[np.uint32]]

    def sequence(Y, X, *rest):
        Ws = rest[:E]
        ax, aw, ay, dx, dw, dy = rest[E:]
        x_prod, w_prods, y_conses = (ax, aw, ay) if which == "A" else (dx, dw, dy)
        window = []
        for e in range(E):
            for rnd in range(rounds):
                tg = TaskGroup()
                if rnd % S["rpx"] == 0:
                    x_prod.fill(X, xt[e], wait=False, group=tg)
                for c in range(COLS):
                    i = rnd * COLS + c
                    y_conses[c].drain(Y, yt[e][i], wait=True, group=tg)
                    w_prods[c].fill(Ws[e], wt[i], wait=False, group=tg)
                window.append(tg)
                if len(window) > win:
                    window.pop(0).finish()
        for tg in window:
            tg.finish()

    rt = Runtime(sequence, [y_ty, x_ty] + [w_ty] * E + A["eps"] + Dd["eps"])
    return Program(dev, rt, workers=A["workers"] + Dd["workers"]).resolve_program()
