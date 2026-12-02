# SPDX-License-Identifier: Apache-2.0
"""Build and load the optional fused global-SAM-attention kernel.

``python -m svg_npu.vision_attention --cache-dir DIR`` compiles
``svg_npu/vision_attention.cc`` into
``DIR/vision-attention-v1/<sha256 of that source>/attention.so`` with
``g++ -std=c++20 -O3 -march=x86-64 -fPIC -shared -fopenmp``. The artifact is
keyed by its own source, so an edit never reuses a stale library, and the
pack, the NPU build and the pinned checkpoint stay untouched.

The kernel replaces the four global SAM attention blocks' chunked SDPA calls:
it rebuilds the separable relative-position bias in registers instead of
writing a ``[128, 16384]`` mask per query chunk. Geometry is the pinned
tower's -- 12 heads, head dimension 64, a 128x128 key grid -- so ``load``
returns ``None`` unless that holds, and the caller falls back to the chunked
path unchanged.
"""

import argparse
import ctypes
import hashlib
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

DIRNAME = "vision-attention-v1"
LIBRARY = "attention.so"
SOURCE = Path(__file__).with_name("vision_attention.cc")
COMPILER = "g++"
FLAGS = ("-std=c++20", "-O3", "-march=x86-64", "-fPIC", "-shared", "-fopenmp")
BUILD_HINT = "run `python -m svg_npu.vision_attention --cache-dir {cache}`"
THREADS = 16        # the vision stage's own budget (model.vision_threads)

HEADS, DIM, GRID = 12, 64, 128
QUERIES = GRID * GRID
WINDOW, WINDOW_TOKENS = 14, 14 * 14


class VisionAttentionError(RuntimeError):
    """The artifact cannot be built or loaded on this host."""


def _native() -> bool:
    return sys.platform.startswith("linux") and platform.machine() in ("x86_64", "amd64")


def source_key() -> str:
    return hashlib.sha256(SOURCE.read_bytes()).hexdigest()


def artifact(cache_dir: Path) -> Path:
    return Path(cache_dir) / DIRNAME / source_key() / LIBRARY


def build(cache_dir: Path) -> Path:
    """Compile the one artifact this source keys, and publish it atomically."""
    target = artifact(cache_dir)
    if target.is_file():
        return target
    if not _native():
        raise VisionAttentionError(f"the vision kernel needs Linux x86-64, not "
                                   f"{sys.platform}/{platform.machine()}")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.parent / f".{LIBRARY}.{os.getpid()}.{time.time_ns()}"
    command = [COMPILER, *FLAGS, str(SOURCE), "-o", str(temporary)]
    try:
        completed = subprocess.run(command, capture_output=True, text=True)
    except OSError as error:
        raise VisionAttentionError(f"cannot run {COMPILER}: {error}; install a C++20 "
                                   f"compiler and {BUILD_HINT.format(cache=cache_dir)}") from error
    if completed.returncode != 0:
        temporary.unlink(missing_ok=True)
        raise VisionAttentionError(f"{COMPILER} failed ({completed.returncode}): "
                                   f"{completed.stderr.strip() or completed.stdout.strip()}")
    os.replace(temporary, target)
    return target


def load(cache_dir: Path):
    """``(q, k, v, rel_h, rel_w) -> [1, 12, 16384, 64] BF16`` or ``None``."""
    if not _native():
        return None
    path = artifact(cache_dir)
    if not path.is_file():
        return None
    try:
        library = ctypes.CDLL(str(path))
        supported = library.svg_vision_attention_supported_v1
        kernel = library.svg_vision_attention_v1
    except (OSError, AttributeError) as error:
        raise VisionAttentionError(
            f"{path} is not the vision_attention ABI this tree expects ({error}); "
            + BUILD_HINT.format(cache=Path(cache_dir))) from error
    supported.restype = ctypes.c_int
    supported.argtypes = []
    kernel.restype = None
    kernel.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                       ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                       ctypes.c_int, ctypes.c_int, ctypes.c_int]
    if not supported():
        return None
    import torch

    def attention(q, k, v, rel_h, rel_w):
        if (q.device.type != "cpu" or q.dtype != torch.bfloat16
                or tuple(q.shape) != (1, HEADS, QUERIES, DIM)
                or int(q.stride(3)) != 1 or int(q.stride(2)) < DIM):
            raise VisionAttentionError(
                f"vision attention needs a CPU BF16 q [1,12,{QUERIES},{DIM}] with "
                f"contiguous rows, got {tuple(q.shape)} strides {tuple(q.stride())}")
        if (tuple(k.shape) != tuple(q.shape) or tuple(v.shape) != tuple(q.shape)
                or tuple(k.stride()) != tuple(q.stride())
                or tuple(v.stride()) != tuple(q.stride())):
            raise VisionAttentionError("vision attention needs q, k and v with one layout")
        heads = rel_h.reshape(HEADS, QUERIES, GRID)
        widths = rel_w.reshape(HEADS, QUERIES, GRID)
        if not heads.is_contiguous() or not widths.is_contiguous():
            raise VisionAttentionError("vision attention needs contiguous rel_h/rel_w")
        # d-major keys and FP32 values: the two conversions the inner loops
        # would otherwise repeat per tile, done once per block by torch.
        keys = k.transpose(-1, -2).contiguous().float()
        values = v.contiguous().float()
        out = torch.empty(HEADS, QUERIES, DIM, dtype=torch.bfloat16)
        kernel(q.data_ptr(), keys.data_ptr(), values.data_ptr(),
               heads.data_ptr(), widths.data_ptr(), out.data_ptr(),
               int(q.stride(2)), int(q.stride(1)),
               min(THREADS, torch.get_num_threads()))
        return out.view(1, HEADS, QUERIES, DIM)

    return attention


def load_window(cache_dir: Path):
    """``(q, k, v, rel_h, rel_w) -> [windows, 14, 14, 768] BF16`` or ``None``."""
    if not _native():
        return None
    path = artifact(cache_dir)
    if not path.is_file():
        return None
    try:
        library = ctypes.CDLL(str(path))
        supported = library.svg_vision_attention_supported_v1
        kernel = library.svg_vision_window_v1
    except (OSError, AttributeError) as error:
        raise VisionAttentionError(
            f"{path} is not the vision_attention ABI this tree expects ({error}); "
            + BUILD_HINT.format(cache=Path(cache_dir))) from error
    supported.restype = ctypes.c_int
    supported.argtypes = []
    kernel.restype = None
    kernel.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                       ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                       ctypes.c_int, ctypes.c_int, ctypes.c_int,
                       ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    if not supported():
        return None
    import torch

    def attention(q, k, v, rel_h, rel_w):
        if (q.device.type != "cpu" or q.dtype != torch.bfloat16
                or q.dim() != 4 or tuple(q.shape[1:]) != (HEADS, WINDOW_TOKENS, DIM)
                or int(q.stride(3)) != 1 or int(q.stride(2)) < DIM):
            raise VisionAttentionError(
                f"windowed attention needs a CPU BF16 q [windows,12,{WINDOW_TOKENS},{DIM}] "
                f"with contiguous rows, got {tuple(q.shape)} strides {tuple(q.stride())}")
        if (tuple(k.shape) != tuple(q.shape) or tuple(v.shape) != tuple(q.shape)
                or tuple(k.stride()) != tuple(q.stride())
                or tuple(v.stride()) != tuple(q.stride())):
            raise VisionAttentionError("windowed attention needs q, k and v with one layout")
        windows = int(q.shape[0])
        heads = rel_h.reshape(windows, HEADS, WINDOW_TOKENS, WINDOW)
        widths = rel_w.reshape(windows, HEADS, WINDOW_TOKENS, WINDOW)
        if not heads.is_contiguous() or not widths.is_contiguous():
            raise VisionAttentionError("windowed attention needs contiguous rel_h/rel_w")
        if int(q.stride(0)) < WINDOW_TOKENS * DIM:
            raise VisionAttentionError("windowed attention needs dense window slabs")
        out = torch.empty(windows, WINDOW, WINDOW, HEADS * DIM, dtype=torch.bfloat16)
        kernel(q.data_ptr(), k.data_ptr(), v.data_ptr(),
               heads.data_ptr(), widths.data_ptr(), out.data_ptr(),
               int(q.stride(0)), int(q.stride(1)), int(q.stride(2)),
               WINDOW_TOKENS * HEADS * DIM, HEADS * DIM, DIM,
               min(THREADS, torch.get_num_threads()))
        return out

    return attention


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m svg_npu.vision_attention",
        description=__doc__.splitlines()[0],
        epilog="an operator enables the path for a cache with exactly: "
               "python -m svg_npu.vision_attention --cache-dir DIR")
    parser.add_argument("--cache-dir", type=Path, default=Path("~/.cache/unlimited-svg"),
                        help="build root (default: %(default)s)")
    args = parser.parse_args(argv)
    cache_dir = Path(args.cache_dir).expanduser().resolve()
    try:
        path = build(cache_dir)
    except VisionAttentionError as error:
        print(f"vision attention build failed: {error}", file=sys.stderr)
        return 1
    print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
