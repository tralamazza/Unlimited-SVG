# SPDX-License-Identifier: Apache-2.0
"""Build and load the optional FP32-span CPU attention kernel.

``python -m svg_npu.cpu_attention --cache-dir DIR`` compiles
``svg_npu/cpu_attention.cc`` into
``DIR/cpu-attention-v1/<sha256 of that source>/attention.so`` with
``g++ -std=c++20 -O3 -march=x86-64 -fPIC -shared -fopenmp``. The artifact is
keyed by its own source, so an edit never reuses a stale library, and the
shared NPU build, pack format and CLI stay untouched.

Inference never compiles: ``svg_npu.decode.Decoder`` takes the callable
``load`` returns, and it returns ``None`` -- leaving the public SDPA path in
place -- when this host, this cache or this compiler cannot supply it. A
present but unloadable artifact is an error rather than a silent fallback.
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

from . import spec

DIRNAME = "cpu-attention-v1"
LIBRARY = "attention.so"
SOURCE = Path(__file__).with_name("cpu_attention.cc")
COMPILER = "g++"
FLAGS = ("-std=c++20", "-O3", "-march=x86-64", "-fPIC", "-shared", "-fopenmp")
BUILD_HINT = f"run `python -m svg_npu.cpu_attention --cache-dir {{cache}}`"
#: Threads for the kernel's own OpenMP team. It is a standalone region called
#: from single-threaded Python, so it does not follow torch's intra-op pool:
#: the short path keeps its qualified pool, and the kernel gets 16 whenever it
#: runs (bit-identical at any team size). ``SVG_ATTENTION_THREADS`` overrides.
THREADS = 16


class CpuAttentionError(RuntimeError):
    """The artifact cannot be built or loaded on this host."""


def _native() -> bool:
    return sys.platform.startswith("linux") and platform.machine() in ("x86_64", "amd64")


def source_key() -> str:
    return hashlib.sha256(SOURCE.read_bytes()).hexdigest()


def _team() -> int:
    forced = os.environ.get("SVG_ATTENTION_THREADS")
    if forced:
        return max(1, int(forced))
    return min(THREADS, os.cpu_count() or 1)


def artifact(cache_dir: Path) -> Path:
    return Path(cache_dir) / DIRNAME / source_key() / LIBRARY


def build(cache_dir: Path) -> Path:
    """Compile the one artifact this source keys, and publish it atomically."""
    target = artifact(cache_dir)
    if target.is_file():
        return target
    if not _native():
        raise CpuAttentionError(f"cpu attention needs Linux x86-64, not "
                                f"{sys.platform}/{platform.machine()}")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.parent / f".{LIBRARY}.{os.getpid()}.{time.time_ns()}"
    command = [COMPILER, *FLAGS, str(SOURCE), "-o", str(temporary)]
    try:
        completed = subprocess.run(command, capture_output=True, text=True)
    except OSError as error:
        raise CpuAttentionError(f"cannot run {COMPILER}: {error}; install a C++20 "
                                f"compiler and {BUILD_HINT.format(cache=cache_dir)}") from error
    if completed.returncode != 0:
        temporary.unlink(missing_ok=True)
        raise CpuAttentionError(f"{COMPILER} failed ({completed.returncode}): "
                                f"{completed.stderr.strip() or completed.stdout.strip()}")
    os.replace(temporary, target)
    return target


def load(cache_dir: Path):
    """``(query, k, v, length) -> flat BF16`` or ``None``; never compiles."""
    if not _native():
        return None
    path = artifact(cache_dir)
    if not path.is_file():
        return None
    try:
        library = ctypes.CDLL(str(path))
        supported = library.svg_attention_supported_v1
        kernel = library.svg_attention_v1
    except (OSError, AttributeError) as error:
        raise CpuAttentionError(
            f"{path} is not the cpu_attention ABI this tree expects ({error}); "
            + BUILD_HINT.format(cache=Path(cache_dir))) from error
    supported.restype = ctypes.c_int
    supported.argtypes = []
    kernel.restype = None
    kernel.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                       ctypes.c_int, ctypes.c_int, ctypes.c_int]
    if not supported():
        return None
    import torch

    heads, dim = spec.NUM_HEADS, spec.HEAD_DIM

    def attention(query, k, v, length: int):
        capacity = int(k.shape[2])
        if (query.device.type != "cpu" or query.dtype != torch.bfloat16
                or tuple(query.shape) != (heads, dim) or not query.is_contiguous()):
            raise CpuAttentionError("cpu attention needs a contiguous CPU BF16 query [10,128]")
        if (k.device.type != "cpu" or k.dtype != torch.bfloat16
                or tuple(k.shape) != (1, heads, capacity, dim) or not k.is_contiguous()
                or tuple(v.shape) != tuple(k.shape) or not v.is_contiguous()):
            raise CpuAttentionError(
                f"cpu attention needs contiguous CPU BF16 K/V [1,10,{capacity},128]")
        if not 1 <= length <= capacity or capacity > spec.MAX_POSITIONS:
            raise CpuAttentionError(
                f"live length {length} is outside 1..{min(capacity, spec.MAX_POSITIONS)} "
                f"of a {capacity}-row cache")
        out = torch.empty(heads * dim, dtype=torch.bfloat16)
        kernel(query.data_ptr(), k.data_ptr(), v.data_ptr(), out.data_ptr(),
               capacity, int(length), _team())
        return out

    return attention


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m svg_npu.cpu_attention",
        description=__doc__.splitlines()[0],
        epilog="an operator enables the path for a cache with exactly: "
               "python -m svg_npu.cpu_attention --cache-dir DIR")
    parser.add_argument("--cache-dir", type=Path, default=spec.DEFAULT_CACHE_DIR,
                        help="build root (default: %(default)s)")
    args = parser.parse_args(argv)
    cache_dir = Path(args.cache_dir).expanduser().resolve()
    try:
        path = build(cache_dir)
    except CpuAttentionError as error:
        print(f"cpu attention build failed: {error}", file=sys.stderr)
        return 1
    print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
