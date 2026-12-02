# SPDX-License-Identifier: Apache-2.0
"""Compile, load and dispatch the two resident q4nx GEMV stages.

``python -m svg_npu.gemv --cache-dir DIR`` compiles every dispatch variant
into ``DIR/aie2p-q4nx-v1/``: one common ``final.xclbin`` plus one
``insts_*.bin`` per variant. Inference never compiles: it requires the build,
the pack, and an HRX runtime, and fails closed otherwise.

Every linear layer of the decoder runs here — Q/K/V, output, the dense FFN, the
routed and shared experts, and the vocabulary head. Nothing on this side falls
back to CPU arithmetic for a failed device call.
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
import sys
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

from . import spec
from .spec import PackError

_BF16 = np.dtype(bfloat16)

BUILD_FORMAT = "unlimited-svg-aie2p"
BUILD_VERSION = 1
XCLBIN = "final.xclbin"
BUILD_MANIFEST = "build.json"
COMPILE_HINT = "run `python -m svg_npu.gemv --cache-dir {}`"

#: every dispatch variant: (stage, out-features, matrices per dispatch)
VARIANTS = (
    ("A", spec.QKV_N, 1),
    ("A", spec.O_N, 1),
    ("A", spec.FF_N, 1),
    ("A", spec.FF_N, 2),
    ("A", spec.FF_N, 3),
    ("D", spec.FF_D_N, 1),
    ("D", spec.FF_D_N, 2),
    ("D", spec.FF_D_N, 3),
    ("A", spec.HEAD_TILES * spec.HEAD_N, 1),
)
HEAD_N_OUT = spec.HEAD_TILES * spec.HEAD_N  # the whole vocabulary head, one dispatch
DENSE_GROUP = 3          # FFN chunks per dispatch: E=3 is the 5-buffer-arg ceiling
SOURCES = ("design.py", "op.py", "kernel.py", "q4nx_gemv.cc", "spec.py", "layout.py")


class BuildError(RuntimeError):
    """The compiled artifacts are absent, stale, or not one shared image."""


def insts_name(which: str, n_out: int, E: int) -> str:
    return f"insts_{which}{n_out}_E{E}.bin"


def _version(name: str) -> str:
    for candidate in (name, name.replace("-", "_"), name.replace("_", "-")):
        try:
            return importlib.metadata.version(candidate)
        except importlib.metadata.PackageNotFoundError:
            continue
    return "absent"


def source_hash() -> str:
    """The source + toolchain identity a build must match to be reused."""
    digest = hashlib.sha256()
    root = Path(__file__).resolve().parent
    for name in SOURCES:
        digest.update(name.encode())
        digest.update((root / name).read_bytes())
    digest.update(json.dumps({
        "format": BUILD_FORMAT, "version": BUILD_VERSION,
        "variants": [list(v) for v in VARIANTS],
        "mlir-aie": _version("mlir-aie"), "llvm-aie": _version("llvm-aie"),
        "iron": _version("iron"),
    }, sort_keys=True).encode())
    return digest.hexdigest()


def build(cache_dir: Path, log=print) -> Path:
    """Compile every variant and publish the shared image and its streams."""
    directory = spec.build_dir(cache_dir)
    try:
        require_build(cache_dir)
        return directory
    except BuildError:
        pass

    os.environ.setdefault("NPU_RUNTIME", "hrx")
    import aie.utils as aie_utils
    from aie.iron.device import NPU2
    from iron.common import AIEContext

    from .op import UniGEMV

    aie_utils.set_current_device(NPU2())
    directory.mkdir(parents=True, exist_ok=True)
    context = AIEContext(build_dir=directory, compiler="peano")
    ops = {(which, n_out, E): UniGEMV(which, n_out, E, context=context)
           for which, n_out, E in VARIANTS}

    images = {}
    for key, op in ops.items():
        log(f"compiling {key[0]} n_out={key[1]} E={key[2]}")
        op.compile()
        images[key] = Path(op.xclbin_artifact.filename)

    # The design is the same in every variant, so one image serves them all: the
    # packaged bytes differ only in their build id and timestamp. Equal size plus
    # the kernels phase's per-variant results are what prove it.
    sizes = {key: path.stat().st_size for key, path in images.items()}
    if len(set(sizes.values())) != 1:
        raise BuildError(f"variants produced differently sized xclbins: {sizes}")
    hashes = {key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in images.items()}
    image = next(iter(images.values()))
    xclbin = directory / XCLBIN
    xclbin.write_bytes(image.read_bytes())

    for key, op in ops.items():
        stream = Path(op.insts_artifact.filename)
        (directory / insts_name(*key)).write_bytes(stream.read_bytes())

    document = {
        "format": BUILD_FORMAT,
        "version": BUILD_VERSION,
        "hash": source_hash(),
        "xclbin": XCLBIN,
        "xclbin_sha256": hashlib.sha256(xclbin.read_bytes()).hexdigest(),
        "variant_xclbin_sha256": {f"{w}{n}_E{e}": hashes[(w, n, e)] for w, n, e in VARIANTS},
        "insts": {f"{w}{n}_E{e}": insts_name(w, n, e) for w, n, e in VARIANTS},
    }
    temporary = directory / f"{BUILD_MANIFEST}.tmp"
    temporary.write_text(json.dumps(document, indent=1))
    os.replace(temporary, directory / BUILD_MANIFEST)
    log(f"published {xclbin} and {len(VARIANTS)} instruction streams in {directory}")
    return directory


def require_build(cache_dir: Path):
    """``{(which, n_out, E): stream_path}`` after proving the build is this one."""
    directory = spec.build_dir(cache_dir)
    path = directory / BUILD_MANIFEST
    if not path.is_file():
        raise BuildError(f"no compiled artifacts in {directory}; "
                         + COMPILE_HINT.format(cache_dir))
    try:
        document = json.loads(path.read_text())
    except (OSError, ValueError) as error:
        raise BuildError(f"unreadable {path}: {error}; "
                         + COMPILE_HINT.format(cache_dir)) from error
    if document.get("hash") != source_hash():
        raise BuildError(f"{path} was built from other sources or another toolchain; "
                         + COMPILE_HINT.format(cache_dir))
    if document.get("format") != BUILD_FORMAT or document.get("version") != BUILD_VERSION:
        raise BuildError(f"{path} is not a {BUILD_FORMAT} v{BUILD_VERSION} build; "
                         + COMPILE_HINT.format(cache_dir))
    image = directory / XCLBIN
    if not image.is_file() or image.stat().st_size == 0:
        raise BuildError(f"missing {image}; " + COMPILE_HINT.format(cache_dir))
    streams = {}
    for which, n_out, E in VARIANTS:
        name = insts_name(which, n_out, E)
        stream = directory / name
        if document.get("insts", {}).get(f"{which}{n_out}_E{E}") != name:
            raise BuildError(f"{path} does not name {name}; "
                             + COMPILE_HINT.format(cache_dir))
        if not stream.is_file() or stream.stat().st_size == 0:
            raise BuildError(f"missing instruction stream {stream}; "
                             + COMPILE_HINT.format(cache_dir))
        streams[(which, n_out, E)] = stream
    return streams


def preflight() -> dict:
    """Require the HRX runtime and an accessible amdxdna device, before any load."""
    runtime = os.environ.get("NPU_RUNTIME")
    if runtime is not None and runtime.lower() != "hrx":
        raise RuntimeError(f"NPU_RUNTIME={runtime!r}; this path runs only on HRX")
    library_dir = os.environ.get("LIBHRX_DIR")
    if not library_dir:
        raise RuntimeError("LIBHRX_DIR is not set; point it at the directory holding libhrx.so")
    library = Path(library_dir) / "libhrx.so"
    if not library.is_file():
        raise RuntimeError(f"LIBHRX_DIR={library_dir!r} does not contain libhrx.so")
    candidates = sorted(Path("/sys/class/accel").glob("accel*"))
    if not candidates:
        raise RuntimeError("no /sys/class/accel device; Linux XDNA2 is unavailable")
    for entry in candidates:
        uevent = entry / "device" / "uevent"
        if not uevent.is_file():
            continue
        fields = dict(line.split("=", 1) for line in uevent.read_text().splitlines() if "=" in line)
        if fields.get("DRIVER") != "amdxdna":
            continue
        node = Path("/dev/accel") / entry.name
        if not node.exists():
            raise RuntimeError(f"{entry.name} is bound to amdxdna but {node} is missing")
        if not os.access(node, os.R_OK | os.W_OK):
            raise RuntimeError(f"{node} is not readable and writable by this user")
        return {"device": fields.get("PCI_SLOT_NAME", "?"), "driver": "amdxdna",
                "node": str(node), "libhrx": str(library)}
    raise RuntimeError("no amdxdna-bound accel device; Linux XDNA2 is unavailable")


def _bf16(x) -> np.ndarray:
    return np.ascontiguousarray(x, dtype=np.float32).astype(_BF16)


class Device:
    """The resident two-stage program plus the packed weights it reads."""

    def __init__(self, cache_dir: Path, log=print, grouped: bool = True,
                 flush_weights: bool = False):
        self.preflight = preflight()
        self.grouped = grouped
        self.flush_weights = flush_weights
        self.dispatches = {"qkv": 0, "o": 0, "ffn": 0, "head": 0}
        self.chains = 0
        self.device_ns = 0
        self.pack = spec.require_pack(cache_dir)
        streams = require_build(cache_dir)
        log(f"loading {Path(self.pack).name} on {self.preflight['device']}")
        self._open(cache_dir, streams)
        self._load_weights()
        self._allocate()

    # -- setup -------------------------------------------------------------
    def _open(self, cache_dir: Path, streams) -> None:
        os.environ.setdefault("NPU_RUNTIME", "hrx")
        import aie.utils as aie_utils
        from aie.iron.device import NPU2
        from aie.utils.hostruntime.hrxruntime.hostruntime import HRXHostRuntime
        from aie.utils.hostruntime.hrxruntime.tensor import HRXTensor
        from aie.utils.npukernel import NPUKernel

        self._HRXTensor = HRXTensor
        aie_utils.set_current_device(NPU2())
        self.rt = HRXHostRuntime()
        image = spec.build_dir(cache_dir) / XCLBIN
        self.handles = {key: self.rt.load(NPUKernel(str(image), str(stream)))
                        for key, stream in streams.items()}

    def _load_weights(self) -> None:
        from safetensors import safe_open
        self.weights = []
        for layer in range(spec.NUM_LAYERS):
            with safe_open(str(Path(self.pack) / f"layer_{layer:02d}.safetensors"),
                           framework="np") as shard:
                entries = spec.layer_entries(layer)
                record = {
                    "qkv": self._weight(shard.get_tensor("qkv")),
                    "o": self._weight(shard.get_tensor("o")),
                    "gu": [self._weight(shard.get_tensor(f"ff.{i}.gu")) for i in range(entries)],
                    "down": [self._weight(shard.get_tensor(f"ff.{i}.down")) for i in range(entries)],
                }
            self.weights.append(record)
        with safe_open(str(Path(self.pack) / "head.safetensors"), framework="np") as shard:
            # Tile t's blocks occupy the wide blob's range starting at
            # t * packed_bytes(HEAD_N * A_DIM), so row order is blob order.
            self.head_weights = [self._weight(np.concatenate(
                [shard.get_tensor(f"lm.{t}") for t in range(spec.HEAD_TILES)]))]
        self.set_weight_flush(self.flush_weights)

    def _weight(self, blob):
        # Flushed once by the constructor; the per-dispatch flush is redundant for
        # a buffer nothing ever writes again, so it is switched off below. The
        # switch is a qualification control (see set_weight_flush), not a knob.
        return self._HRXTensor(np.ascontiguousarray(blob), dtype=np.uint8)

    def set_weight_flush(self, enabled: bool) -> None:
        """Re-flush the packed weights on every dispatch, or stop doing that."""
        for tensor in self._all_weights():
            if enabled:
                tensor.__dict__.pop("_sync_to_device", None)
            else:
                tensor._sync_to_device = lambda: None

    def _all_weights(self):
        for layer in self.weights:
            yield layer["qkv"]
            yield layer["o"]
            yield from layer["gu"]
            yield from layer["down"]
        yield from self.head_weights

    def _buffer(self, count: int):
        return self._HRXTensor((count,), dtype=_BF16)

    def _allocate(self) -> None:
        gu, down = spec.FF_N, spec.FF_D_N
        self.bx = self._buffer(spec.A_DIM)
        self.bqkv = self._buffer(spec.QKV_N)
        self.bo = self._buffer(spec.O_N)
        self.bgu = [self._buffer(gu) for _ in range(spec.DENSE_CHUNKS)]
        self.bd = [self._buffer(down) for _ in range(spec.DENSE_CHUNKS)]
        self.bgu3 = [self._buffer(3 * gu) for _ in range(2)]
        self.bgu2 = self._buffer(2 * gu)
        self.bd3 = [self._buffer(3 * down) for _ in range(2)]
        self.bd2 = self._buffer(2 * down)
        self.blm = self._buffer(HEAD_N_OUT)

    # -- dispatch ----------------------------------------------------------
    @property
    def placement(self):
        """The device identity, once work has actually completed on it."""
        return self.preflight["device"] if any(self.dispatches.values()) else None

    @property
    def weight_bytes(self) -> dict:
        """Packed bytes one decode step streams, by dispatch kind.

        A sparse layer reads the six routed experts plus the two shared halves,
        not all 66 entries, so this is the per-token traffic (~408 MB) and not
        the resident size.
        """
        entry = spec.gu_bytes() + spec.down_bytes()
        return {"qkv": spec.NUM_LAYERS * spec.a_bytes(spec.QKV_N),
                "o": spec.NUM_LAYERS * spec.a_bytes(spec.O_N),
                "ffn": (spec.DENSE_CHUNKS
                        + (spec.NUM_LAYERS - 1)
                        * (spec.N_EXPERTS_PER_TOK + spec.SHARED_ENTRIES)) * entry,
                "head": spec.HEAD_TILES * spec.a_bytes(spec.HEAD_N)}

    def _run(self, chain, kind: str) -> None:
        self._dispatch(chain)
        self.dispatches[kind] += len(chain)

    def _dispatch(self, chain) -> None:
        """Submit one chain and account for it only after the driver reports success."""
        result = self.rt.run_chain(chain, fail_on_error=True)
        self.chains += 1
        # KernelResult carries the submit's own nanoseconds; getattr keeps this
        # from breaking if the runtime renames the field.
        self.device_ns += int(getattr(result, "npu_time", 0) or 0)

    def load_activation(self, x) -> None:
        """Stage the next stage-A activation (``A_DIM`` values)."""
        np.copyto(self.bx.numpy_view(), _bf16(x))

    def run_variant(self, which: str, n_out: int, E: int, args) -> None:
        """One dispatch of a named variant; ``args`` binds in the declared order."""
        self._dispatch([(self.handles[(which, n_out, E)], list(args))])

    @staticmethod
    def _read(buffer, live: int) -> np.ndarray:
        return buffer.numpy().astype(np.float32)[:live]

    def run_qkv(self, layer: int, x) -> np.ndarray:
        """Q, K, V of one token: the ``3 * 1280`` live rows, in that order."""
        self.load_activation(x)
        self._run([(self.handles[("A", spec.QKV_N, 1)],
                    [self.bqkv, self.bx, self.weights[layer]["qkv"]])], "qkv")
        return self.bqkv.numpy().astype(np.float32)[:3 * spec.HIDDEN_SIZE]

    def run_o(self, layer: int, attention: np.ndarray) -> np.ndarray:
        """The output projection of one token; live rows only."""
        self.load_activation(attention)
        self._run([(self.handles[("A", spec.O_N, 1)],
                    [self.bo, self.bx, self.weights[layer]["o"]])], "o")
        return self._read(self.bo, spec.HIDDEN_SIZE)

    def run_head(self, x) -> np.ndarray:
        """Live vocabulary logits: the whole head in one stage-A dispatch."""
        np.copyto(self.bx.numpy_view(), _bf16(x))
        self._run([(self.handles[("A", HEAD_N_OUT, 1)],
                    [self.blm, self.bx, self.head_weights[0]])], "head")
        return self.blm.numpy().astype(np.float32)[:spec.VOCAB_SIZE]

    def run_ffn(self, layer: int, x, experts=None, expert_weights=None):
        """The layer's FFN. Returns ``(routed, shared)``, both float32 (1280,).

        Dense layer 0: ``routed`` is the sum of the seven chunk down projections,
        ``DENSE_GROUP`` chunks per dispatch, and ``shared`` is zero. Sparse
        layers: ``routed`` is the six experts' outputs weighted in float32 and
        summed once, ``shared`` the two shared-MLP halves. Gate|up and down of
        one group run in one chain, so the intermediate never lands on the host
        and neither half is rounded before the caller combines them.
        """
        self.load_activation(x)
        layer_weights = self.weights[layer]
        if spec.layer_is_dense(layer):
            # 3+3+1 chunks on the E=3 variants: six chain entries instead of
            # fourteen, with the down stage reading each group's gate|up from the
            # one buffer the A stage wrote, exactly as the sparse path does.
            chain, downs = [], []
            wide = 0
            for start in range(0, spec.DENSE_CHUNKS, DENSE_GROUP):
                group = list(range(start, min(start + DENSE_GROUP, spec.DENSE_CHUNKS)))
                if len(group) == 1:
                    chunk = group[0]
                    chain.append((self.handles[("A", spec.FF_N, 1)],
                                  [self.bgu[chunk], self.bx, layer_weights["gu"][chunk]]))
                    chain.append((self.handles[("D", spec.FF_D_N, 1)],
                                  [self.bd[chunk], self.bgu[chunk],
                                   layer_weights["down"][chunk]]))
                    downs.append((self.bd[chunk], 1))
                else:
                    gate_up, down = self.bgu3[wide], self.bd3[wide]
                    wide += 1
                    chain.append((self.handles[("A", spec.FF_N, len(group))],
                                  [gate_up, self.bx]
                                  + [layer_weights["gu"][c] for c in group]))
                    chain.append((self.handles[("D", spec.FF_D_N, len(group))],
                                  [down, gate_up]
                                  + [layer_weights["down"][c] for c in group]))
                    downs.append((down, len(group)))
            self._run(chain, "ffn")
            routed = np.zeros(spec.HIDDEN_SIZE, np.float32)
            for buffer, count in downs:
                block = buffer.numpy().astype(np.float32)
                for slot in range(count):
                    base = slot * spec.FF_D_N
                    routed += block[base:base + spec.HIDDEN_SIZE]
            return routed, np.zeros(spec.HIDDEN_SIZE, np.float32)

        if experts is None or len(experts) != spec.N_EXPERTS_PER_TOK:
            raise ValueError(f"expected {spec.N_EXPERTS_PER_TOK} routed experts, got {experts}")
        if expert_weights is None or len(expert_weights) != spec.N_EXPERTS_PER_TOK:
            raise ValueError(
                f"expected {spec.N_EXPERTS_PER_TOK} expert weights, got {expert_weights}")
        expert_weights = np.asarray(expert_weights, np.float32)
        shared = (spec.ROUTED_ENTRIES, spec.ROUTED_ENTRIES + 1)
        chain = []
        if self.grouped:
            for chunk in range(2):
                group = experts[chunk * 3:chunk * 3 + 3]
                chain.append((self.handles[("A", spec.FF_N, 3)],
                              [self.bgu3[chunk], self.bx] + [layer_weights["gu"][e] for e in group]))
                chain.append((self.handles[("D", spec.FF_D_N, 3)],
                              [self.bd3[chunk], self.bgu3[chunk]] + [layer_weights["down"][e] for e in group]))
            chain.append((self.handles[("A", spec.FF_N, 2)],
                          [self.bgu2, self.bx] + [layer_weights["gu"][e] for e in shared]))
            chain.append((self.handles[("D", spec.FF_D_N, 2)],
                          [self.bd2, self.bgu2] + [layer_weights["down"][e] for e in shared]))
        else:
            for entry, expert in enumerate(experts):
                chain.append((self.handles[("A", spec.FF_N, 1)],
                              [self.bgu[entry], self.bx, layer_weights["gu"][expert]]))
                chain.append((self.handles[("D", spec.FF_D_N, 1)],
                              [self.bd[entry], self.bgu[entry], layer_weights["down"][expert]]))
            chain.append((self.handles[("A", spec.FF_N, 2)],
                          [self.bgu2, self.bx] + [layer_weights["gu"][e] for e in shared]))
            chain.append((self.handles[("D", spec.FF_D_N, 2)],
                          [self.bd2, self.bgu2] + [layer_weights["down"][e] for e in shared]))
        self._run(chain, "ffn")

        routed = np.zeros(spec.HIDDEN_SIZE, np.float32)
        for chunk in range(2):
            block = self.bd3[chunk].numpy().astype(np.float32)
            for slot in range(3):
                expert = chunk * 3 + slot
                routed += expert_weights[expert] * block[
                    slot * spec.FF_D_N:slot * spec.FF_D_N + spec.HIDDEN_SIZE]
        both = self.bd2.numpy().astype(np.float32)
        shared_out = (both[:spec.HIDDEN_SIZE]
                      + both[spec.FF_D_N:spec.FF_D_N + spec.HIDDEN_SIZE])
        return routed, shared_out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m svg_npu.gemv",
                                     description=__doc__.splitlines()[0])
    parser.add_argument("--cache-dir", type=Path, default=spec.DEFAULT_CACHE_DIR,
                        help="build root (default: %(default)s)")
    args = parser.parse_args(argv)
    cache_dir = Path(args.cache_dir).expanduser().resolve()
    try:
        build(cache_dir)
    except (BuildError, PackError) as error:
        print(f"build failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
