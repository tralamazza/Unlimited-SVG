# SPDX-License-Identifier: Apache-2.0
"""Pack the pinned Unlimited-SVG checkpoint into the q4nx blobs the NPU stages read.

``python -m svg_npu.pack --cache-dir DIR``

Reads the safetensors shards directly (no model instantiation, no pickle), one
matrix at a time, and writes under ``DIR/q4nx-v1/<revision>/``. A pack is only
published by an atomic rename after every shard has been read back and its
tensor sizes checked against the derived geometry; an existing valid pack is
reused, and anything else fails closed with the rebuild instruction.
"""

import argparse
import json
import os
import shutil
import sys
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

from . import encoder, spec
from .spec import PackError


def _shard_names(model_path: Path):
    index = json.loads((model_path / "model.safetensors.index.json").read_text())
    return sorted(set(index["weight_map"].values()))


def _stage_a(mat: np.ndarray) -> np.ndarray:
    """A ``(FF_N or QKV_N or O_N, 1280)`` out-major matrix to its stage-A blob."""
    n_out = mat.shape[0]
    return encoder.encode_layout_fast(np.ascontiguousarray(mat.T, dtype=np.float32),
                                     spec.A_DIM, n_out)


def _stage_d(mat: np.ndarray) -> np.ndarray:
    """A ``(FF_D_N, 1024)`` out-major matrix to its stage-D blob."""
    return encoder.encode_layout_fast(np.ascontiguousarray(mat.T, dtype=np.float32),
                                     spec.D_DIM, spec.FF_D_N)


def _ffn_pair(gate: np.ndarray, up: np.ndarray, width: int) -> np.ndarray:
    """``[gate | up]`` as the stage-A input of the SwiGLU prologue."""
    mat = np.zeros((spec.FF_N, spec.A_DIM), np.float32)
    mat[:width, :] = gate
    mat[spec.D_DIM:spec.D_DIM + width, :] = up
    return mat


def _pack_layer(shards, layer: int) -> dict:
    prefix = f"model.layers.{layer}"
    out = {}
    mat = np.zeros((spec.QKV_N, spec.A_DIM), np.float32)
    for slot, name in enumerate(("q", "k", "v")):
        rows = shards.get_tensor(f"{prefix}.self_attn.{name}_proj.weight").float().numpy()
        mat[slot * spec.HIDDEN_SIZE:(slot + 1) * spec.HIDDEN_SIZE] = rows
    out["qkv"] = _stage_a(mat)
    del mat

    mat = np.zeros((spec.O_N, spec.A_DIM), np.float32)
    mat[:spec.HIDDEN_SIZE] = shards.get_tensor(
        f"{prefix}.self_attn.o_proj.weight").float().numpy()
    out["o"] = _stage_a(mat)
    del mat

    dense = spec.layer_is_dense(layer)
    if dense:
        gate_all = shards.get_tensor(f"{prefix}.mlp.gate_proj.weight").float().numpy()
        up_all = shards.get_tensor(f"{prefix}.mlp.up_proj.weight").float().numpy()
        down_all = shards.get_tensor(f"{prefix}.mlp.down_proj.weight").float().numpy()
        width = spec.D_DIM
        for entry in range(spec.DENSE_CHUNKS):
            start = entry * width
            stop = min(start + width, gate_all.shape[0])
            live = stop - start
            gu = _ffn_pair(gate_all[start:stop], up_all[start:stop], live)
            out[f"ff.{entry}.gu"] = _stage_a(gu)
            del gu
            down = np.zeros((spec.FF_D_N, spec.D_DIM), np.float32)
            down[:down_all.shape[0], :live] = down_all[:, start:stop]
            out[f"ff.{entry}.down"] = _stage_d(down)
            del down
    else:
        for entry in range(spec.ROUTED_ENTRIES):
            gu, down = _pack_expert(shards, f"{prefix}.mlp.experts.{entry}")
            out[f"ff.{entry}.gu"] = gu
            out[f"ff.{entry}.down"] = down
        shared_gate = shards.get_tensor(
            f"{prefix}.mlp.shared_experts.gate_proj.weight").float().numpy()
        shared_up = shards.get_tensor(
            f"{prefix}.mlp.shared_experts.up_proj.weight").float().numpy()
        shared_down = shards.get_tensor(
            f"{prefix}.mlp.shared_experts.down_proj.weight").float().numpy()
        for half in range(spec.SHARED_ENTRIES):
            start = half * spec.MOE_INTERMEDIATE
            stop = start + spec.MOE_INTERMEDIATE
            gu = _ffn_pair(shared_gate[start:stop], shared_up[start:stop], spec.MOE_INTERMEDIATE)
            out[f"ff.{spec.ROUTED_ENTRIES + half}.gu"] = _stage_a(gu)
            del gu
            down = np.zeros((spec.FF_D_N, spec.D_DIM), np.float32)
            down[:spec.HIDDEN_SIZE, :spec.MOE_INTERMEDIATE] = shared_down[:, start:stop]
            out[f"ff.{spec.ROUTED_ENTRIES + half}.down"] = _stage_d(down)
            del down
    return out


def _pack_expert(shards, prefix: str):
    gate = shards.get_tensor(f"{prefix}.gate_proj.weight").float().numpy()
    up = shards.get_tensor(f"{prefix}.up_proj.weight").float().numpy()
    down = shards.get_tensor(f"{prefix}.down_proj.weight").float().numpy()
    gu = _ffn_pair(gate, up, spec.MOE_INTERMEDIATE)
    packed_gu = _stage_a(gu)
    del gu
    padded = np.zeros((spec.FF_D_N, spec.D_DIM), np.float32)
    padded[:down.shape[0], :down.shape[1]] = down
    return packed_gu, _stage_d(padded)


def _pack_head(shards) -> dict:
    weight = shards.get_tensor("lm_head.weight").float().numpy()
    out = {}
    for tile in range(spec.HEAD_TILES):
        start = tile * spec.HEAD_N
        stop = min(start + spec.HEAD_N, weight.shape[0])
        mat = np.zeros((spec.HEAD_N, spec.A_DIM), np.float32)
        mat[:stop - start] = weight[start:stop]
        out[f"lm.{tile}"] = _stage_a(mat)
        del mat
    return out


class _Shards:
    """``get_tensor`` across every safetensors shard of the checkpoint."""

    def __init__(self, opened):
        self._opened = opened
        self._names = {}
        for number, shard in enumerate(opened):
            for name in shard.keys():
                self._names[name] = number

    def get_tensor(self, name: str):
        try:
            return self._opened[self._names[name]].get_tensor(name)
        except KeyError as error:
            raise PackError(f"checkpoint has no tensor {name}") from error


def _verify_shard(path: Path, expected: dict) -> None:
    with safe_open(str(path), framework="np") as shard:
        got = {name: list(shard.get_slice(name).get_shape()) for name in shard.keys()}
        for name, nbytes in expected.items():
            if name not in got:
                raise PackError(f"{path} is missing {name}")
            if shard.get_tensor(name).dtype != np.uint8:
                raise PackError(f"{path}:{name} is not U8")
            if int(np.prod(got[name])) != nbytes:
                raise PackError(
                    f"{path}:{name} holds {int(np.prod(got[name]))} bytes, "
                    f"geometry says {nbytes}")
        extra = set(got) - set(expected)
        if extra:
            raise PackError(f"{path} has unexpected tensors {sorted(extra)}")


def _verify(directory: Path) -> None:
    want = spec.manifest_document()
    if json.loads((directory / spec.MANIFEST).read_text()) != want:
        raise PackError(f"{directory / spec.MANIFEST} does not describe this geometry")
    for filename, tensors in want["shards"].items():
        _verify_shard(directory / filename, tensors)


def pack(cache_dir: Path, model_path: Path, log=print) -> Path:
    """Pack (or reuse) the q4nx weights. Returns the published directory."""
    target = spec.pack_dir(cache_dir)
    if target.is_dir():
        try:
            spec.require_pack(cache_dir)
        except PackError as error:
            raise PackError(f"{error}") from error
        log(f"reusing {target}")
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.parent / f".tmp-{spec.REVISION}-{os.getpid()}"
    shutil.rmtree(temporary, ignore_errors=True)
    temporary.mkdir()
    try:
        with ExitStack() as stack:
            shards = _Shards([
                stack.enter_context(safe_open(str(model_path / name), framework="pt", device="cpu"))
                for name in _shard_names(model_path)
            ])
            for layer in range(spec.NUM_LAYERS):
                log(f"layer {layer:02d}: packing {spec.layer_entries(layer)} FFN entries")
                save_file(_pack_layer(shards, layer), str(temporary / f"layer_{layer:02d}.safetensors"))
            log(f"head: packing {spec.HEAD_TILES} tiles")
            save_file(_pack_head(shards), str(temporary / "head.safetensors"))
        (temporary / spec.MANIFEST).write_text(json.dumps(spec.manifest_document(), indent=1))
        log("verifying")
        _verify(temporary)
        os.rename(temporary, target)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return target


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m svg_npu.pack", description=__doc__.splitlines()[0])
    parser.add_argument("--cache-dir", type=Path, default=spec.DEFAULT_CACHE_DIR,
                        help="pack root, also the model cache root (default: %(default)s)")
    args = parser.parse_args(argv)
    cache_dir = Path(args.cache_dir).expanduser().resolve()
    try:
        from .model import download
        model_path = download(cache_dir)
        pack(cache_dir, model_path)
    except PackError as error:
        print(f"pack failed: {error}", file=sys.stderr)
        return 1
    print(f"packed weights in {spec.pack_dir(cache_dir)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
