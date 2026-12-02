# SPDX-License-Identifier: Apache-2.0
"""Checkpoint geometry, the packed-artifact contract, and the CLI's limits.

Torch-free on purpose: the packer reads this, and the packer must not import a
model. Every number here is derived from the pinned config; ``_validate`` in
``model.py`` rejects a checkpoint that disagrees with it.
"""

import json
from pathlib import Path

from . import layout

MODEL_NAME = "baidu/Unlimited-SVG"
REVISION = "b639846504cd82058351bd2db65da17c4a848b6c"

# Image prefix
IMAGE_SIZE = 2048
#: The projector's global grid: SAM patches at stride 16, then the neck's two
#: 2x downsamples, so 2048 -> 32x32 features. 32 rows of 33 (a newline each)
#: plus one view separator is the 1057 rows the prefix carries.
GRID = 32
IMAGE_ROWS = GRID * (GRID + 1) + 1
IMAGE_TOKEN_ID = 128815
BOS_TOKEN_ID = 0
EOS_TOKEN_ID = 1
PROMPT = " SVG:"
PAD_COLOR = (127, 127, 127)

# Decoder
HIDDEN_SIZE = 1280
NUM_LAYERS = 12
NUM_HEADS = 10
HEAD_DIM = 128
VOCAB_SIZE = 129280
N_ROUTED_EXPERTS = 64
N_EXPERTS_PER_TOK = 6
MOE_INTERMEDIATE = 896
DENSE_INTERMEDIATE = 6848
MAX_POSITIONS = 32768
RMS_NORM_EPS = 1e-6
ROPE_THETA = 10000.0

# Packed geometry: stage A carries K=1280, stage D K=1024 (the FFN chunk).
A_DIM, D_DIM = HIDDEN_SIZE, 1024
QKV_N = 4096          # 3 x 1280 live
O_N = 1536            # 1280 live
FF_N = 2048           # [gate 1024 | up 1024], independently padded
FF_D_N = 1536         # 1280 live
HEAD_TILES, HEAD_N = 32, 4096   # 32 x 4096 = 131072 >= 129280
DENSE_CHUNKS = 7
ROUTED_ENTRIES = N_ROUTED_EXPERTS
SHARED_ENTRIES = 2
SPARSE_ENTRIES = ROUTED_ENTRIES + SHARED_ENTRIES

MAX_NEW_TOKENS = 30000
DEFAULT_CACHE_DIR = Path("~/.cache/unlimited-svg")

PACK_FORMAT = "unlimited-svg-q4nx"
PACK_VERSION = 1
PACK_DIRNAME = f"q4nx-v{PACK_VERSION}"
BUILD_DIRNAME = f"aie2p-q4nx-v{PACK_VERSION}"
MANIFEST = "manifest.json"

#: Files the model actually needs: the index and shards, the tokenizer and
#: configs, and the Python sources trust_remote_code imports. No media assets.
ALLOW_PATTERNS = (
    "config.json",
    "configuration.json",
    "processor_config.json",
    "configuration_deepseek_v2.py",
    "conversation.py",
    "deepencoder.py",
    "modeling_deepseekv2.py",
    "modeling_unlimitedsvg.py",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "model.safetensors.index.json",
    "model*.safetensors",
)


class PackError(RuntimeError):
    """The packed artifacts are absent, incomplete, or not this geometry."""


def layer_entries(layer: int) -> int:
    """FFN entries a layer packs: dense chunks for layer 0, experts + shared."""
    return DENSE_CHUNKS if layer == 0 else SPARSE_ENTRIES


def layer_is_dense(layer: int) -> bool:
    return layer == 0


def gu_bytes() -> int:
    return layout.packed_bytes(FF_N * A_DIM)


def down_bytes() -> int:
    return layout.packed_bytes(FF_D_N * D_DIM)


def a_bytes(n_out: int) -> int:
    return layout.packed_bytes(n_out * A_DIM)


def shard_manifest() -> dict:
    """``{filename: {tensor: byte_length}}`` for the whole pack."""
    shards = {}
    for layer in range(NUM_LAYERS):
        tensors = {"qkv": a_bytes(QKV_N), "o": a_bytes(O_N)}
        for entry in range(layer_entries(layer)):
            tensors[f"ff.{entry}.gu"] = gu_bytes()
            tensors[f"ff.{entry}.down"] = down_bytes()
        shards[f"layer_{layer:02d}.safetensors"] = tensors
    shards["head.safetensors"] = {f"lm.{t}": a_bytes(HEAD_N) for t in range(HEAD_TILES)}
    return shards


def manifest_document() -> dict:
    return {
        "format": PACK_FORMAT,
        "version": PACK_VERSION,
        "revision": REVISION,
        "layout": {"cols": layout.COLS, "rows": layout.ROWS, "m_tile": layout.M_TILE,
                   "k_tile": layout.K_TILE, "group": layout.GROUP},
        "shards": shard_manifest(),
    }


def pack_dir(cache_dir: Path) -> Path:
    return Path(cache_dir) / PACK_DIRNAME / REVISION


def build_dir(cache_dir: Path) -> Path:
    return Path(cache_dir) / BUILD_DIRNAME


def require_pack(cache_dir: Path) -> Path:
    """The pack directory, after proving it is this geometry and complete."""
    directory = pack_dir(cache_dir)
    path = directory / MANIFEST
    if not path.is_file():
        raise PackError(
            f"no packed weights at {directory}; run "
            f"`python -m svg_npu.pack --cache-dir {Path(cache_dir)}`")
    try:
        got = json.loads(path.read_text())
    except (OSError, ValueError) as error:
        raise PackError(f"unreadable manifest {path}: {error}") from error
    want = manifest_document()
    for key in ("format", "version", "revision", "layout", "shards"):
        if got.get(key) != want[key]:
            raise PackError(
                f"{path} has {key}={got.get(key)!r}, this build needs {want[key]!r}; "
                f"rebuild in an empty cache")
    for filename, tensors in want["shards"].items():
        shard = directory / filename
        if not shard.is_file():
            raise PackError(f"missing shard {shard}; rebuild in an empty cache")
        size = shard.stat().st_size
        needed = 8 + sum(tensors.values())
        if size < needed:
            raise PackError(
                f"shard {shard} is {size} bytes, needs at least {needed}; "
                f"rebuild in an empty cache")
    return directory
