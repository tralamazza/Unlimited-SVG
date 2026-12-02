# SPDX-License-Identifier: Apache-2.0
"""The CPU oracle: the pinned checkpoint, its 2048 x 2048 global image prefix,
and the decoder prefill that produces the NPU path's reference state.

Nothing here falls back to a different model or a different image size. The
only deviation from the published ``model.infer`` is what a CPU-only run
requires: the global SAM attention's relative-position bias is summed per
128-query-row slice instead of materialized whole (the whole one is
``[1, 12, 16384, 16384]``), the base ``DeepseekV2Model`` forward is called
directly so the multimodal subclass's ``.cuda()`` scatter never runs, and the
image prefix is built explicitly instead of through ``.generate``.
"""

import json
import sys
from pathlib import Path

import torch
from PIL import Image, ImageOps
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoModel, AutoTokenizer

from .decode import borrow_threads
from .spec import (
    ALLOW_PATTERNS, BOS_TOKEN_ID, DENSE_INTERMEDIATE, GRID, HIDDEN_SIZE,
    IMAGE_ROWS, IMAGE_SIZE, IMAGE_TOKEN_ID, MAX_POSITIONS, MOE_INTERMEDIATE,
    MODEL_NAME, N_EXPERTS_PER_TOK, N_ROUTED_EXPERTS, NUM_HEADS, NUM_LAYERS,
    PAD_COLOR, PROMPT, REVISION, RMS_NORM_EPS, ROPE_THETA, VOCAB_SIZE,
)

def download(cache_dir: Path) -> Path:
    """The pinned snapshot; a download failure propagates rather than falling back."""
    return Path(snapshot_download(
        MODEL_NAME, revision=REVISION, cache_dir=str(cache_dir / "hf"),
        allow_patterns=list(ALLOW_PATTERNS),
    ))


def load_model(cache_dir: Path):
    """Load the pinned checkpoint on the CPU in BF16, matching ``infer_hf.py``.

    Returns ``(model, tokenizer)``. Raises on a revision that is not this
    architecture or a shard that is missing tensors.
    """
    model_path = download(cache_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    options = {"low_cpu_mem_usage": True}
    weights = list(Path(model_path).glob("model*.safetensors"))
    if len(weights) == 1:
        with safe_open(weights[0], framework="pt", device="cpu") as shard:
            metadata = shard.metadata()
        if metadata is None:
            options = {"low_cpu_mem_usage": False, "state_dict": load_file(weights[0])}

    model = AutoModel.from_pretrained(
        model_path, trust_remote_code=True, use_safetensors=True,
        torch_dtype=torch.bfloat16, attn_implementation="eager", **options,
    ).eval()
    _validate(model, Path(model_path))
    from . import vision_attention
    install_global_attention(model, kernel=vision_attention.load(cache_dir),
                            window_kernel=vision_attention.load_window(cache_dir))
    return model, tokenizer


def _validate(model, model_path: Path) -> None:
    """Reject a checkpoint that is not the pinned decoder or is missing tensors."""
    expected = "UnlimitedSVGForCausalLM"
    if type(model).__name__ != expected:
        raise RuntimeError(f"expected {expected}, loaded {type(model).__name__}")
    config = model.config
    checks = {
        "hidden_size": HIDDEN_SIZE, "num_hidden_layers": NUM_LAYERS,
        "vocab_size": VOCAB_SIZE, "num_attention_heads": NUM_HEADS,
        "n_routed_experts": N_ROUTED_EXPERTS, "num_experts_per_tok": N_EXPERTS_PER_TOK,
        "moe_intermediate_size": MOE_INTERMEDIATE, "intermediate_size": DENSE_INTERMEDIATE,
        "first_k_dense_replace": 1, "n_shared_experts": 2,
        "max_position_embeddings": MAX_POSITIONS, "rms_norm_eps": RMS_NORM_EPS,
        "rope_theta": ROPE_THETA, "use_mla": False, "norm_topk_prob": False,
        "routed_scaling_factor": 1.0, "scoring_func": "softmax", "topk_method": "greedy",
    }
    for name, want in checks.items():
        got = getattr(config, name, None)
        if got != want:
            raise RuntimeError(f"checkpoint {name} is {got!r}, this path needs {want!r}")

    index = next(model_path.glob("model.safetensors.index.json"), None)
    if index is None:
        raise RuntimeError(f"no model.safetensors.index.json under {model_path}")
    present = set(model.state_dict())
    named = set(json.loads(index.read_text())["weight_map"])
    missing = named - present
    if missing:
        raise RuntimeError(f"checkpoint tensors missing from the model: {sorted(missing)[:8]}")


def install_global_attention(model, chunk: int = 128, kernel=None,
                            window_kernel=None) -> int:
    """Bind the sliced global-attention forward to the SAM global blocks.

    Returns the number of patched blocks. The pinned ``Attention.forward``
    sums a separable ``(q_h, k_h, 1) + (q_w, 1, k_w)`` bias before one fused
    SDPA; at 2048 that bias is ``[1, 12, 16384, 16384]``, so the same sum is
    taken per ``chunk`` query rows against all K/V rows and reassembled in
    order. With ``window_kernel`` the eight windowed blocks are patched too,
    which drops their materialized ``[100, 12, 196, 196]`` bias. Everything
    else is the upstream code path.
    """
    module = sys.modules[type(model.model.sam_model).__module__]
    add_decomposed_rel_pos = module.add_decomposed_rel_pos
    patched = windowed = 0
    for block in model.model.sam_model.blocks:
        if not block.attn.use_rel_pos:
            continue
        if block.window_size == 0:
            block.attn.forward = _make_forward(
                block.attn, torch, add_decomposed_rel_pos, chunk, kernel)
            patched += 1
        elif window_kernel is not None:
            block.attn.forward = _make_window_forward(
                block.attn, torch, add_decomposed_rel_pos, window_kernel)
            windowed += 1
    if patched != 4:
        raise RuntimeError(f"patched {patched} global SAM attention blocks, expected 4")
    return patched


def _make_forward(attn, torch, add_decomposed_rel_pos, chunk, kernel=None):
    def forward(x):
        B, H, W, _ = x.shape
        qkv = attn.qkv(x).reshape(B, H * W, 3, attn.num_heads, -1).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.reshape(3, B * attn.num_heads, H * W, -1).unbind(0)
        rel_h, rel_w = add_decomposed_rel_pos(
            q, attn.rel_pos_h, attn.rel_pos_w, (H, W), (H, W))
        q = q.view(B, attn.num_heads, H * W, -1)
        k = k.view(B, attn.num_heads, H * W, -1)
        v = v.view(B, attn.num_heads, H * W, -1)
        rel_h = rel_h.view(B, attn.num_heads, rel_h.size(1), rel_h.size(2), rel_h.size(3))
        rel_w = rel_w.view(B, attn.num_heads, rel_w.size(1), rel_w.size(2), rel_w.size(3))
        if kernel is not None and B == 1 and H * W == 128 * 128:
            # The fused kernel owns the whole 16384-query sweep: it rebuilds
            # the separable bias in registers instead of a mask per chunk.
            y = kernel(q, k, v, rel_h, rel_w).view(B, attn.num_heads, H, W, -1)
            return attn.proj(y.permute(0, 2, 3, 1, 4).reshape(B, H, W, -1))
        width = rel_h.size(3) * rel_w.size(4)
        out = []
        for start in range(0, H * W, chunk):
            stop = min(start + chunk, H * W)
            bias = (rel_h[:, :, start:stop] + rel_w[:, :, start:stop]).view(
                B, attn.num_heads, stop - start, width)
            out.append(torch.nn.functional.scaled_dot_product_attention(
                q[:, :, start:stop], k, v, attn_mask=bias))
        y = torch.cat(out, dim=2).view(B, attn.num_heads, H, W, -1)
        return attn.proj(y.permute(0, 2, 3, 1, 4).reshape(B, H, W, -1))
    return forward


def _make_window_forward(attn, torch, add_decomposed_rel_pos, kernel):
    def forward(x):
        B, H, W, _ = x.shape
        qkv = attn.qkv(x).reshape(B, H * W, 3, attn.num_heads, -1).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.reshape(3, B * attn.num_heads, H * W, -1).unbind(0)
        rel_h, rel_w = add_decomposed_rel_pos(
            q, attn.rel_pos_h, attn.rel_pos_w, (H, W), (H, W))
        q = q.view(B, attn.num_heads, H * W, -1)
        k = k.view(B, attn.num_heads, H * W, -1)
        v = v.view(B, attn.num_heads, H * W, -1)
        rel_h = rel_h.view(B, attn.num_heads, rel_h.size(1), rel_h.size(2), rel_h.size(3))
        rel_w = rel_w.view(B, attn.num_heads, rel_w.size(1), rel_w.size(2), rel_w.size(3))
        # The kernel owns the window sweep: no [windows, heads, 196, 196] mask.
        return attn.proj(kernel(q, k, v, rel_h, rel_w))
    return forward


def prepare_image(image_path: Path) -> Image.Image:
    """EXIF transpose, white alpha composite, bicubic pad to 2048 gray."""
    with Image.open(image_path) as image:
        return ImageOps.pad(
            flatten_alpha(ImageOps.exif_transpose(image)), (IMAGE_SIZE, IMAGE_SIZE),
            method=Image.Resampling.BICUBIC, color=PAD_COLOR,
        )


def normalize_grayscale_depth(image):
    """Scale unsigned 16-bit grayscale to 8 bits before any RGB conversion.

    ``convert("RGB")`` clips 16-bit samples at 255 instead of scaling them, so
    a scan that uses the low half of the range comes out white. The PNG
    transparency key is applied at the original sample depth. Ported from
    upstream PR #9 (``image_input.py``).
    """
    if image.mode not in ("I;16", "I;16L", "I;16B", "I;16N"):
        return image
    key = image.info.get("transparency")
    levels = [(value + 128) // 257 for value in range(65536)]
    if isinstance(key, int):
        levels[key] = 255
    return image.convert("I").point(levels, mode="L")


def flatten_alpha(image):
    """Composite transparent pixels onto white so they do not turn black."""
    image = normalize_grayscale_depth(image)
    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    white = Image.new("RGB", rgba.size, (255, 255, 255))
    white.paste(rgba, mask=rgba.getchannel("A"))
    return white


#: Intra-op threads the vision stage wants. Its global SAM attention splits
#: into 12 head tasks, so 8 threads run two waves and 16 run one: 10.60 s ->
#: 6.39 s for the whole 2048x2048 prefix, with 32 threads adding nothing.
VISION_THREADS = 16


def image_embeddings(model, image: Image.Image) -> torch.Tensor:
    """The 1057 image rows the pinned model would scatter into the prefix."""
    module = sys.modules[type(model).__module__]
    transform = module.BasicImageTransform(mean=(0.5,) * 3, std=(0.5,) * 3, normalize=True)
    pixel = transform(image).to(torch.bfloat16).unsqueeze(0)
    with borrow_threads(VISION_THREADS):
        sam = model.model.sam_model(pixel)                    # (1, 1024, 32, 32)
        clip = model.model.vision_model(pixel, sam)            # (1, 1025, 1024)
        features = torch.cat((clip[:, 1:], sam.flatten(2).permute(0, 2, 1)), dim=-1)
        features = model.model.projector(features)             # (1, 1024, 1280)
    grid = features.view(GRID, GRID, -1)
    newline = model.model.image_newline[None, None, :].expand(GRID, 1, grid.shape[-1])
    rows = torch.cat([grid, newline], dim=1).reshape(-1, grid.shape[-1])
    return torch.cat([rows, model.model.view_seperator[None, :]], dim=0)


def prefix_token_ids(tokenizer) -> list:
    """``[BOS, 1057 image placeholders, encode(" SVG:")]``: the prefix the model saw."""
    return ([BOS_TOKEN_ID] + [IMAGE_TOKEN_ID] * IMAGE_ROWS
            + tokenizer.encode(PROMPT, add_special_tokens=False))


def prefix_from_image(model, tokenizer, image: Image.Image) -> torch.Tensor:
    """``[BOS, 1057 image rows, encode(" SVG:")]`` for a prepared image."""
    with torch.inference_mode():
        rows = image_embeddings(model, image)
        embeds = model.get_input_embeddings()(torch.tensor([prefix_token_ids(tokenizer)]))
        embeds[0, 1:1 + IMAGE_ROWS] = rows.to(embeds.dtype)
        return embeds


def image_prefix(model, tokenizer, image_path: Path) -> torch.Tensor:
    """``[BOS, 1057 image rows, encode(" SVG:")]`` as ``[1, L, 1280]`` BF16."""
    return prefix_from_image(model, tokenizer, prepare_image(image_path))


def prefill(model, prefix: torch.Tensor):
    """Run the base decoder over ``prefix``.

    Returns ``(last_hidden_state[:, -1:, :], past_key_values)`` where the cache
    is the 12 legacy ``(K, V)`` pairs holding already-RoPE'd BF16 keys.
    """
    decoder = sys.modules[type(model.model).__module__].DeepseekV2Model
    with torch.inference_mode():
        out = decoder.forward(
            model.model, inputs_embeds=prefix, use_cache=True, return_dict=True)
    return out.last_hidden_state[:, -1:, :], out.past_key_values
