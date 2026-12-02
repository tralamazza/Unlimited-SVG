# Ported from upstream PR #5 (support Apple Silicon MPS and CPU in infer_hf.py).
# The CUDA path is unchanged: device.type == "cuda" still runs model.infer().
import math
import os
import re
import sys
import types
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

# Must be set before importing torch so bicubic F.interpolate on MPS falls back cleanly.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch
from PIL import Image, ImageOps
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import load_file
from torchvision import transforms
from transformers import AutoModel, AutoTokenizer

model_name = "baidu/Unlimited-SVG"
_EOS_MARKER = "<｜end▁of▁sentence｜>"
_IMAGE_TOKEN_ID = 128815
_BOS_ID = 0


def flatten_alpha(image):
    """Composite transparent pixels onto white so they do not turn black."""
    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    white = Image.new("RGB", rgba.size, (255, 255, 255))
    white.paste(rgba, mask=rgba.getchannel("A"))
    return white


def select_device():
    """Select CUDA, Apple Silicon MPS, or CPU with a matching default dtype."""
    if torch.cuda.is_available():
        return torch.device("cuda"), torch.bfloat16
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps"), torch.bfloat16
    return torch.device("cpu"), torch.float32


def resolve_device():
    """``select_device()``, unless ``SVG_DEVICE`` forces cuda, mps or cpu.

    Without it a Mac always takes MPS and the CPU path is unreachable.
    """
    forced = os.environ.get("SVG_DEVICE", "").strip().lower()
    if not forced:
        return select_device()
    if forced not in ("cuda", "mps", "cpu"):
        raise RuntimeError(f"SVG_DEVICE={forced!r} is not cuda, mps or cpu")
    mps = getattr(torch.backends, "mps", None)
    available = {
        "cuda": torch.cuda.is_available(),
        "mps": bool(mps is not None and mps.is_available()),
        "cpu": True,
    }[forced]
    if not available:
        raise RuntimeError(f"SVG_DEVICE={forced}, but {forced} is not available")
    return torch.device(forced), (torch.float32 if forced == "cpu" else torch.bfloat16)


def patch_sam_global_attention(sam_model, chunk_size=512, add_decomposed_rel_pos=None):
    """Replace global SAM Attention.forward with exact query-chunked SDPA.

    At 2048x2048 (128x128 = 16,384 tokens), materializing the full relative-position
    bias tensor (1, 12, 16384, 16384) allocates ~6.44 GB in BF16 (~12.88 GB in FP32),
    causing severe memory pressure or hangs on Apple Silicon MPS and CPU. Chunking
    along the query dimension is mathematically identical at ~32x lower peak memory.
    """
    if sam_model is None or not hasattr(sam_model, "blocks"):
        return 0

    if add_decomposed_rel_pos is None:
        deepencoder_mod = sys.modules.get(sam_model.__class__.__module__)
        add_decomposed_rel_pos = getattr(
            deepencoder_mod, "add_decomposed_rel_pos", None
        )
    if add_decomposed_rel_pos is None:
        return 0

    def _chunked_forward(self, x):
        b_size, h_dim, w_dim, _ = x.shape
        n_tokens = h_dim * w_dim
        qkv = (
            self.qkv(x)
            .reshape(b_size, n_tokens, 3, self.num_heads, -1)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv.reshape(3, b_size * self.num_heads, n_tokens, -1).unbind(0)

        rel_h = rel_w = None
        if self.use_rel_pos:
            rel_h, rel_w = add_decomposed_rel_pos(
                q, self.rel_pos_h, self.rel_pos_w, (h_dim, w_dim), (h_dim, w_dim)
            )

        q = q.view(b_size, self.num_heads, n_tokens, -1)
        k = k.view(b_size, self.num_heads, n_tokens, -1)
        v = v.view(b_size, self.num_heads, n_tokens, -1)

        if self.use_rel_pos:
            rel_h = rel_h.view(b_size, self.num_heads, n_tokens, h_dim, 1)
            rel_w = rel_w.view(b_size, self.num_heads, n_tokens, 1, w_dim)
            if n_tokens > chunk_size * 2:
                chunks = []
                for start in range(0, n_tokens, chunk_size):
                    end = min(start + chunk_size, n_tokens)
                    bias = (
                        rel_h[:, :, start:end] + rel_w[:, :, start:end]
                    ).reshape(b_size, self.num_heads, end - start, n_tokens)
                    chunks.append(
                        torch.nn.functional.scaled_dot_product_attention(
                            q[:, :, start:end], k, v, attn_mask=bias
                        )
                    )
                out = torch.cat(chunks, dim=2)
            else:
                bias = (rel_h + rel_w).reshape(
                    b_size, self.num_heads, n_tokens, n_tokens
                )
                out = torch.nn.functional.scaled_dot_product_attention(
                    q, k, v, attn_mask=bias
                )
        else:
            out = torch.nn.functional.scaled_dot_product_attention(q, k, v)

        out = (
            out.view(b_size, self.num_heads, h_dim, w_dim, -1)
            .permute(0, 2, 3, 1, 4)
            .reshape(b_size, h_dim, w_dim, -1)
        )
        return self.proj(out)

    patched = 0
    for block in sam_model.blocks:
        if getattr(block, "window_size", 0) == 0 and hasattr(block, "attn"):
            block.attn.forward = types.MethodType(_chunked_forward, block.attn)
            patched += 1
    return patched


def _encode_vision_view(sam_model, vision_model, projector, image_tensor):
    """Run SAM + CLIP vision encoders and projector for one image or patch batch."""
    feat_sam = sam_model(image_tensor)
    feat_vit = vision_model(image_tensor, feat_sam)
    combined = torch.cat(
        (feat_vit[:, 1:], feat_sam.flatten(2).permute(0, 2, 1)), dim=-1
    )
    return projector(combined)


def patch_model_for_non_cuda(model):
    """Patch remote-code forward and SAM global attention for MPS / CPU execution.

    Fixes two upstream issues in modeling_unlimitedsvg.py / deepencoder.py:
    1. UnlimitedSVGModel.forward hardcodes `.cuda()` and `masked_scatter_` with a
       broadcast mask, which fails on non-CUDA devices and silently corrupts vision
       embeddings on PyTorch 2.6 MPS. Direct boolean row assignment is native and
       exact across CUDA, MPS, and CPU.
    2. Global SAM attention materializes a dense (1, 12, 16384, 16384) bias tensor
       at 2048x2048; query-chunked SDPA produces exact outputs with ~32x less memory.
    """
    inner = model.model
    inner_cls = type(inner)

    def _device_aware_forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        use_cache=None,
        output_attentions=None,
        output_hidden_states=None,
        images=None,
        images_seq_mask=None,
        images_spatial_crop=None,
        return_dict=None,
    ):
        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)

        sam_model = getattr(self, "sam_model", None)
        vision_model = getattr(self, "vision_model", None)

        if (
            sam_model is not None
            and images is not None
            and (input_ids is None or input_ids.shape[1] != 1 or self.training)
            and torch.sum(images[0][1]).item() != 0
        ):
            target_device = inputs_embeds.device
            target_dtype = inputs_embeds.dtype
            for idx, (image, crop_shape) in enumerate(
                zip(images, images_spatial_crop)
            ):
                patches, image_ori = image[0], image[1]
                with torch.no_grad():
                    global_features = _encode_vision_view(
                        sam_model, vision_model, self.projector, image_ori
                    )
                    _, hw, n_dim = global_features.shape
                    h_dim = w_dim = int(hw ** 0.5)
                    global_features = global_features.view(h_dim, w_dim, n_dim)
                    global_features = torch.cat(
                        [
                            global_features,
                            self.image_newline[None, None, :].expand(
                                h_dim, 1, n_dim
                            ),
                        ],
                        dim=1,
                    ).view(-1, n_dim)

                    if torch.sum(patches).item() != 0:
                        local_features = _encode_vision_view(
                            sam_model, vision_model, self.projector, patches
                        )
                        _, hw2, n_dim2 = local_features.shape
                        h2 = w2 = int(hw2 ** 0.5)
                        w_crop, h_crop = int(crop_shape[0]), int(crop_shape[1])
                        local_features = (
                            local_features.view(h_crop, w_crop, h2, w2, n_dim2)
                            .permute(0, 2, 1, 3, 4)
                            .reshape(h_crop * h2, w_crop * w2, n_dim2)
                        )
                        local_features = torch.cat(
                            [
                                local_features,
                                self.image_newline[None, None, :].expand(
                                    h_crop * h2, 1, n_dim2
                                ),
                            ],
                            dim=1,
                        ).view(-1, n_dim2)
                        vision_tokens = torch.cat(
                            [
                                local_features,
                                global_features,
                                self.view_seperator[None, :],
                            ],
                            dim=0,
                        )
                    else:
                        vision_tokens = torch.cat(
                            [global_features, self.view_seperator[None, :]],
                            dim=0,
                        )

                mask = images_seq_mask[idx].to(
                    device=target_device, dtype=torch.bool
                )
                inputs_embeds[idx, mask] = vision_tokens.to(
                    device=target_device, dtype=target_dtype
                )

        return super(inner_cls, self).forward(
            input_ids=None,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            position_ids=position_ids,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

    inner.forward = types.MethodType(_device_aware_forward, inner)
    patch_sam_global_attention(getattr(inner, "sam_model", None))


def infer_non_cuda(
    model,
    tokenizer,
    prepared_image,
    device,
    dtype,
    prompt="<image> SVG:",
    canvas_size=2048,
):
    """Run global 2048x2048 SVG generation on Apple Silicon MPS or CPU.

    Avoids both hardcoded `.cuda()` in modeling_unlimitedsvg.py's `infer()` and
    `torch.autocast("mps", dtype=torch.bfloat16)`, which on PyTorch 2.6 MPS
    downcasts explicit float32 MoEGate routing linear ops and corrupts decoding.
    """
    image_tensor = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
        ]
    )(prepared_image).to(dtype=dtype)

    prefix, suffix = prompt.split("<image>")
    prefix_tokens = tokenizer.encode(prefix, add_special_tokens=False)
    suffix_tokens = tokenizer.encode(suffix, add_special_tokens=False)

    num_queries = math.ceil((canvas_size // 16) / 4)
    image_tokens = (
        [_IMAGE_TOKEN_ID] * num_queries + [_IMAGE_TOKEN_ID]
    ) * num_queries + [_IMAGE_TOKEN_ID]

    tokenized_str = [_BOS_ID, *prefix_tokens, *image_tokens, *suffix_tokens]
    images_seq_mask = (
        [False]
        + [False] * len(prefix_tokens)
        + [True] * len(image_tokens)
        + [False] * len(suffix_tokens)
    )

    input_ids = torch.tensor([tokenized_str], dtype=torch.long, device=device)
    seq_mask = torch.tensor([images_seq_mask], dtype=torch.bool, device=device)
    images_ori = image_tensor.unsqueeze(0).to(device=device, dtype=dtype)
    images_crop = torch.zeros(
        (1, 3, canvas_size, canvas_size), dtype=dtype, device=device
    )
    images_spatial_crop = torch.tensor([[1, 1]], dtype=torch.long)

    pad_token_id = (
        tokenizer.pad_token_id
        if getattr(tokenizer, "pad_token_id", None) is not None
        else tokenizer.eos_token_id
    )
    output_ids = model.generate(
        input_ids,
        attention_mask=torch.ones_like(input_ids),
        pad_token_id=pad_token_id,
        images=[(images_crop, images_ori)],
        images_seq_mask=seq_mask,
        images_spatial_crop=images_spatial_crop,
        eos_token_id=tokenizer.eos_token_id,
        use_cache=True,
    )
    outputs = tokenizer.decode(
        output_ids[0, input_ids.shape[1]:], skip_special_tokens=False
    )
    if outputs.endswith(_EOS_MARKER):
        outputs = outputs[: -len(_EOS_MARKER)]
    return outputs.strip()


def run_inference(image_path, model_path=None):
    """Run Transformers inference on CUDA, Apple Silicon MPS, or CPU."""
    if model_path is None:
        model_path = snapshot_download(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    options = {"low_cpu_mem_usage": True}
    weights = list(Path(model_path).glob("model*.safetensors"))
    if len(weights) == 1:
        with safe_open(weights[0], framework="pt", device="cpu") as shard:
            metadata = shard.metadata()
        if metadata is None:
            options = {
                "low_cpu_mem_usage": False,
                "state_dict": load_file(weights[0]),
            }

    device, dtype = resolve_device()
    model = AutoModel.from_pretrained(
        model_path,
        trust_remote_code=True,
        use_safetensors=True,
        torch_dtype=dtype,
        attn_implementation="eager",
        **options,
    ).eval().to(device=device, dtype=dtype)

    if device.type != "cuda":
        patch_model_for_non_cuda(model)

    original_generate = model.generate

    def generate(*args, **kwargs):
        kwargs.pop("temperature", None)
        kwargs.update(
            max_new_tokens=30000,
            no_repeat_ngram_size=0,
            do_sample=False,
            repetition_penalty=1,
        )
        return original_generate(*args, **kwargs)

    model.generate = generate
    with TemporaryDirectory() as directory:
        prepared_path = Path(directory) / "input.png"
        with Image.open(image_path) as image:
            prepared_image = ImageOps.pad(
                flatten_alpha(ImageOps.exif_transpose(image)),
                (2048, 2048),
                method=Image.Resampling.BICUBIC,
                color=(127, 127, 127),
            )
            prepared_image.save(prepared_path)
        with torch.inference_mode():
            if device.type == "cuda":
                raw = model.infer(
                    tokenizer,
                    prompt="<image> SVG:",
                    image_file=str(prepared_path),
                    output_path=directory,
                    base_size=2048,
                    image_size=2048,
                    crop_mode=False,
                    eval_mode=True,
                )
            else:
                raw = infer_non_cuda(
                    model, tokenizer, prepared_image, device, dtype
                )

    Path("output.txt").write_text(raw, encoding="utf-8")
    match = re.search(r"<svg\b.*?</svg>", raw, re.DOTALL)
    if match is None:
        raise RuntimeError("Incomplete SVG. See output.txt.")
    svg = match.group()
    ElementTree.fromstring(svg)
    Path("output.svg").write_text(svg, encoding="utf-8")


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if not args:
        raise SystemExit("Usage: python infer_hf.py /path/to/image.png")
    run_inference(args[0])


if __name__ == "__main__":
    main()
