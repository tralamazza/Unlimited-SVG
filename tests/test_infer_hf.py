# Ported from upstream PR #5 (tests for the MPS/CPU infer_hf.py paths).
import os
import unittest
from types import SimpleNamespace
from unittest import mock

import torch
import torch.nn as nn
from PIL import Image

import infer_hf


def _fake_add_decomposed_rel_pos(q, rel_pos_h, rel_pos_w, q_size, k_size):
    """Minimal deterministic decomposed rel-pos helper matching deepencoder.py."""
    q_h, q_w = q_size
    k_h, k_w = k_size
    bh = q.shape[0]
    q_2d = q.reshape(bh, q_h, q_w, -1)
    rh = torch.einsum("bhwc,hkc->bhwk", q_2d, rel_pos_h[:q_h, :k_h, :])
    rw = torch.einsum("bhwc,wkc->bhwk", q_2d, rel_pos_w[:q_w, :k_w, :])
    return rh.reshape(bh, q_h * q_w, k_h, 1), rw.reshape(bh, q_h * q_w, 1, k_w)


class _DummySAMAttn(nn.Module):
    def __init__(self, dim=32, num_heads=4, grid=8):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.use_rel_pos = True
        self.rel_pos_h = nn.Parameter(torch.randn(grid, grid, head_dim) * 0.1)
        self.rel_pos_w = nn.Parameter(torch.randn(grid, grid, head_dim) * 0.1)

    def forward(self, x):
        b_size, h_dim, w_dim, _ = x.shape
        n_tokens = h_dim * w_dim
        qkv = (
            self.qkv(x)
            .reshape(b_size, n_tokens, 3, self.num_heads, -1)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv.reshape(3, b_size * self.num_heads, n_tokens, -1).unbind(0)
        rel_h, rel_w = _fake_add_decomposed_rel_pos(
            q, self.rel_pos_h, self.rel_pos_w, (h_dim, w_dim), (h_dim, w_dim)
        )
        q = q.view(b_size, self.num_heads, n_tokens, -1)
        k = k.view(b_size, self.num_heads, n_tokens, -1)
        v = v.view(b_size, self.num_heads, n_tokens, -1)
        rel_h = rel_h.view(b_size, self.num_heads, n_tokens, h_dim, 1)
        rel_w = rel_w.view(b_size, self.num_heads, n_tokens, 1, w_dim)
        bias = (rel_h + rel_w).reshape(b_size, self.num_heads, n_tokens, n_tokens)
        out = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask=bias
        )
        out = (
            out.view(b_size, self.num_heads, h_dim, w_dim, -1)
            .permute(0, 2, 3, 1, 4)
            .reshape(b_size, h_dim, w_dim, -1)
        )
        return self.proj(out)


class _BaseLM(nn.Module):
    def __init__(self, vocab_size=32, dim=8):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, dim)
        self.captured_embeds = None

    def get_input_embeddings(self):
        return self.embed

    def forward(self, input_ids=None, inputs_embeds=None, **kwargs):
        self.captured_embeds = inputs_embeds.clone()
        return inputs_embeds


class _DummyUnlimitedSVGModel(_BaseLM):
    def __init__(self, dim=8):
        super().__init__(dim=dim)
        self.image_newline = nn.Parameter(torch.full((dim,), 7.0))
        self.view_seperator = nn.Parameter(torch.full((dim,), 9.0))
        self.sam_model = lambda x: torch.ones((1, 4, 2, 2), device=x.device, dtype=x.dtype)
        self.vision_model = lambda x, s: torch.full(
            (1, 5, 4), 2.0, device=x.device, dtype=x.dtype
        )
        self.projector = lambda x: x

    def forward(self, *args, **kwargs):
        raise AssertionError("Unpatched CUDA-only forward should not be called")


class TestInferHFAppleCompatibility(unittest.TestCase):
    def test_mps_fallback_env_is_set_on_import(self):
        self.assertEqual(os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"), "1")

    def test_select_device_priority(self):
        with mock.patch.object(torch.cuda, "is_available", return_value=True):
            dev, dtype = infer_hf.select_device()
            self.assertEqual((dev.type, dtype), ("cuda", torch.bfloat16))

        fake_mps = SimpleNamespace(is_available=lambda: True)
        with (
            mock.patch.object(torch.cuda, "is_available", return_value=False),
            mock.patch.object(torch.backends, "mps", fake_mps),
        ):
            dev, dtype = infer_hf.select_device()
            self.assertEqual((dev.type, dtype), ("mps", torch.bfloat16))

        fake_no_mps = SimpleNamespace(is_available=lambda: False)
        with (
            mock.patch.object(torch.cuda, "is_available", return_value=False),
            mock.patch.object(torch.backends, "mps", fake_no_mps),
        ):
            dev, dtype = infer_hf.select_device()
            self.assertEqual((dev.type, dtype), ("cpu", torch.float32))

    def test_patch_sam_global_attention_matches_dense_attention(self):
        torch.manual_seed(0)
        global_blk = SimpleNamespace(window_size=0, attn=_DummySAMAttn(dim=32, num_heads=4, grid=8))
        window_blk = SimpleNamespace(window_size=4, attn=_DummySAMAttn(dim=32, num_heads=4, grid=8))
        sam = SimpleNamespace(blocks=[window_blk, global_blk])
        orig_window_forward = window_blk.attn.forward

        x = torch.randn(1, 8, 8, 32)
        with torch.no_grad():
            expected = global_blk.attn(x)

        patched = infer_hf.patch_sam_global_attention(
            sam, chunk_size=16, add_decomposed_rel_pos=_fake_add_decomposed_rel_pos
        )
        self.assertEqual(patched, 1)
        self.assertEqual(window_blk.attn.forward, orig_window_forward)

        with torch.no_grad():
            actual = global_blk.attn(x)
        self.assertTrue(torch.allclose(actual, expected, atol=1e-6, rtol=1e-6))

    def test_patch_model_for_non_cuda_scatters_vision_tokens_exactly(self):
        devices = [torch.device("cpu")]
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            devices.append(torch.device("mps"))

        for device in devices:
            dtype = torch.bfloat16 if device.type == "mps" else torch.float32
            wrapper = SimpleNamespace(model=_DummyUnlimitedSVGModel(dim=8).to(device=device, dtype=dtype))
            infer_hf.patch_model_for_non_cuda(wrapper)

            # 2x2 grid -> 2 rows * (2 + 1 newline) + 1 separator = 7 vision tokens.
            input_ids = torch.tensor([[1, 2, 2, 2, 2, 2, 2, 2, 3]], dtype=torch.long, device=device)
            seq_mask = torch.tensor(
                [[False, True, True, True, True, True, True, True, False]],
                dtype=torch.bool,
                device=device,
            )
            images_crop = torch.zeros((1, 3, 4, 4), device=device, dtype=dtype)
            images_ori = torch.ones((1, 3, 4, 4), device=device, dtype=dtype)
            spatial_crop = torch.tensor([[1, 1]], dtype=torch.long)

            with torch.inference_mode():
                out = wrapper.model(
                    input_ids=input_ids,
                    images=[(images_crop, images_ori)],
                    images_seq_mask=seq_mask,
                    images_spatial_crop=spatial_crop,
                )

            # Slots 1..7 hold the 7 vision tokens; newline is 7.0, separator is 9.0.
            self.assertEqual(out.device.type, device.type)
            self.assertTrue(torch.all(out[0, 3] == 7.0))
            self.assertTrue(torch.all(out[0, 6] == 7.0))
            self.assertTrue(torch.all(out[0, 7] == 9.0))
            # Feature tokens: 4 dims of 2.0 (ViT) + 4 dims of 1.0 (SAM).
            expected_feat = torch.tensor([2.0] * 4 + [1.0] * 4, device=device, dtype=dtype)
            self.assertTrue(torch.equal(out[0, 1], expected_feat))
            self.assertTrue(torch.equal(out[0, 5], expected_feat))

    def test_infer_non_cuda_token_layout_and_no_mps_autocast(self):
        captured = {}

        class _FakeTokenizer:
            pad_token_id = None
            eos_token_id = 99

            def encode(self, text, add_special_tokens=False):
                return [10 + i for i, _ in enumerate(text)]

            def decode(self, ids, skip_special_tokens=False):
                return "<svg></svg>" + infer_hf._EOS_MARKER

        class _FakeModel:
            def generate(self, input_ids, **kwargs):
                captured["input_ids"] = input_ids
                captured["kwargs"] = kwargs
                captured["mps_autocast"] = torch.is_autocast_enabled("mps")
                captured["cuda_autocast"] = torch.is_autocast_enabled("cuda")
                return torch.cat(
                    [input_ids, torch.tensor([[42, 99]], device=input_ids.device)],
                    dim=1,
                )

        img = Image.new("RGB", (64, 64), color=(127, 127, 127))
        result = infer_hf.infer_non_cuda(
            _FakeModel(),
            _FakeTokenizer(),
            img,
            device=torch.device("cpu"),
            dtype=torch.float32,
            canvas_size=2048,
        )

        self.assertEqual(result, "<svg></svg>")
        # 2048 / 16 / 4 = 32 queries -> (32 + 1) * 32 + 1 = 1057 image tokens.
        self.assertEqual(int(captured["kwargs"]["images_seq_mask"].sum().item()), 1057)
        self.assertEqual(captured["kwargs"]["pad_token_id"], 99)
        self.assertEqual(
            tuple(captured["kwargs"]["attention_mask"].shape),
            tuple(captured["input_ids"].shape),
        )
        self.assertFalse(captured["mps_autocast"])
        self.assertFalse(captured["cuda_autocast"])


if __name__ == "__main__":
    unittest.main()
