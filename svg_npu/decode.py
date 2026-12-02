# SPDX-License-Identifier: Apache-2.0
"""The native decode loop: device projections, CPU norm, RoPE, attention, routing.

One token per ``step``: RMSNorm -> device QKV -> RoPE -> attention over the
causal prefix -> device O -> residual -> RMSNorm -> device FFN (dense chunks or
six weighted experts plus the two shared halves) -> residual. The device holds
every projection, including the vocabulary head, so a failed dispatch is an
error rather than a CPU fallback.
"""

import contextlib
import os

import torch
import torch.nn.functional as F

from . import spec


def rope_tables(capacity: int):
    """BF16 cos/sin for integer positions ``0 .. capacity-1``, HF's formula."""
    inv_freq = 1.0 / (spec.ROPE_THETA ** (torch.arange(0, spec.HEAD_DIM, 2).float()
                                         / spec.HEAD_DIM))
    freqs = torch.outer(torch.arange(capacity, dtype=inv_freq.dtype), inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(torch.bfloat16), emb.sin().to(torch.bfloat16)


#: Live length from which an injected native attention callable replaces public
#: SDPA. The kernel is faster at every measured depth (0.35 vs 5.42 ms for the
#: 12-layer sweep at 1060, 0.39 vs 10.90 at 3108) and matches SDPA within the
#: split tolerance (per-layer rel L2 1.9e-3), so the split sits below the
#: model's 1060-token prefix and the short requests use it too.
NATIVE_ATTENTION_MIN = 1024

#: Intra-op threads a CPU attention stage wants. The kernel's OpenMP team is
#: sized from this pool, and 16 threads is 2x the 8-thread sweep at every depth
#: (8.7 -> 4.4 ms at 8192, 34.4 -> 17.4 ms at 32752) while 32 adds nothing.
THREADS = 16


@contextlib.contextmanager
def borrow_threads(count: int = THREADS):
    """Raise the intra-op pool for one CPU-bound stage, then put it back.

    ``torch.set_num_threads`` is process-wide, so the previous count is always
    restored: the attention kernel sizes its team from it, and a leak would
    silently change the next stage. The pool is never shrunk -- a caller that
    already has more threads keeps them.
    """
    previous = torch.get_num_threads()
    target = max(previous, min(count, os.cpu_count() or 1))
    if target == previous:
        yield
        return
    torch.set_num_threads(target)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


class Decoder:
    """Per-image decoder state: BF16 K/V cache and the CPU tensors it needs."""

    def __init__(self, model, device, *, cpu_attention=None):
        self.device = device
        self._cpu_attention = cpu_attention
        self.embed = model.get_input_embeddings()
        self.input_norm = [
            model.model.layers[layer].input_layernorm.weight.detach().to(torch.bfloat16)
            for layer in range(spec.NUM_LAYERS)]
        self.post_norm = [
            model.model.layers[layer].post_attention_layernorm.weight.detach().to(torch.bfloat16)
            for layer in range(spec.NUM_LAYERS)]
        self.router = [
            None if spec.layer_is_dense(layer)
            else model.model.layers[layer].mlp.gate.weight.detach().to(torch.float32)
            for layer in range(spec.NUM_LAYERS)]
        self.final_norm = model.model.norm.weight.detach().to(torch.bfloat16)
        self.capacity = 0
        self.length = 0
        self.k = []
        self.v = []
        self.cos = None
        self.sin = None

    def seed(self, past_key_values, capacity: int) -> None:
        """Allocate the cache once and copy an existing prefix into it.

        Slots past the prefix are deliberately left uninitialized: ``step``
        writes K and V for a position before ``_attention`` reads
        ``:position + 1``, and a retried position overwrites the same slot, so
        no slot is read before it is written.
        """
        if capacity < 1:
            raise ValueError(f"capacity must be positive, got {capacity}")
        self.capacity = capacity
        self.k = [torch.empty(1, spec.NUM_HEADS, capacity, spec.HEAD_DIM,
                              dtype=torch.bfloat16) for _ in range(spec.NUM_LAYERS)]
        self.v = [torch.empty_like(tensor) for tensor in self.k]
        length = 0
        for layer, (k, v) in enumerate(past_key_values):
            length = k.shape[2]
            if length > capacity:
                raise ValueError(f"prefix of {length} rows exceeds capacity {capacity}")
            self.k[layer][:, :, :length] = k
            self.v[layer][:, :, :length] = v
        self.length = length
        self.cos, self.sin = rope_tables(capacity)

    # -- primitives --------------------------------------------------------
    @staticmethod
    def _rmsnorm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        wide = x.to(torch.float32)
        variance = wide.pow(2).mean(-1, keepdim=True)
        return weight * (wide * torch.rsqrt(variance + spec.RMS_NORM_EPS)).to(x.dtype)

    def _rope(self, x: torch.Tensor, position: int) -> torch.Tensor:
        half = spec.HEAD_DIM // 2
        cos, sin = self.cos[position], self.sin[position]
        low, high = x[..., :half], x[..., half:]
        return torch.cat([low * cos[:half] - high * sin[:half],
                          high * cos[half:] + low * sin[half:]], dim=-1)

    def _attention(self, layer: int, query: torch.Tensor, position: int) -> torch.Tensor:
        live = position + 1
        if (live >= NATIVE_ATTENTION_MIN and self._cpu_attention is not None
                and query.is_contiguous()):
            return self._cpu_attention(query, self.k[layer], self.v[layer], live)
        q = query.view(1, spec.NUM_HEADS, 1, spec.HEAD_DIM)
        k = self.k[layer][:, :, :live]
        v = self.v[layer][:, :, :live]
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
        return out.view(spec.NUM_HEADS * spec.HEAD_DIM)

    def route(self, layer: int, hidden: torch.Tensor):
        """Top-6 of the softmax over all 64 experts, unrenormalized, scale 1.0."""
        wide = hidden.to(torch.float32).unsqueeze(0)
        logits = F.linear(wide, self.router[layer], None)
        scores = logits.softmax(dim=-1, dtype=torch.float32)
        topk_weight, topk_idx = torch.topk(
            scores, k=spec.N_EXPERTS_PER_TOK, dim=-1, sorted=False)
        return topk_idx[0].tolist(), topk_weight[0].numpy()

    def head(self, normalized_hidden: torch.Tensor) -> torch.Tensor:
        """Live vocabulary logits of one normalized hidden state."""
        with torch.inference_mode():
            logits = self.device.run_head(normalized_hidden.float().numpy())
        return torch.from_numpy(logits)

    # -- one step ----------------------------------------------------------
    def step(self, token_id: int) -> torch.Tensor:
        """Feed one generated token and return the logits of the next."""
        position = self.length
        if position >= self.capacity:
            raise RuntimeError(
                f"no cache slot for position {position}; capacity is {self.capacity}")
        with torch.inference_mode():
            x = self.embed.weight[token_id].to(torch.bfloat16)
            for layer in range(spec.NUM_LAYERS):
                residual = x
                qkv = self.device.run_qkv(
                    layer, self._rmsnorm(x, self.input_norm[layer]).float().numpy())
                rows = torch.from_numpy(qkv).to(torch.bfloat16).view(
                    3, spec.NUM_HEADS, spec.HEAD_DIM)
                query = self._rope(rows[0], position)
                self.k[layer][0, :, position] = self._rope(rows[1], position)
                self.v[layer][0, :, position] = rows[2]
                attention = self._attention(layer, query, position)
                x = residual + torch.from_numpy(
                    self.device.run_o(layer, attention.float().numpy())).to(torch.bfloat16)

                residual = x
                hidden = self._rmsnorm(x, self.post_norm[layer])
                if spec.layer_is_dense(layer):
                    routed, shared = self.device.run_ffn(layer, hidden.float().numpy())
                else:
                    experts, weights = self.route(layer, hidden)
                    routed, shared = self.device.run_ffn(
                        layer, hidden.float().numpy(), experts, weights)
                mlp = (torch.from_numpy(routed).to(torch.bfloat16)
                       + torch.from_numpy(shared).to(torch.bfloat16))
                x = residual + mlp

            self.length = position + 1
            logits = self.device.run_head(
                self._rmsnorm(x, self.final_norm).float().numpy())
        return torch.from_numpy(logits)
