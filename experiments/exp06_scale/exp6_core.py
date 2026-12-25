"""Anthracite v3 core: looped shared-block decoder with optional Freeze hook.

Design (Exp6):
  - token embedding tied with lm_head, RoPE (no positional parameters)
  - one shared transformer block applied n_loops times
  - pre-RMSNorm causal MHA with QK-RMSNorm + pre-RMSNorm SwiGLU
  - per-loop iteration embedding, per-loop residual scale, optional input injection
  - final RMSNorm -> hidden h; a Freeze hook may transform h before the tied lm_head
  - Freeze query: q(h) = L2-normalize(h)

A parameter-matched standard transformer baseline (`StandardTransformer`) is included
for architecture comparisons on the same data and token budget.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


def rope_cache(seq_len, head_dim, base=10000.0):
    half = head_dim // 2
    inv = 1.0 / (base ** (torch.arange(0, half, dtype=torch.float32) / half))
    t = torch.arange(seq_len, dtype=torch.float32)
    ang = torch.outer(t, inv)
    return torch.cos(ang), torch.sin(ang)


def apply_rope(x, cos, sin):
    # x: (B, H, T, D); split-half rotation
    T = x.size(-2)
    c = cos[:T].to(device=x.device, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    s = sin[:T].to(device=x.device, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    x1, x2 = x.float().chunk(2, dim=-1)
    out = torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)
    return out.to(x.dtype)


class AnthraciteBlockV3(nn.Module):
    """Shared loop block: pre-RMSNorm MHA (QK-RMSNorm, RoPE, causal) + pre-RMSNorm SwiGLU."""

    def __init__(self, d_model, n_heads, d_ff, residual_scale=1.0):
        super().__init__()
        assert d_model % n_heads == 0 and (d_model // n_heads) % 2 == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.ln1 = RMSNorm(d_model)
        self.ln2 = RMSNorm(d_model)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.residual_scale = residual_scale

    def forward(self, x, cos, sin):
        B, T, D = x.shape
        h = self.ln1(x)
        q = self.wq(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.wv(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        q = self.q_norm(q)
        k = self.k_norm(k)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.wo(y)
        h2 = self.ln2(x)
        x = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        return x

    def init_residual(self, std):
        nn.init.normal_(self.wo.weight, mean=0.0, std=std)
        nn.init.normal_(self.w_down.weight, mean=0.0, std=std)


class GrowableAnthraciteV3(nn.Module):
    def __init__(self, vocab_size=16384, d_model=768, n_heads=12, n_loops=6,
                 d_ff=2048, seq_len=1024):
        super().__init__()
        self.cfg = dict(vocab_size=vocab_size, d_model=d_model, n_heads=n_heads,
                        n_loops=n_loops, d_ff=d_ff, seq_len=seq_len)
        self.d_model = d_model
        self.n_loops = n_loops
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.loop_emb = nn.Parameter(torch.randn(n_loops, d_model) * 0.02)
        self.loop_scale = nn.Parameter(torch.ones(n_loops))
        self.inject = nn.Parameter(torch.zeros(n_loops))
        self.block = AnthraciteBlockV3(d_model, n_heads, d_ff,
                                       residual_scale=1.0 / math.sqrt(2.0 * n_loops))
        self.ln_f = RMSNorm(d_model)
        cos, sin = rope_cache(seq_len, d_model // n_heads)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init_weights)
        self.block.init_residual(0.02 / math.sqrt(2.0 * n_loops))

    def _init_weights(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        elif isinstance(m, RMSNorm):
            nn.init.ones_(m.weight)

    def forward_hidden(self, idx, freeze=None):
        x0 = self.tok_emb(idx)
        x = x0
        cos, sin = self.rope_cos, self.rope_sin
        for l in range(self.n_loops):
            x_in = x + self.loop_emb[l].to(x.dtype)
            delta = self.block(x_in, cos, sin) - x_in
            x = x_in + self.loop_scale[l].to(x.dtype) * delta
            x = x + self.inject[l].to(x.dtype) * x0
        h = self.ln_f(x)
        if freeze is not None:
            h = freeze(h)
        return h

    def logits_from_h(self, h):
        return F.linear(h, self.tok_emb.weight)

    def forward(self, idx, freeze=None):
        return self.logits_from_h(self.forward_hidden(idx, freeze=freeze))

    def query(self, h):
        return F.normalize(h.float(), dim=-1, eps=1e-8)

    def num_params(self):
        return sum(p.numel() for p in self.parameters())


class StandardBlock(nn.Module):
    """Same block internals, used by the non-looped baseline."""

    def __init__(self, d_model, n_heads, d_ff):
        super().__init__()
        self.inner = AnthraciteBlockV3(d_model, n_heads, d_ff, residual_scale=1.0)

    def forward(self, x, cos, sin):
        return self.inner(x, cos, sin)


class StandardTransformer(nn.Module):
    """Parameter-matched standard transformer baseline (separate block per layer)."""

    def __init__(self, vocab_size=16384, d_model=416, n_heads=8, n_layers=6,
                 d_ff=1152, seq_len=1024):
        super().__init__()
        self.cfg = dict(vocab_size=vocab_size, d_model=d_model, n_heads=n_heads,
                        n_layers=n_layers, d_ff=d_ff, seq_len=seq_len)
        self.d_model = d_model
        self.n_layers = n_layers
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([
            StandardBlock(d_model, n_heads, d_ff) for _ in range(n_layers)
        ])
        self.ln_f = RMSNorm(d_model)
        cos, sin = rope_cache(seq_len, d_model // n_heads)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init_weights)
        for b in self.blocks:
            b.inner.init_residual(0.02 / math.sqrt(2.0 * n_layers))

    def _init_weights(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        elif isinstance(m, RMSNorm):
            nn.init.ones_(m.weight)

    def forward_hidden(self, idx, freeze=None):
        x = self.tok_emb(idx)
        cos, sin = self.rope_cos, self.rope_sin
        for block in self.blocks:
            x = block(x, cos, sin)
        h = self.ln_f(x)
        if freeze is not None:
            h = freeze(h)
        return h

    def logits_from_h(self, h):
        return F.linear(h, self.tok_emb.weight)

    def forward(self, idx, freeze=None):
        return self.logits_from_h(self.forward_hidden(idx, freeze=freeze))

    def query(self, h):
        return F.normalize(h.float(), dim=-1, eps=1e-8)

    def num_params(self):
        return sum(p.numel() for p in self.parameters())


CONFIGS = {
    # small-vocab CPU profiles (vocab 2048/4096 keep the tied lm_head cheap)
    "v3_pico": dict(vocab_size=2048, d_model=96, n_heads=3, n_loops=4,
                    d_ff=288, seq_len=512),
    "v3_nano": dict(vocab_size=2048, d_model=128, n_heads=4, n_loops=4,
                    d_ff=384, seq_len=512),
    "v3_micro": dict(vocab_size=2048, d_model=192, n_heads=6, n_loops=4,
                     d_ff=512, seq_len=512),
    "v3_small_n": dict(vocab_size=2048, d_model=256, n_heads=8, n_loops=4,
                       d_ff=768, seq_len=512),
    "v3_tiny": dict(vocab_size=16384, d_model=256, n_heads=8, n_loops=4,
                    d_ff=768, seq_len=512),
    "v3_small": dict(vocab_size=16384, d_model=448, n_heads=8, n_loops=4,
                     d_ff=1152, seq_len=1024),
    "v3_medium": dict(vocab_size=16384, d_model=768, n_heads=12, n_loops=6,
                      d_ff=2048, seq_len=1024),
    "v3_large": dict(vocab_size=16384, d_model=1024, n_heads=16, n_loops=8,
                     d_ff=2816, seq_len=1024),
    "standard_nano": dict(vocab_size=2048, d_model=112, n_heads=4, n_layers=2,
                          d_ff=272, seq_len=512),
    "standard_micro": dict(vocab_size=2048, d_model=144, n_heads=6, n_layers=2,
                           d_ff=384, seq_len=512),
    "standard_tiny": dict(vocab_size=16384, d_model=208, n_heads=8, n_layers=3,
                          d_ff=576, seq_len=512),
    "standard_medium": dict(vocab_size=16384, d_model=416, n_heads=8, n_layers=6,
                            d_ff=1152, seq_len=1024),
}


def build_model(name):
    if name.startswith("standard"):
        return StandardTransformer(**CONFIGS[name])
    return GrowableAnthraciteV3(**CONFIGS[name])


def param_breakdown(model):
    out = {"total": model.num_params()}
    if isinstance(model, GrowableAnthraciteV3):
        out.update({
            "tok_emb": model.tok_emb.weight.numel(),
            "loop_emb": model.loop_emb.numel(),
            "block": sum(p.numel() for p in model.block.parameters()),
            "ln_f": model.ln_f.weight.numel(),
        })
    else:
        out.update({
            "tok_emb": model.tok_emb.weight.numel(),
            "blocks": sum(p.numel() for p in model.blocks.parameters()),
            "ln_f": model.ln_f.weight.numel(),
        })
    return out


def adapter_apply(h, w_in, w_out):
    """h: (..., d); w_in: (r, d); w_out: (d, r) -> h + w_out @ GELU(w_in @ h)."""
    return h + F.linear(F.gelu(F.linear(h, w_in)), w_out)
