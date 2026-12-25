"""Exp5 core: GrowableAnthracite ("Anthracite v2").

Modern looped decoder:
  - token embedding (tied with lm_head), no positional parameters (RoPE)
  - one shared transformer block (pre-RMSNorm, causal MHA + RoPE, SwiGLU FFN), looped n_loops times
  - per-loop iteration embedding
  - final RMSNorm -> hidden state h (d_model)
  - Freeze key: L2-normalized h itself (no separate untrained projection)
  - expert slices: h' = h + W_out @ GELU(W_in @ h), rank r (2*r*d params each)

Total trainable parameters (d=160, V=4096, n_loops=4, d_ff=500): 998,880.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB_SIZE = 4096
PAD_ID = 0
EOS_ID = 1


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


class AnthraciteBlockV2(nn.Module):
    """Shared loop block: pre-RMSNorm MHA (RoPE, causal) + pre-RMSNorm SwiGLU."""

    def __init__(self, d_model, n_heads, d_ff):
        super().__init__()
        assert d_model % n_heads == 0 and (d_model // n_heads) % 2 == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.ln1 = RMSNorm(d_model)
        self.ln2 = RMSNorm(d_model)
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x, cos, sin):
        B, T, D = x.shape
        h = self.ln1(x)
        q = self.wq(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.wv(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.wo(y)
        h2 = self.ln2(x)
        x = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        return x


class GrowableAnthracite(nn.Module):
    def __init__(self, vocab_size=VOCAB_SIZE, d_model=160, n_heads=4, n_loops=4,
                 d_ff=500, seq_len=512):
        super().__init__()
        self.cfg = dict(vocab_size=vocab_size, d_model=d_model, n_heads=n_heads,
                        n_loops=n_loops, d_ff=d_ff, seq_len=seq_len)
        self.d_model = d_model
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.loop_emb = nn.Parameter(torch.randn(n_loops, d_model) * 0.02)
        self.block = AnthraciteBlockV2(d_model, n_heads, d_ff)
        self.ln_f = RMSNorm(d_model)
        cos, sin = rope_cache(seq_len, d_model // n_heads)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        elif isinstance(m, RMSNorm):
            nn.init.ones_(m.weight)

    def forward_hidden(self, idx):
        x = self.tok_emb(idx)
        cos, sin = self.rope_cos, self.rope_sin
        for l in range(self.cfg["n_loops"]):
            x = self.block(x + self.loop_emb[l].to(x.dtype), cos, sin)
        return self.ln_f(x)

    def logits_from_h(self, h):
        return F.linear(h, self.tok_emb.weight)

    def forward(self, idx):
        return self.logits_from_h(self.forward_hidden(idx))

    def query(self, h):
        """Freeze query: L2-normalized final hidden state (d_model dims)."""
        return F.normalize(h.float(), dim=-1, eps=1e-8)

    def num_params(self):
        return sum(p.numel() for p in self.parameters())


def param_breakdown(model):
    return {
        "tok_emb": model.tok_emb.weight.numel(),
        "loop_emb": model.loop_emb.numel(),
        "block": sum(p.numel() for p in model.block.parameters()),
        "ln_f": model.ln_f.weight.numel(),
        "total": model.num_params(),
    }


def adapter_apply(h, w_in, w_out):
    """h: (..., d); w_in: (r, d); w_out: (d, r) -> h + w_out @ GELU(w_in @ h)."""
    return h + F.linear(F.gelu(F.linear(h, w_in)), w_out)
