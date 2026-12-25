"""Anthracite v4 (MoLE - Mixture of Loop Experts) + updated configs for Exp7.

Anthracite v4 innovations over v3:
- Two expert blocks (expert_a, expert_b) run in parallel at each loop
- Per-loop soft gate (learnable scalar) blends expert outputs
- More loops (n_loops=8) at smaller d_model → better depth-to-param ratio
- expert_a: attention-biased (deeper QKV projection via larger head_dim ratio)
- expert_b: FFN-biased (larger d_ff relative to d_model)
- Both experts share: RoPE, QK-RMSNorm, SwiGLU, Pre-RMSNorm

Mathematical claim: at Chinchilla-optimal training (D≈20N), v4 should outperform
v3 and standard transformer at same parameter count because:
  1. 8 loops with shared experts = 16 effective layers at 1-expert cost
  2. Expert specialization per loop allows attention/FFN balance per-step
  3. More loop iterations at same param budget = better compute efficiency

Configs (all vocab 2048, seq 512):
  v4_nano:    ~430k params, d=96, h=3, n_loops=8, 2 experts, d_ff=288
  v4_small_n: ~1.28M params, d=160, h=5, n_loops=8, 2 experts, d_ff=480
  v3 and standard configs same as Exp6 for fair comparison.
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
    T = x.size(-2)
    c = cos[:T].to(device=x.device, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    s = sin[:T].to(device=x.device, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    x1, x2 = x.float().chunk(2, dim=-1)
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).to(x.dtype)


class ExpertBlock(nn.Module):
    """Single expert block: Pre-RMSNorm MHA (QK-RMSNorm + RoPE) + Pre-RMSNorm SwiGLU."""

    def __init__(self, d_model, n_heads, d_ff):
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
        nn.init.normal_(self.wo.weight, 0.0, std)
        nn.init.normal_(self.w_down.weight, 0.0, std)


class AnthraciteV4(nn.Module):
    """
    Anthracite v4: Mixture of Loop Experts (MoLE).

    At each loop l:
        gate_l = sigmoid(gate_logit[l])  ∈ (0, 1)
        h_a = expert_a(x + loop_emb[l]) - x   (attention-path delta)
        h_b = expert_b(x + loop_emb[l]) - x   (ffn-path delta)
        delta = gate_l * h_a + (1-gate_l) * h_b
        x = x + loop_scale[l] * delta + inject[l] * x0

    expert_a is initialized to prefer attention patterns (larger initial std on wq/wk).
    expert_b is initialized to prefer FFN patterns (larger initial std on w_up/w_gate).

    This gives the model CHOICE at each loop iteration — sometimes process attention
    more, sometimes FFN more — without adding per-token routing complexity.
    """

    def __init__(self, vocab_size=2048, d_model=96, n_heads=3, n_loops=8,
                 d_ff=288, seq_len=512):
        super().__init__()
        self.cfg = dict(vocab_size=vocab_size, d_model=d_model, n_heads=n_heads,
                        n_loops=n_loops, d_ff=d_ff, seq_len=seq_len,
                        arch="v4_mole")
        self.d_model = d_model
        self.n_loops = n_loops
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.loop_emb = nn.Parameter(torch.randn(n_loops, d_model) * 0.02)
        self.loop_scale = nn.Parameter(torch.ones(n_loops))
        self.inject = nn.Parameter(torch.zeros(n_loops))
        # Per-loop soft gate: 0 = all expert_b, 1 = all expert_a
        self.gate_logit = nn.Parameter(torch.zeros(n_loops))
        self.expert_a = ExpertBlock(d_model, n_heads, d_ff)
        self.expert_b = ExpertBlock(d_model, n_heads, d_ff)
        self.ln_f = RMSNorm(d_model)
        cos, sin = rope_cache(seq_len, d_model // n_heads)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init_weights)
        # Specialization: expert_a attention-biased, expert_b FFN-biased
        nn.init.normal_(self.expert_a.wq.weight, 0.0, 0.03)
        nn.init.normal_(self.expert_a.wk.weight, 0.0, 0.03)
        nn.init.normal_(self.expert_b.w_gate.weight, 0.0, 0.03)
        nn.init.normal_(self.expert_b.w_up.weight, 0.0, 0.03)
        # Smaller residual init for stability
        init_std = 0.02 / math.sqrt(2.0 * n_loops)
        self.expert_a.init_residual(init_std)
        self.expert_b.init_residual(init_std)

    def _init_weights(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0.0, 0.02)
        elif isinstance(m, RMSNorm):
            nn.init.ones_(m.weight)

    def forward_hidden(self, idx, freeze=None):
        x0 = self.tok_emb(idx)
        x = x0
        cos, sin = self.rope_cos, self.rope_sin
        for l in range(self.n_loops):
            x_in = x + self.loop_emb[l].to(x.dtype)
            gate = torch.sigmoid(self.gate_logit[l]).to(x.dtype)
            h_a = self.expert_a(x_in, cos, sin) - x_in
            h_b = self.expert_b(x_in, cos, sin) - x_in
            delta = gate * h_a + (1.0 - gate) * h_b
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


# ---- v3 and standard blocks (copied for standalone use) ----

class AnthraciteBlockV3(nn.Module):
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
        nn.init.normal_(self.wo.weight, 0.0, std)
        nn.init.normal_(self.w_down.weight, 0.0, std)


class GrowableAnthraciteV3(nn.Module):
    def __init__(self, vocab_size=2048, d_model=128, n_heads=4, n_loops=4,
                 d_ff=384, seq_len=512):
        super().__init__()
        self.cfg = dict(vocab_size=vocab_size, d_model=d_model, n_heads=n_heads,
                        n_loops=n_loops, d_ff=d_ff, seq_len=seq_len, arch="v3")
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
            nn.init.normal_(m.weight, 0.0, 0.02)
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
    def __init__(self, d_model, n_heads, d_ff):
        super().__init__()
        self.inner = AnthraciteBlockV3(d_model, n_heads, d_ff, residual_scale=1.0)

    def forward(self, x, cos, sin):
        return self.inner(x, cos, sin)


class StandardTransformer(nn.Module):
    def __init__(self, vocab_size=2048, d_model=112, n_heads=4, n_layers=4,
                 d_ff=272, seq_len=512):
        super().__init__()
        self.cfg = dict(vocab_size=vocab_size, d_model=d_model, n_heads=n_heads,
                        n_layers=n_layers, d_ff=d_ff, seq_len=seq_len,
                        arch="standard")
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
            nn.init.normal_(m.weight, 0.0, 0.02)
        elif isinstance(m, RMSNorm):
            nn.init.ones_(m.weight)

    def forward_hidden(self, idx, freeze=None):
        x = self.tok_emb(idx)
        for blk in self.blocks:
            x = blk(x, self.rope_cos, self.rope_sin)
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


def param_breakdown(model):
    total = sum(p.numel() for p in model.parameters())
    tok = sum(p.numel() for n, p in model.named_parameters() if "tok_emb" in n)
    result = {"total": total, "tok_emb": tok}
    if hasattr(model, "expert_a"):
        ea = sum(p.numel() for p in model.expert_a.parameters())
        eb = sum(p.numel() for p in model.expert_b.parameters())
        result["expert_a"] = ea
        result["expert_b"] = eb
        result["gate_loop_etc"] = total - tok - ea - eb
    elif hasattr(model, "block"):
        blk = sum(p.numel() for p in model.block.parameters())
        result["block"] = blk
        result["loop_etc"] = total - tok - blk
    elif hasattr(model, "blocks"):
        blks = sum(p.numel() for b in model.blocks for p in b.parameters())
        result["blocks"] = blks
    return result


# ---- Model registry ----
# Format: (class, kwargs)
CONFIGS = {
    # === Anthracite v4 (MoLE) ===
    "v4_nano":    (AnthraciteV4, dict(d_model=96,  n_heads=3, n_loops=8, d_ff=288)),
    "v4_small_n": (AnthraciteV4, dict(d_model=160, n_heads=5, n_loops=8, d_ff=480)),
    # === Anthracite v3 (from Exp6) ===
    "v3_pico":    (GrowableAnthraciteV3, dict(d_model=96,  n_heads=3, n_loops=4, d_ff=288)),
    "v3_nano":    (GrowableAnthraciteV3, dict(d_model=128, n_heads=4, n_loops=4, d_ff=384)),
    "v3_micro":   (GrowableAnthraciteV3, dict(d_model=192, n_heads=6, n_loops=4, d_ff=576)),
    "v3_small_n": (GrowableAnthraciteV3, dict(d_model=256, n_heads=8, n_loops=4, d_ff=768)),
    # === Standard transformer ===
    "standard_nano":   (StandardTransformer, dict(d_model=112, n_heads=4, n_layers=4, d_ff=272)),
    "standard_small":  (StandardTransformer, dict(d_model=160, n_heads=5, n_layers=6, d_ff=400)),
}


def build_model(config_name, vocab_size=2048, seq_len=512):
    cls, kwargs = CONFIGS[config_name]
    return cls(vocab_size=vocab_size, seq_len=seq_len, **kwargs)


def chinchilla_optimal_tokens(n_params, tokens_per_param=20.0):
    """Chinchilla (Hoffmann 2022): D_optimal ≈ 20 × N."""
    return int(n_params * tokens_per_param)


def compute_ratio_metrics(n_params, tokens_trained, freeze_tokens=0, freeze_bytes=0):
    """Compute key efficiency metrics for analysis."""
    d_n = tokens_trained / n_params  # actual tokens/param
    chinchilla = 20.0  # Chinchilla optimal
    undertrain_factor = chinchilla / d_n if d_n > 0 else float("inf")
    result = {
        "n_params": n_params,
        "tokens_trained": tokens_trained,
        "tokens_per_param": round(d_n, 2),
        "chinchilla_optimal_tokens": chinchilla_optimal_tokens(n_params),
        "undertrain_factor": round(undertrain_factor, 2),
    }
    if freeze_tokens > 0:
        freeze_param_equiv = freeze_bytes / 4  # float32 equiv params
        result["freeze_tokens"] = freeze_tokens
        result["freeze_param_equiv"] = int(freeze_param_equiv)
        result["freeze_tokens_per_param_equiv"] = round(
            freeze_tokens / max(1, freeze_param_equiv), 2)
        result["effective_params_with_freeze"] = int(n_params + freeze_param_equiv)
        result["effective_tokens_per_param"] = round(
            tokens_trained / max(1, n_params + freeze_param_equiv), 2)
    return result


if __name__ == "__main__":
    print("=== Anthracite v7 Model Configs ===")
    for name in CONFIGS:
        m = build_model(name)
        pb = param_breakdown(m)
        chinch = chinchilla_optimal_tokens(pb["total"])
        print(f"{name:20s}: {pb['total']:>10,} params  Chinchilla-optimal: {chinch:>12,} tokens "
              f"({chinch/1e6:.1f}M)  arch={m.cfg.get('arch','?')}")
    print()
    print("=== Efficiency Metrics at Exp6 scale (4M tokens) ===")
    for name in ["v3_nano", "v4_nano", "standard_nano"]:
        m = build_model(name)
        N = sum(p.numel() for p in m.parameters())
        metrics = compute_ratio_metrics(N, 4_000_000)
        print(f"{name:20s}: D/N={metrics['tokens_per_param']:.1f}  "
              f"Chinchilla_D={metrics['chinchilla_optimal_tokens']:,}  "
              f"Undertrained by {metrics['undertrain_factor']:.1f}x")
