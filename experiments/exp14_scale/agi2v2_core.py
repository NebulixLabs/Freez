"""Exp14 Part B: ThinkGate Fix — Poisson depth sampling + early-exit auxiliary loss.

Key fixes over Exp13:
1. During training, sample R ~ Poisson(lambda=n_loops) clamped [2, n_loops] per batch
   Forces model to produce good outputs at VARIABLE depths
2. Auxiliary loss: reward gate for signaling exit when predictions are already confident
3. Lower gate init bias (0.5 instead of 2.0) and threshold (0.3 instead of 0.4)
4. Gate uses detach() to avoid the autograd warning

Also includes LoopMemory ablation: train with and without LoopMemory.
"""
import argparse, json, math, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "..", "exp13_real"))


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
                * self.weight.float()).to(x.dtype)


def rope_cache(seq_len, head_dim, base=10000.0):
    half = head_dim // 2
    inv = 1.0 / (base ** (torch.arange(0, half, dtype=torch.float32) / half))
    t = torch.arange(seq_len, dtype=torch.float32)
    return torch.cos(torch.outer(t, inv)), torch.sin(torch.outer(t, inv))


def apply_rope(x, cos, sin):
    T = x.size(-2)
    c = cos[:T].to(x.device, torch.float32).unsqueeze(0).unsqueeze(0)
    s = sin[:T].to(x.device, torch.float32).unsqueeze(0).unsqueeze(0)
    x1, x2 = x.float().chunk(2, dim=-1)
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).to(x.dtype)


class LoopBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff):
        super().__init__()
        assert d_model % n_heads == 0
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
        q = self.q_norm(self.wq(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2))
        k = self.k_norm(self.wk(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2))
        v = self.wv(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.wo(y.transpose(1, 2).contiguous().view(B, T, D))
        h2 = self.ln2(x)
        return x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))


class ThinkGateV2(nn.Module):
    """FIXED ThinkGate: lower init, uses detach, provides training signal."""

    def __init__(self, d_model, threshold=0.3):
        super().__init__()
        self.threshold = threshold
        self.gate = nn.Sequential(
            nn.Linear(d_model, 16, bias=False),
            nn.SiLU(),
            nn.Linear(16, 1, bias=True),
        )
        # Init bias to 0.5 (sigmoid ≈ 0.62, much closer to threshold than old 0.88)
        nn.init.constant_(self.gate[-1].bias, 0.5)

    def forward(self, h, loop_idx=0):
        score = torch.sigmoid(self.gate(h.float().mean(dim=1)))  # (B, 1)
        mean_score = score.mean()
        should_stop = (not self.training) and (float(mean_score.detach()) < self.threshold) and (loop_idx >= 2)
        return score, mean_score, should_stop


class ICLLoopMemoryV2(nn.Module):
    """LoopMemory with cleaner interface."""

    def __init__(self, d_model, n_memory=8, gate_init=-1.0):
        super().__init__()
        self.n_memory = n_memory
        self.d_model = d_model
        self.mem_queries = nn.Parameter(torch.randn(n_memory, d_model) * 0.01)
        self.compress_k = nn.Linear(d_model, d_model, bias=False)
        self.compress_v = nn.Linear(d_model, d_model, bias=False)
        self.cross_q = nn.Linear(d_model, d_model, bias=False)
        self.cross_out = nn.Linear(d_model, d_model, bias=False)
        self.norm_in = RMSNorm(d_model)
        self.norm_out = RMSNorm(d_model)
        self.scale = d_model ** -0.5
        self.mem_gate = nn.Parameter(torch.tensor(gate_init))

    def compress(self, h):
        h_n = self.norm_in(h)
        q = F.normalize(self.mem_queries, dim=-1)
        k = F.normalize(self.compress_k(h_n), dim=-1)
        v = self.compress_v(h_n)
        logits = torch.einsum("md,btd->bmt", q, k) / self.scale
        lmax = logits.max(dim=-1, keepdim=True).values
        e = torch.exp(logits - lmax)
        cw = torch.cumsum(e, dim=-1)
        ev = e.unsqueeze(-1) * v.unsqueeze(1)
        cv = torch.cumsum(ev, dim=-2)
        mem = cv / cw.clamp(min=1e-9).unsqueeze(-1)
        return mem.transpose(1, 2).contiguous()

    def attend(self, h, memory):
        q = F.normalize(self.cross_q(h), dim=-1).unsqueeze(-2)
        m = F.normalize(memory, dim=-1)
        attn = torch.softmax((q * m).sum(-1) / self.scale, dim=-1)
        out = (attn.unsqueeze(-1) * m).sum(dim=-2)
        return torch.sigmoid(self.mem_gate) * self.norm_out(self.cross_out(out))

    def forward(self, h, prev_memory=None):
        if prev_memory is not None:
            h = h + self.attend(h, prev_memory)
        return h, self.compress(h)


class AnthraciteAGI2v2(nn.Module):
    """AGI-2 v2: Poisson depth + fixed ThinkGate + optional LoopMemory."""

    def __init__(self, vocab_size=4096, d_model=256, n_heads=8, n_loops=8,
                 d_ff=704, seq_len=64, n_memory=8, gate_init=-1.0,
                 use_loop_memory=True, use_think_gate=True,
                 poisson_depth=True, gate_aux_weight=0.01):
        super().__init__()
        self.cfg = dict(
            arch="anthracite_agi2_v2", vocab_size=vocab_size, d_model=d_model,
            n_heads=n_heads, n_loops=n_loops, d_ff=d_ff, seq_len=seq_len,
            n_memory=n_memory, gate_init=gate_init,
            use_loop_memory=use_loop_memory, use_think_gate=use_think_gate,
            poisson_depth=poisson_depth, gate_aux_weight=gate_aux_weight,
        )
        self.d_model = d_model
        self.n_loops = n_loops
        self.use_loop_memory = use_loop_memory
        self.use_think_gate = use_think_gate
        self.poisson_depth = poisson_depth
        self.gate_aux_weight = gate_aux_weight

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.loop_emb = nn.Parameter(torch.randn(n_loops, d_model) * 0.02)
        self.loop_scale = nn.Parameter(torch.ones(n_loops))
        self.inject = nn.Parameter(torch.zeros(n_loops))
        self.block = LoopBlock(d_model, n_heads, d_ff)
        self.ln_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # tie

        if use_loop_memory:
            self.loop_memory = ICLLoopMemoryV2(d_model, n_memory=n_memory, gate_init=gate_init)
        if use_think_gate:
            self.think_gate = ThinkGateV2(d_model, threshold=0.3)

        cos, sin = rope_cache(seq_len, d_model // n_heads)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        self.block.wo.weight.data *= 0.02 / math.sqrt(2.0 * n_loops)
        self.block.w_down.weight.data *= 0.02 / math.sqrt(2.0 * n_loops)
        self._last_loops = n_loops
        self._last_gates = []

    def _init_weights(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0.0, 0.02)
        elif isinstance(m, RMSNorm):
            nn.init.ones_(m.weight)

    def forward(self, idx, force_loops=None):
        """Forward with Poisson depth sampling during training."""
        T = idx.size(1)
        if self.rope_cos.size(0) < T:
            cos, sin = rope_cache(T, self.d_model // self.block.n_heads)
            self.rope_cos = cos.to(idx.device)
            self.rope_sin = sin.to(idx.device)

        x0 = self.tok_emb(idx)
        x = x0
        memory = None
        gate_scores = []
        aux_loss = torch.tensor(0.0, device=idx.device)

        # Determine number of loops
        if force_loops is not None:
            n_loops = force_loops
        elif self.training and self.poisson_depth:
            # Poisson-sampled depth, clamped [2, n_loops]
            lam = float(self.n_loops)
            r = int(np.random.poisson(lam))
            n_loops = max(2, min(self.n_loops, r))
        else:
            n_loops = self.n_loops

        loops_run = 0
        for l in range(n_loops):
            x_in = x + self.loop_emb[min(l, self.n_loops - 1)].to(x.dtype)

            if self.use_loop_memory:
                x_in, memory = self.loop_memory(x_in, memory)

            delta = self.block(x_in, self.rope_cos, self.rope_sin) - x_in
            x = x_in + self.loop_scale[min(l, self.n_loops - 1)].to(x.dtype) * delta
            x = x + self.inject[min(l, self.n_loops - 1)].to(x.dtype) * x0
            loops_run += 1

            if self.use_think_gate:
                score, mean_score, should_stop = self.think_gate(x, l)
                gate_scores.append(float(mean_score.detach()))

                if self.training:
                    # Auxiliary loss: encourage gate to predict low score at later loops
                    # when output is already confident (low entropy of predictions)
                    if l >= 2:
                        with torch.no_grad():
                            logits_now = self.lm_head(self.ln_f(x))
                            entropy = -(F.softmax(logits_now, -1) * F.log_softmax(logits_now, -1)).sum(-1).mean()
                            # Target: gate should be low when entropy is low
                            target_score = torch.clamp(entropy / 8.0, 0.0, 1.0)  # normalize
                        gate_loss = (mean_score - target_score).pow(2)
                        aux_loss = aux_loss + gate_loss * self.gate_aux_weight

                if should_stop and not self.training:
                    self._last_loops = loops_run
                    self._last_gates = gate_scores
                    break

        self._last_loops = loops_run
        self._last_gates = gate_scores

        logits = self.lm_head(self.ln_f(x))
        return logits, aux_loss

    def param_count(self):
        total = sum(p.numel() for p in self.parameters())
        breakdown = {
            "total": total,
            "tok_emb": self.tok_emb.weight.numel(),
            "block": sum(p.numel() for p in self.block.parameters()),
            "ln_f": sum(p.numel() for p in self.ln_f.parameters()),
        }
        if self.use_loop_memory:
            breakdown["loop_memory"] = sum(p.numel() for p in self.loop_memory.parameters())
        if self.use_think_gate:
            breakdown["think_gate"] = sum(p.numel() for p in self.think_gate.parameters())
        return breakdown


def build_agi2v2(config_name, vocab_size=4096, seq_len=64):
    """Build AGI-2 v2 models for different ablation configs."""
    configs = {
        "agi2v2_full": dict(
            d_model=256, n_heads=8, n_loops=8, d_ff=704, n_memory=8,
            use_loop_memory=True, use_think_gate=True, poisson_depth=True,
        ),
        "agi2v2_no_memory": dict(
            d_model=256, n_heads=8, n_loops=8, d_ff=704, n_memory=8,
            use_loop_memory=False, use_think_gate=True, poisson_depth=True,
        ),
        "agi2v2_no_gate": dict(
            d_model=256, n_heads=8, n_loops=8, d_ff=704, n_memory=8,
            use_loop_memory=True, use_think_gate=False, poisson_depth=False,
        ),
        "agi2v2_minimal": dict(
            d_model=256, n_heads=8, n_loops=8, d_ff=704, n_memory=8,
            use_loop_memory=False, use_think_gate=False, poisson_depth=False,
        ),
    }
    cfg = configs[config_name]
    return AnthraciteAGI2v2(vocab_size=vocab_size, seq_len=seq_len, **cfg)


if __name__ == "__main__":
    # Quick test
    for name in ["agi2v2_full", "agi2v2_no_memory", "agi2v2_no_gate", "agi2v2_minimal"]:
        m = build_agi2v2(name)
        pc = m.param_count()
        print(f"{name}: {pc}")
        x = torch.randint(0, 4096, (2, 64))
        logits, aux = m(x)
        print(f"  logits={logits.shape} aux={aux.item():.6f}")
