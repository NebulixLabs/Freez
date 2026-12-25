"""Anthracite Frontier (Exp31) core: models, optimizers, ICL/eval helpers.

Self-contained PyTorch + NumPy so it runs unchanged on Colab T4 and CPU.

Models
------
StandardLM    : decoder-only Transformer (pre-RMSNorm, RoPE, QK-RMSNorm, SwiGLU, tied emb).
FrontierLM    : StandardLM + individually toggleable frontier components:
                  attn_gate     elementwise sigmoid gate on attention output (Qwen3-style)
                  value_residual residual value mixing from layer 0 (ResFormer-style)
                  short_conv    causal depthwise conv residual inside attention input
                  mtp           multi-token (horizon-2) tied-head auxiliary loss
LoopV3LM      : recurrent-depth Transformer: prelude block -> shared core looped R times with
                per-loop FiLM conditioning + loop embedding/scale/input injection -> coda.
                Trained with Poisson-sampled recurrent depth (variable R) by default.

Optimizers
----------
AdamW (torch), AnthraOptV2 (Exp28 Ortho-Adam), AnthraOptV3 (Ortho-Adam with separate
embedding LR and small-parameter group; optional lower/higher NS steps & momentum).
"""
from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Optimizer

BASE_VOCAB = 16384
ICL_MARK = 16384
ICL_QUERY = 16385
ICL_VAL0 = 16386
NVAL = 32
TOTAL_VOCAB = ICL_VAL0 + NVAL          # 16418
PAD = 0
EOS = 1
BOS = 2
USER = 3
ASSISTANT = 4
SYSTEM = 5
END = 6
CODE = 7
ENDCODE = 8


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-5, elementwise_affine: bool = True):
        super().__init__()
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        if elementwise_affine:
            self.weight = nn.Parameter(torch.ones(d))
        else:
            self.register_parameter("weight", None)

    def forward(self, x):
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        if self.weight is not None:
            y = y * self.weight.float()
        return y.to(x.dtype)


def rope_cache(seq_len: int, head_dim: int, base: float = 10000.0):
    half = head_dim // 2
    inv = 1.0 / (base ** (torch.arange(0, half, dtype=torch.float32) / half))
    t = torch.arange(seq_len, dtype=torch.float32)
    return torch.cos(torch.outer(t, inv)), torch.sin(torch.outer(t, inv))


def apply_rope(x, cos, sin):
    T = x.size(-2)
    c = cos[:T].to(device=x.device, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    s = sin[:T].to(device=x.device, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    x1, x2 = x.float().chunk(2, dim=-1)
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).to(x.dtype)


class CausalDWConv(nn.Module):
    """Depthwise causal 1-D convolution applied along the sequence axis."""

    def __init__(self, d: int, kernel_size: int = 4):
        super().__init__()
        self.kernel_size = kernel_size
        self.weight = nn.Parameter(torch.zeros(d, 1, kernel_size))

    def forward(self, x):
        # x: (B, T, D) -> (B, D, T)
        xt = x.transpose(1, 2)
        xt = F.pad(xt, (self.kernel_size - 1, 0))
        y = F.conv1d(xt, self.weight, bias=None, groups=x.size(-1))
        return y.transpose(1, 2)


class Block(nn.Module):
    """Transformer block with optional gated attention, value residual and short conv."""

    def __init__(self, d: int, n_heads: int, d_ff: int, attn_gate: bool = False,
                 short_conv: bool = False, conv_k: int = 4, value_residual: bool = False):
        super().__init__()
        assert d % n_heads == 0
        self.d, self.n_heads, self.head_dim = d, n_heads, d // n_heads
        self.use_gate = attn_gate
        self.use_vres = value_residual
        self.ln1 = RMSNorm(d)
        self.ln2 = RMSNorm(d)
        self.qn, self.kn = RMSNorm(self.head_dim), RMSNorm(self.head_dim)
        self.wq = nn.Linear(d, d, bias=False)
        self.wk = nn.Linear(d, d, bias=False)
        self.wv = nn.Linear(d, d, bias=False)
        self.wo = nn.Linear(d, d, bias=False)
        self.wg = nn.Linear(d, d_ff, bias=False)
        self.wu = nn.Linear(d, d_ff, bias=False)
        self.wd = nn.Linear(d_ff, d, bias=False)
        if attn_gate:
            self.gate = nn.Linear(d, d, bias=False)
        else:
            self.gate = None
        if short_conv:
            self.conv = CausalDWConv(d, conv_k)
        else:
            self.conv = None
        if value_residual:
            self.v_lambda = nn.Parameter(torch.tensor(-1.0))
        else:
            self.v_lambda = None

    def forward(self, x, cos, sin, v0=None):
        B, T, D = x.shape
        h = self.ln1(x)
        if self.conv is not None:
            h = h + self.conv(h)
        q = self.qn(self.wq(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2))
        k = self.kn(self.wk(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2))
        v_raw = self.wv(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v_raw
        if self.use_vres and v0 is not None:
            lam = torch.sigmoid(self.v_lambda)
            v = (1.0 - lam) * v + lam * v0
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, D)
        if self.gate is not None:
            y = y * torch.sigmoid(self.gate(h))
        x = x + self.wo(y)
        h2 = self.ln2(x)
        ff = self.wd(F.silu(self.wg(h2)) * self.wu(h2))
        return x + ff, v_raw


class StandardLM(nn.Module):
    def __init__(self, vocab: int, d_model: int, n_heads: int, n_layers: int,
                 d_ff: int, seq_len: int = 128):
        super().__init__()
        self.cfg = dict(arch="standard", vocab_size=vocab, d_model=d_model, n_heads=n_heads,
                        n_layers=n_layers, d_ff=d_ff, seq_len=seq_len)
        self.d = d_model
        self.tok = nn.Embedding(vocab, d_model)
        self.blocks = nn.ModuleList([Block(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.ln_f = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab, bias=False)
        self.head.weight = self.tok.weight
        cos, sin = rope_cache(seq_len, d_model // n_heads)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init)
        s = 0.02 / math.sqrt(2.0 * n_layers)
        for b in self.blocks:
            nn.init.normal_(b.wo.weight, 0, s)
            nn.init.normal_(b.wd.weight, 0, s)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0, 0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, 0, 0.02)
        elif isinstance(m, RMSNorm):
            if m.weight is not None:
                nn.init.ones_(m.weight)

    def forward(self, idx, n_loops=None, targets=None, **kw):
        T = idx.size(1)
        if self.rope_cos.size(0) < T:
            cos, sin = rope_cache(T, self.d // self.blocks[0].n_heads)
            self.rope_cos, self.rope_sin = cos.to(idx.device), sin.to(idx.device)
        x = self.tok(idx)
        for b in self.blocks:
            x, _ = b(x, self.rope_cos, self.rope_sin)
        return self.head(self.ln_f(x))


class FrontierLM(StandardLM):
    """Standard decoder backbone plus frontier components (all optional)."""

    def __init__(self, vocab: int, d_model: int, n_heads: int, n_layers: int, d_ff: int,
                 seq_len: int = 128, attn_gate: bool = False, value_residual: bool = False,
                 short_conv: bool = False, conv_k: int = 4, mtp: int = 0, mtp_weight: float = 0.3):
        nn.Module.__init__(self)
        self.cfg = dict(arch="frontier", vocab_size=vocab, d_model=d_model, n_heads=n_heads,
                        n_layers=n_layers, d_ff=d_ff, seq_len=seq_len, attn_gate=attn_gate,
                        value_residual=value_residual, short_conv=short_conv, conv_k=conv_k,
                        mtp=mtp, mtp_weight=mtp_weight)
        self.d = d_model
        self.tok = nn.Embedding(vocab, d_model)
        self.blocks = nn.ModuleList([
            Block(d_model, n_heads, d_ff, attn_gate=attn_gate, short_conv=short_conv,
                  conv_k=conv_k, value_residual=value_residual)
            for _ in range(n_layers)
        ])
        self.ln_f = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab, bias=False)
        self.head.weight = self.tok.weight
        self.mtp = int(mtp or 0)
        if self.mtp >= 2:
            self.mtp_norm = RMSNorm(d_model)
            self.mtp_proj = nn.Linear(d_model, d_model, bias=False)
        cos, sin = rope_cache(seq_len, d_model // n_heads)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init)
        s = 0.02 / math.sqrt(2.0 * n_layers)
        for b in self.blocks:
            nn.init.normal_(b.wo.weight, 0, s)
            nn.init.normal_(b.wd.weight, 0, s)
        self.aux_loss = torch.zeros(())
        self.last_aux = {}

    def forward(self, idx, n_loops=None, targets=None, **kw):
        T = idx.size(1)
        if self.rope_cos.size(0) < T:
            cos, sin = rope_cache(T, self.d // self.blocks[0].n_heads)
            self.rope_cos, self.rope_sin = cos.to(idx.device), sin.to(idx.device)
        x = self.tok(idx)
        v0 = None
        for i, b in enumerate(self.blocks):
            x, v_raw = b(x, self.rope_cos, self.rope_sin, v0=v0)
            if i == 0:
                v0 = v_raw.detach() if self.cfg["value_residual"] else None
                # keep gradient through v0 too? ResFormer stops gradient to v0 in some impls;
                # we keep the graph (no detach) for simplicity and full credit assignment.
                v0 = v_raw
        h = self.ln_f(x)
        logits = self.head(h)
        self.aux_loss = torch.zeros((), device=idx.device, dtype=torch.float32)
        self.last_aux = {}
        if targets is not None and self.mtp >= 2:
            # horizon-2: hidden at t predicts target[t+1] (token t+2 in the original stream)
            z = self.mtp_proj(self.mtp_norm(x[:, :-1]))
            logits2 = self.head(z)
            tgt2 = targets[:, 1:]
            mtp_loss = F.cross_entropy(logits2.float().reshape(-1, logits2.size(-1)),
                                       tgt2.reshape(-1))
            w = float(self.cfg.get("mtp_weight", 0.3))
            self.aux_loss = w * mtp_loss
            self.last_aux = {"mtp_loss": float(mtp_loss.detach()), "mtp_weight": w}
        return logits


class LoopV3LM(nn.Module):
    """Recurrent-depth transformer with per-loop FiLM conditioning and variable depth.

    Structure: prelude (1 block) -> shared core applied R times -> coda (1 block).
    Each loop l has:
      * FiLM modulation of the core's two RMSNorm outputs: h*(1+g_l)+b_l  (4*d params/loop)
      * additive loop embedding added to the residual state
      * learnable residual scale and input (x0) injection scalar
    Training samples R ~ Poisson(loop_mean) clipped to [min_loops, max_loops] per batch.
    At eval with n_loops=None the model uses `eval_loops` (default 6).

    max_loops=8, loop_mean=6.0 gives mean training depth ~6 (Poisson(6) clipped [2,8]).
    """

    def __init__(self, vocab: int, d_model: int, n_heads: int, n_loops: int, d_ff: int,
                 seq_len: int = 128, prelude: int = 1, coda: int = 1, loop_mean: float | None = None,
                 eval_loops: int | None = None, min_loops: int = 2, film: bool = True,
                 inject: bool = True, zero_init_core: bool = False):
        super().__init__()
        self.max_loops = int(n_loops)
        self.loop_mean = float(loop_mean if loop_mean is not None else n_loops)
        self.eval_loops = int(eval_loops if eval_loops is not None else min(n_loops, 6))
        self.min_loops = int(min_loops)
        self.loops = self.eval_loops
        self.cfg = dict(arch="loop_v3", vocab_size=vocab, d_model=d_model, n_heads=n_heads,
                        n_loops=n_loops, d_ff=d_ff, seq_len=seq_len, prelude=prelude, coda=coda,
                        loop_mean=self.loop_mean, eval_loops=self.eval_loops, min_loops=min_loops,
                        film=film, inject=inject, zero_init_core=zero_init_core, loop_v3=True)
        self.d, self.prelude_n, self.coda_n = d_model, prelude, coda
        self.use_film = film
        self.use_inject = inject
        self.tok = nn.Embedding(vocab, d_model)
        self.prelude = nn.ModuleList([Block(d_model, n_heads, d_ff) for _ in range(prelude)])
        self.core = Block(d_model, n_heads, d_ff)
        self.coda = nn.ModuleList([Block(d_model, n_heads, d_ff) for _ in range(coda)])
        # Replace core norms with affine-free norms + per-loop FiLM (if film) else keep affine.
        if self.use_film:
            self.core.ln1 = RMSNorm(d_model, elementwise_affine=False)
            self.core.ln2 = RMSNorm(d_model, elementwise_affine=False)
            self.film_g1 = nn.Parameter(torch.zeros(n_loops, d_model))
            self.film_b1 = nn.Parameter(torch.zeros(n_loops, d_model))
            self.film_g2 = nn.Parameter(torch.zeros(n_loops, d_model))
            self.film_b2 = nn.Parameter(torch.zeros(n_loops, d_model))
        else:
            self.film_g1 = self.film_b1 = self.film_g2 = self.film_b2 = None
        # Patch the core block forward to apply FiLM before attention / FFN.
        core = self.core

        def core_forward(x, cos, sin, loop_idx=None, adapter=None, v0=None):
            B, T, D = x.shape
            h = core.ln1(x)
            if self.film_g1 is not None and loop_idx is not None:
                li = min(int(loop_idx), self.max_loops - 1)
                h = h * (1.0 + self.film_g1[li]) + self.film_b1[li]
            q = core.qn(core.wq(h).view(B, T, core.n_heads, core.head_dim).transpose(1, 2))
            k = core.kn(core.wk(h).view(B, T, core.n_heads, core.head_dim).transpose(1, 2))
            v = core.wv(h).view(B, T, core.n_heads, core.head_dim).transpose(1, 2)
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            y = y.transpose(1, 2).contiguous().view(B, T, D)
            x = x + core.wo(y)
            h2 = core.ln2(x)
            if self.film_g2 is not None and loop_idx is not None:
                li = min(int(loop_idx), self.max_loops - 1)
                h2 = h2 * (1.0 + self.film_g2[li]) + self.film_b2[li]
            ff = core.wd(F.silu(core.wg(h2)) * core.wu(h2))
            return x + ff, None

        self.core_forward = core_forward
        self.loop_emb = nn.Parameter(torch.randn(n_loops, d_model) * 0.02)
        self.loop_scale = nn.Parameter(torch.ones(n_loops))
        self.inject = nn.Parameter(torch.zeros(n_loops))
        self.ln_f = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab, bias=False)
        self.head.weight = self.tok.weight
        cos, sin = rope_cache(seq_len, d_model // n_heads)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init)
        # residual output projections: small init; optionally zero-init the shared core
        s = 0.02 / math.sqrt(2.0 * (n_loops + prelude + coda))
        all_blocks = list(self.prelude) + [self.core] + list(self.coda)
        for b in all_blocks:
            nn.init.normal_(b.wo.weight, 0, s)
            nn.init.normal_(b.wd.weight, 0, s)
        if zero_init_core:
            nn.init.zeros_(self.core.wo.weight)
            nn.init.zeros_(self.core.wd.weight)
        self.aux_loss = torch.zeros(())

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0, 0.02)
        elif isinstance(m, RMSNorm):
            if m.weight is not None:
                nn.init.ones_(m.weight)

    def forward(self, idx, n_loops=None, targets=None, **kw):
        T = idx.size(1)
        if self.rope_cos.size(0) < T:
            cos, sin = rope_cache(T, self.d // self.prelude[0].n_heads if self.prelude_n else self.d // self.core.n_heads)
            self.rope_cos, self.rope_sin = cos.to(idx.device), sin.to(idx.device)
        x0 = self.tok(idx)
        x = x0
        for b in self.prelude:
            x, _ = b(x, self.rope_cos, self.rope_sin)
        if n_loops is None:
            if self.training:
                nl = int(np.clip(np.random.poisson(self.loop_mean), self.min_loops, self.max_loops))
            else:
                nl = self.eval_loops
        else:
            nl = int(n_loops)
        nl = max(1, min(nl, self.max_loops))
        for l in range(nl):
            x_in = x + self.loop_emb[l].to(x.dtype)
            out, _ = self.core_forward(x_in, self.rope_cos, self.rope_sin, loop_idx=l)
            delta = out - x_in
            if self.use_inject:
                x = x + self.loop_scale[l].to(x.dtype) * delta + self.inject[l].to(x.dtype) * x0
            else:
                x = x + self.loop_scale[l].to(x.dtype) * delta
        for b in self.coda:
            x, _ = b(x, self.rope_cos, self.rope_sin)
        return self.head(self.ln_f(x))


class FreezeSlices(nn.Module):
    """Progressive Internal Freeze: per-slice residual rank-r adapters on block outputs.

    All slices are real parameters of the model from step 0, but start frozen (requires_grad=False)
    and inactive. defrost(k) makes slice k trainable and active; previously defrosted slices stay
    active. At any phase the forward pass is exactly base + sum(active slice deltas), so active
    capacity grows monotonically. B is zero-initialised, so a fresh slice starts as identity.
    """

    def __init__(self, n_layers: int, d: int, n_slices: int = 8, rank: int = 48,
                 init_std: float = 0.01):
        super().__init__()
        self.n_layers, self.d, self.n_slices, self.rank = n_layers, d, n_slices, rank
        self.A = nn.ParameterList([
            nn.ParameterList([nn.Parameter(torch.randn(rank, d) * init_std) for _ in range(n_layers)])
            for _ in range(n_slices)])
        self.B = nn.ParameterList([
            nn.ParameterList([nn.Parameter(torch.zeros(d, rank)) for _ in range(n_layers)])
            for _ in range(n_slices)])
        self.active = [False] * n_slices
        self.freeze_all()

    def freeze_all(self):
        for p in self.parameters():
            p.requires_grad_(False)

    def params_per_slice(self) -> int:
        return self.n_layers * 2 * self.rank * self.d

    def defrost(self, k: int) -> int:
        k = int(k)
        if not (0 <= k < self.n_slices):
            raise IndexError(k)
        self.active[k] = True
        for p in list(self.A[k]) + list(self.B[k]):
            p.requires_grad_(True)
        return self.params_per_slice()

    def set_active(self, ks):
        ks = set(int(k) for k in ks)
        self.active = [k in ks for k in range(self.n_slices)]
        for k in range(self.n_slices):
            for p in list(self.A[k]) + list(self.B[k]):
                p.requires_grad_(k in ks)

    def active_params(self) -> int:
        return sum(self.params_per_slice() for k in range(self.n_slices) if self.active[k])

    def forward_layer(self, l: int, x: torch.Tensor) -> torch.Tensor:
        delta = None
        for k in range(self.n_slices):
            if not self.active[k]:
                continue
            A, B = self.A[k][l], self.B[k][l]
            d = F.linear(F.linear(x, A.to(x.dtype)), B.to(x.dtype))
            delta = d if delta is None else delta + d
        return x if delta is None else x + delta


class ProgressiveFrontierLM(FrontierLM):
    """Validated frontier decoder (value_residual + short_conv) + progressive Freeze slices."""

    def __init__(self, vocab: int, d_model: int, n_heads: int, n_layers: int, d_ff: int,
                 seq_len: int = 128, attn_gate: bool = False, value_residual: bool = True,
                 short_conv: bool = True, conv_k: int = 4, n_slices: int = 8, freeze_rank: int = 48,
                 freeze_init_std: float = 0.01):
        super().__init__(vocab=vocab, d_model=d_model, n_heads=n_heads, n_layers=n_layers, d_ff=d_ff,
                         seq_len=seq_len, attn_gate=attn_gate, value_residual=value_residual,
                         short_conv=short_conv, conv_k=conv_k, mtp=0)
        self.cfg.update(dict(arch="progressive", n_slices=int(n_slices), freeze_rank=int(freeze_rank),
                             freeze_init_std=float(freeze_init_std)))
        self.freeze = FreezeSlices(n_layers, d_model, n_slices=n_slices, rank=freeze_rank,
                                   init_std=freeze_init_std)

    def active_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def defrost(self, k: int) -> int:
        return self.freeze.defrost(k)

    def set_active_slices(self, ks):
        self.freeze.set_active(ks)

    def forward(self, idx, n_loops=None, targets=None, **kw):
        T = idx.size(1)
        if self.rope_cos.size(0) < T:
            cos, sin = rope_cache(T, self.d // self.blocks[0].n_heads)
            self.rope_cos, self.rope_sin = cos.to(idx.device), sin.to(idx.device)
        x = self.tok(idx)
        v0 = None
        for i, b in enumerate(self.blocks):
            x, v_raw = b(x, self.rope_cos, self.rope_sin, v0=v0)
            if i == 0:
                v0 = v_raw
            x = self.freeze.forward_layer(i, x)
        logits = self.head(self.ln_f(x))
        self.aux_loss = torch.zeros((), device=idx.device, dtype=torch.float32)
        self.last_aux = {}
        return logits


# ---------------------------------------------------------------- named configs
MODEL_SPECS = {
    "std_15m": dict(arch="standard", d_model=384, n_heads=6, n_layers=5, d_ff=1024),
    "loop_v3_15m": dict(arch="loop_v3", d_model=448, n_heads=7, n_loops=8, d_ff=1216,
                        prelude=1, coda=1, loop_mean=6.0, eval_loops=6, zero_init_core=False),
    # frontier single-component screens at base shape (params differ slightly; reported)
    "fr_gate": dict(arch="frontier", d_model=384, n_heads=6, n_layers=5, d_ff=1024, attn_gate=True),
    "fr_vres": dict(arch="frontier", d_model=384, n_heads=6, n_layers=5, d_ff=1024, value_residual=True),
    "fr_conv": dict(arch="frontier", d_model=384, n_heads=6, n_layers=5, d_ff=1024, short_conv=True),
    "fr_mtp": dict(arch="frontier", d_model=384, n_heads=6, n_layers=5, d_ff=1024, mtp=2),
    "fr_all": dict(arch="frontier", d_model=384, n_heads=6, n_layers=5, d_ff=1024,
                   attn_gate=True, value_residual=True, short_conv=True, mtp=2),
    # param-matched frontier (d_ff reduced to compensate gate + MTP + proj)
    "fr_pm": dict(arch="frontier", d_model=384, n_heads=6, n_layers=5, d_ff=864,
                  attn_gate=True, value_residual=True, short_conv=True, mtp=2),
    # combination of the two components that individually beat std on seed 0
    "fr_vc": dict(arch="frontier", d_model=384, n_heads=6, n_layers=5, d_ff=1024,
                  value_residual=True, short_conv=True),
    # Exp32: ~10.03M active base (4 layers, d=320, d_ff=816) + 8 x 122,880 = 983,040 freeze -> ~11.02M total
    "pf_11m": dict(arch="progressive", d_model=320, n_heads=5, n_layers=4, d_ff=816,
                   value_residual=True, short_conv=True, conv_k=4, n_slices=8, freeze_rank=48),
}


def build_model(spec_or_name, vocab: int = TOTAL_VOCAB, seq_len: int = 128, **overrides):
    if isinstance(spec_or_name, str):
        spec = dict(MODEL_SPECS[spec_or_name]); name = spec_or_name
    else:
        spec = dict(spec_or_name); name = spec.get("name", "custom")
    spec.update(overrides)
    arch = spec.pop("arch")
    spec["vocab_size"] = vocab; spec["seq_len"] = seq_len
    d = spec["d_model"]; h = spec["n_heads"]; ff = spec["d_ff"]
    if arch == "standard":
        m = StandardLM(vocab=vocab, d_model=d, n_heads=h, n_layers=spec["n_layers"], d_ff=ff, seq_len=seq_len)
    elif arch == "loop_v2":
        from anthracite_core_v2 import LoopedLM
        m = LoopedLM(vocab=vocab, d_model=d, n_heads=h, n_loops=spec["n_loops"], d_ff=ff,
                     seq_len=seq_len, arch="loop_v2", prelude=spec.get("prelude", 1),
                     coda=spec.get("coda", 1), lora_rank=spec.get("lora_rank", 16),
                     poisson_depth=spec.get("poisson_depth", False))
    elif arch == "loop_v3":
        m = LoopV3LM(vocab=vocab, d_model=d, n_heads=h, n_loops=spec["n_loops"], d_ff=ff,
                     seq_len=seq_len, prelude=spec.get("prelude", 1), coda=spec.get("coda", 1),
                     loop_mean=spec.get("loop_mean"), eval_loops=spec.get("eval_loops"),
                     min_loops=spec.get("min_loops", 2), film=spec.get("film", True),
                     inject=spec.get("inject", True), zero_init_core=spec.get("zero_init_core", False))
    elif arch == "frontier":
        m = FrontierLM(vocab=vocab, d_model=d, n_heads=h, n_layers=spec["n_layers"], d_ff=ff,
                       seq_len=seq_len, attn_gate=spec.get("attn_gate", False),
                       value_residual=spec.get("value_residual", False),
                       short_conv=spec.get("short_conv", False), conv_k=spec.get("conv_k", 4),
                       mtp=spec.get("mtp", 0), mtp_weight=spec.get("mtp_weight", 0.3))
    elif arch == "progressive":
        m = ProgressiveFrontierLM(vocab=vocab, d_model=d, n_heads=h, n_layers=spec["n_layers"],
                                  d_ff=ff, seq_len=seq_len, attn_gate=spec.get("attn_gate", False),
                                  value_residual=spec.get("value_residual", True),
                                  short_conv=spec.get("short_conv", True),
                                  conv_k=spec.get("conv_k", 4), n_slices=spec.get("n_slices", 8),
                                  freeze_rank=spec.get("freeze_rank", 48),
                                  freeze_init_std=spec.get("freeze_init_std", 0.01))
    else:
        raise ValueError(f"unknown arch {arch}")
    m.cfg["spec_name"] = name
    return m


def count_params(model) -> int:
    return sum(p.numel() for p in model.parameters())


# ---------------------------------------------------------------- ICL task (exact Exp16/Exp28 recipe)
def make_episode(rng, k, n_queries, query_mode="seen"):
    tokens = [ICL_MARK]
    qxs = []
    xs = rng.choice(NVAL, size=k, replace=False) if k > 0 else np.array([], dtype=int)
    ys = rng.permutation(NVAL)[:k] if k > 0 else np.array([], dtype=int)
    for x, y in zip(xs, ys):
        tokens.extend([ICL_VAL0 + int(x), ICL_VAL0 + int(y)])
    tokens.append(ICL_QUERY)
    for _ in range(n_queries):
        if k == 0:
            xq, yq = int(rng.integers(NVAL)), int(rng.integers(NVAL))
        elif query_mode == "seen":
            qi = int(rng.integers(0, k))
            xq, yq = int(xs[qi]), int(ys[qi])
        else:
            rem_x = np.setdiff1d(np.arange(NVAL), xs)
            rem_y = np.setdiff1d(np.arange(NVAL), ys)
            xq = int(rem_x[rng.integers(0, len(rem_x))])
            yq = int(rem_y[rng.integers(0, len(rem_y))])
        qxs.append(len(tokens))
        tokens.extend([ICL_VAL0 + xq, ICL_VAL0 + yq])
    return tokens, qxs


def make_icl_batch(rng, batch, seq_len, k_choices=(1, 2, 4, 8), n_queries=6, episodes_per_row=2):
    ids = np.zeros((batch, seq_len), dtype=np.int64)
    labels = np.full((batch, seq_len), -100, dtype=np.int64)
    for b in range(batch):
        pos = 0
        for _ in range(episodes_per_row):
            k = int(rng.choice(k_choices))
            ep, qxs = make_episode(rng, k, n_queries)
            if pos + len(ep) > seq_len:
                break
            ids[b, pos:pos + len(ep)] = ep
            for qi in qxs:
                labels[b, pos + qi] = ep[qi + 1]
            pos += len(ep)
    return ids, labels


def make_icl_eval_set(seed, k, n, seq_len, query_mode="seen"):
    rng = np.random.default_rng(seed)
    ids = np.zeros((n, seq_len), dtype=np.int64)
    qpos = np.zeros(n, dtype=np.int64)
    targets = np.zeros(n, dtype=np.int64)
    last_t = np.zeros(n, dtype=np.int64)
    valid = np.zeros(n, dtype=bool)
    for i in range(n):
        ep, qxs = make_episode(rng, k, 1, query_mode=query_mode)
        if len(ep) > seq_len:
            continue
        ids[i, :len(ep)] = ep
        qp = qxs[0]
        qpos[i] = qp
        targets[i] = ep[qp + 1] - ICL_VAL0
        last_t[i] = ep[1 + 2 * (k - 1) + 1] - ICL_VAL0 if k > 0 else targets[i]
        valid[i] = True
    keep = np.where(valid)[0]
    return ids[keep], qpos[keep], targets[keep], last_t[keep]


@torch.no_grad()
def eval_icl(model, device, seq_len=128, n=200, seed=123, n_loops=None):
    model.eval()
    out = {"random_chance": round(1.0 / NVAL, 4)}
    for k in [0, 1, 2, 4, 8]:
        ids_np, qpos, targets, last_t = make_icl_eval_set(seed + 100 + k, k, n, seq_len)
        ids = torch.from_numpy(ids_np).to(device)
        preds = []
        with torch.autocast(device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
            for i in range(0, len(ids), 100):
                logits = model(ids[i:i + 100], n_loops=n_loops)
                p = logits[torch.arange(logits.size(0), device=device),
                            torch.from_numpy(qpos[i:i + 100]).to(device)]
                preds.append(p.argmax(-1).cpu().numpy())
        pred = np.concatenate(preds)
        out[f"k{k}"] = {"acc": round(float((pred == (targets + ICL_VAL0)).mean()), 4),
                        "copy_last_acc": (round(float((last_t == targets).mean()), 4) if k > 0 else None),
                        "n": int(len(pred))}
    ids_np, qpos, targets, last_t = make_icl_eval_set(seed + 999, 8, n, seq_len, query_mode="unseen")
    ids = torch.from_numpy(ids_np).to(device)
    preds = []
    with torch.autocast(device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
        for i in range(0, len(ids), 100):
            logits = model(ids[i:i + 100], n_loops=n_loops)
            p = logits[torch.arange(logits.size(0), device=device),
                        torch.from_numpy(qpos[i:i + 100]).to(device)]
            preds.append(p.argmax(-1).cpu().numpy())
    pred = np.concatenate(preds)
    out["k8_unseen_query"] = {"acc": round(float((pred == (targets + ICL_VAL0)).mean()), 4),
                              "n": int(len(pred))}
    out["has_icl"] = bool(out["k8"]["acc"] >= 0.50 and out["k8_unseen_query"]["acc"] <= 0.10)
    model.train()
    return out


# ---------------------------------------------------------------- optimizers
def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5, eps: float = 1e-7,
                                dtype: torch.dtype | None = None) -> torch.Tensor:
    a, b, c = 3.4445, -4.7750, 2.0315
    if dtype is None:
        dtype = torch.float32
    X = G.to(dtype)
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + eps)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.float()


class AnthraOptV2(Optimizer):
    """Exp28 Ortho-Adam: Nesterov + Newton-Schulz on hidden 2-D matrices, AdamW elsewhere."""

    def __init__(self, ortho_params, adam_params, lr=0.02, adam_lr=3e-3, betas=(0.95, 0.95),
                 adam_betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01, adam_weight_decay=0.0,
                 nesterov=True, ns_steps=5, adam_lion_alpha=0.0, ns_fp16=True):
        groups = [
            {"params": list(ortho_params), "lr": lr, "kind": "ortho", "weight_decay": weight_decay, "betas": betas},
            {"params": list(adam_params), "lr": adam_lr, "kind": "adam", "weight_decay": adam_weight_decay, "betas": adam_betas},
        ]
        defaults = dict(eps=eps, nesterov=nesterov, ns_steps=ns_steps, adam_lion_alpha=adam_lion_alpha, ns_fp16=ns_fp16)
        super().__init__(groups, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, wd = group["lr"], group["weight_decay"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            if group["kind"] == "ortho":
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    st = self.state[p]
                    if len(st) == 0:
                        st["buf"] = torch.zeros_like(p)
                    buf = st["buf"]
                    buf.mul_(beta1).add_(g)
                    u = g.add(buf, alpha=beta1) if group.get("nesterov", True) else buf
                    ns_dt = torch.float16 if (group.get("ns_fp16", True) and p.is_cuda) else torch.float32
                    o = zeropower_via_newtonschulz5(u, steps=group.get("ns_steps", 5), dtype=ns_dt)
                    scale = math.sqrt(max(1.0, p.size(0) / p.size(1)))
                    if wd > 0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(o.to(p.dtype), alpha=-lr * scale)
            else:
                alpha = group.get("adam_lion_alpha", 0.0)
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    if g.is_sparse:
                        raise RuntimeError("sparse grad not supported")
                    st = self.state[p]
                    if len(st) == 0:
                        st["step"] = 0
                        st["m"] = torch.zeros_like(p)
                        st["v"] = torch.zeros_like(p)
                    st["step"] += 1
                    t = st["step"]
                    m, v = st["m"], st["v"]
                    m.mul_(beta1).add_(g, alpha=1.0 - beta1)
                    v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
                    m_hat = m / (1.0 - beta1 ** t)
                    v_hat = v / (1.0 - beta2 ** t)
                    upd = m_hat / (v_hat.sqrt() + eps)
                    if alpha > 0:
                        upd = alpha * m_hat.sign() + (1.0 - alpha) * upd
                    if wd > 0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(upd, alpha=-lr)
        return loss

    @classmethod
    def for_model(cls, model, lr=0.02, adam_lr=3e-3, weight_decay=0.01, adam_weight_decay=0.0, **kw):
        ortho, adam = [], []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            low = name.lower()
            is_emb = ("tok" in low) or ("head" in low) or ("emb" in low)
            if p.ndim == 2 and not is_emb:
                ortho.append(p)
            else:
                adam.append(p)
        return cls(ortho, adam, lr=lr, adam_lr=adam_lr, weight_decay=weight_decay,
                   adam_weight_decay=adam_weight_decay, **kw)


class AnthraOptV3(Optimizer):
    """Ortho-Adam with three parameter groups.

    ortho: hidden 2-D matrices (Muon/Nesterov + NS orthogonalisation, decoupled WD)
    emb  : token embedding / tied LM head (AdamW, separate emb_lr, optional emb_wd)
    small: norms, biases, FiLM/loop tables, depthwise conv weights, scalars (AdamW small_lr)

    Compared to V2, this lets embeddings learn faster than the Muon matrices while keeping
    norm/loop parameters stable, and isolates non-orthogonalisable 2-D tables (FiLM/loop).
    """

    def __init__(self, ortho_params, emb_params, small_params, lr=0.02, emb_lr=0.012, small_lr=0.006,
                 betas=(0.95, 0.95), adam_betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01,
                 emb_weight_decay=0.0, small_weight_decay=0.0, nesterov=True, ns_steps=5, ns_fp16=True):
        groups = [
            {"params": list(ortho_params), "lr": lr, "kind": "ortho", "weight_decay": weight_decay, "betas": betas},
            {"params": list(emb_params), "lr": emb_lr, "kind": "adam", "weight_decay": emb_weight_decay, "betas": adam_betas},
            {"params": list(small_params), "lr": small_lr, "kind": "adam", "weight_decay": small_weight_decay, "betas": adam_betas},
        ]
        defaults = dict(eps=eps, nesterov=nesterov, ns_steps=ns_steps, ns_fp16=ns_fp16, adam_lion_alpha=0.0)
        super().__init__(groups, defaults)

    step = AnthraOptV2.step

    @classmethod
    def for_model(cls, model, lr=0.02, emb_lr=0.012, small_lr=0.006, weight_decay=0.01,
                  emb_weight_decay=0.0, small_weight_decay=0.0, **kw):
        ortho, emb, small = [], [], []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            low = name.lower()
            is_emb = ("tok" in low) or ("head" in low) or ("emb" in low and "film" not in low and "loop" not in low)
            is_table = any(k in low for k in ("film", "loop_emb", "loop_scale", "inject", "v_lambda", "gate.bias"))
            if p.ndim == 2 and not is_emb and not is_table:
                ortho.append(p)
            elif is_emb and p.ndim == 2:
                emb.append(p)
            else:
                small.append(p)
        return cls(ortho, emb, small, lr=lr, emb_lr=emb_lr, small_lr=small_lr,
                   weight_decay=weight_decay, emb_weight_decay=emb_weight_decay,
                   small_weight_decay=small_weight_decay, **kw)


def make_optimizer(name: str, model, lr: float, weight_decay: float = 0.1, **kw):
    """Factory returning (optimizer, base_lrs, config_dict)."""
    name = name.lower()
    if name == "adamw":
        betas = kw.get("betas", (0.9, 0.95))
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, betas=betas)
        return opt, [lr], {"name": "adamw", "lr": lr, "weight_decay": weight_decay, "betas": tuple(betas)}
    if name in ("anthraopt_v2", "v2", "ortho_adam"):
        adam_lr = kw.get("adam_lr", lr)
        opt = AnthraOptV2.for_model(model, lr=lr, adam_lr=adam_lr, weight_decay=kw.get("muon_wd", 0.01),
                                    adam_weight_decay=kw.get("adam_wd", 0.0),
                                    betas=kw.get("muon_betas", (0.95, 0.95)),
                                    adam_betas=kw.get("adam_betas", (0.9, 0.95)),
                                    nesterov=kw.get("nesterov", True), ns_steps=kw.get("ns_steps", 5),
                                    ns_fp16=kw.get("ns_fp16", True),
                                    adam_lion_alpha=kw.get("adam_lion_alpha", 0.0))
        return opt, [g["lr"] for g in opt.param_groups], {
            "name": "anthraopt_v2", "lr": lr, "adam_lr": adam_lr,
            "muon_wd": kw.get("muon_wd", 0.01), "ns_steps": kw.get("ns_steps", 5)}
    if name in ("anthraopt_v3", "v3", "ortho_adam_v3"):
        emb_lr = kw.get("emb_lr", kw.get("adam_lr", 0.012))
        small_lr = kw.get("small_lr", kw.get("adam_lr", 0.006))
        opt = AnthraOptV3.for_model(model, lr=lr, emb_lr=emb_lr, small_lr=small_lr,
                                    weight_decay=kw.get("muon_wd", 0.01),
                                    emb_weight_decay=kw.get("emb_wd", 0.0),
                                    small_weight_decay=kw.get("small_wd", 0.0),
                                    betas=kw.get("muon_betas", (0.95, 0.95)),
                                    adam_betas=kw.get("adam_betas", (0.9, 0.95)),
                                    nesterov=kw.get("nesterov", True), ns_steps=kw.get("ns_steps", 5),
                                    ns_fp16=kw.get("ns_fp16", True))
        return opt, [g["lr"] for g in opt.param_groups], {
            "name": "anthraopt_v3", "lr": lr, "emb_lr": emb_lr, "small_lr": small_lr,
            "muon_wd": kw.get("muon_wd", 0.01), "ns_steps": kw.get("ns_steps", 5)}
    raise ValueError(f"unknown optimizer {name}")


def get_lr(step: int, total: int, warmup: int, lr: float, min_frac: float = 0.05) -> float:
    if step < warmup:
        return lr * max(1, step) / max(1, warmup)
    t = min(1.0, max(0.0, (step - warmup) / max(1, total - warmup)))
    return lr * (min_frac + 0.5 * (1.0 - min_frac) * (1.0 + math.cos(math.pi * t)))


def set_optimizer_lr(opt, base_lrs, mult: float):
    for g, b in zip(opt.param_groups, base_lrs):
        g["lr"] = b * mult
