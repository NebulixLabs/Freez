"""Exp35: Knowledge-Freeze (KB) extension for the trained pf_11m model.

Adds ~1M EXTRA frozen parameters to the already-trained Exp34 soup_12 checkpoint
(11,017,156 params) WITHOUT touching the original weights:

  FreezeKBSlices: 8 topic slices of per-layer rank-r residual adapters
                  (r = [49,49,49,49,49,49,49,48] -> 1,000,960 params)
                  Slice 0..6 = science, india, geography, history, maths, safety, general
                  Slice 7    = reserve (empty, zero delta, for future data)
  Every slice starts frozen (requires_grad=False), inactive, B zero-init (exact identity).
  defrost(k) activates slice k and unfreezes ONLY its params for training on its
  routed domain corpus. freeze_slice(k) keeps it active but freezes it again.

  KBRouter: linear router over mean-pooled frozen token embeddings; predicts the
            domain slice from the query text so the model routes itself.

  defrost_and_train(...): the automatic defrost -> train -> re-freeze cycle.
"""
from __future__ import annotations

import copy
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp32_core import ProgressiveFrontierLM, rope_cache, EOS, PAD

KB_DOMAINS = ["science", "india", "geography", "history", "maths", "safety", "general"]
KB_RESERVE = "reserve"
KB_SLICE_NAMES = KB_DOMAINS + [KB_RESERVE]
# 7 * 49 + 48 = 391 rank units; per rank unit = 2 * d * n_layers = 2560 params
# -> 7 * 125,440 + 122,880 = 1,000,960 params (~1.0M)
KB_RANKS = [49, 49, 49, 49, 49, 49, 49, 48]


class FreezeKBSlices(nn.Module):
    def __init__(self, n_layers: int, d: int, ranks=KB_RANKS, init_std: float = 0.01):
        super().__init__()
        self.n_layers, self.d, self.ranks = n_layers, d, list(map(int, ranks))
        self.n_slices = len(self.ranks)
        self.A = nn.ParameterList([
            nn.ParameterList([nn.Parameter(torch.randn(r, d) * init_std) for _ in range(n_layers)])
            for r in self.ranks])
        self.B = nn.ParameterList([
            nn.ParameterList([nn.Parameter(torch.zeros(d, r)) for _ in range(n_layers)])
            for r in self.ranks])
        self.active = [False] * self.n_slices
        self.trained = [False] * self.n_slices
        for p in self.parameters():
            p.requires_grad_(False)

    def params_per_slice(self, k: int) -> int:
        return self.n_layers * 2 * self.ranks[int(k)] * self.d

    def total_params(self) -> int:
        return sum(self.params_per_slice(k) for k in range(self.n_slices))

    def active_params(self) -> int:
        return sum(self.params_per_slice(k) for k in range(self.n_slices) if self.active[k])

    def freeze_params(self):
        for p in self.parameters():
            p.requires_grad_(False)

    def defrost(self, k: int) -> int:
        k = int(k)
        if not (0 <= k < self.n_slices):
            raise IndexError(k)
        self.active[k] = True
        for p in list(self.A[k]) + list(self.B[k]):
            p.requires_grad_(True)
        return self.params_per_slice(k)

    def freeze_slice(self, k: int):
        """Keep the slice active in the forward pass but stop gradient/optimizer updates."""
        k = int(k)
        for p in list(self.A[k]) + list(self.B[k]):
            p.requires_grad_(False)

    def deactivate(self, k: int):
        k = int(k)
        self.active[k] = False
        self.freeze_slice(k)

    def set_active(self, ks):
        ks = set(int(k) for k in ks)
        for k in range(self.n_slices):
            self.active[k] = k in ks
        self.freeze_params()

    def delta_norm(self, k: int) -> float:
        k = int(k)
        return float(sum(float(p.detach().float().pow(2).sum()) for p in list(self.B[k])) ** 0.5)

    def forward_layer(self, l: int, x: torch.Tensor) -> torch.Tensor:
        delta = None
        for k in range(self.n_slices):
            if not self.active[k]:
                continue
            A, B = self.A[k][l], self.B[k][l]
            dlt = F.linear(F.linear(x, A.to(x.dtype)), B.to(x.dtype))
            delta = dlt if delta is None else delta + dlt
        return x if delta is None else x + delta


class KBProgressiveLM(ProgressiveFrontierLM):
    """pf_11m backbone + original 8 FreezeSlices + new 8 knowledge-freeze slices."""

    def __init__(self, vocab: int, d_model: int, n_heads: int, n_layers: int, d_ff: int,
                 seq_len: int = 128, attn_gate: bool = False, value_residual: bool = True,
                 short_conv: bool = True, conv_k: int = 4, n_slices: int = 8, freeze_rank: int = 48,
                 freeze_init_std: float = 0.01, kb_ranks=KB_RANKS):
        super().__init__(vocab=vocab, d_model=d_model, n_heads=n_heads, n_layers=n_layers,
                         d_ff=d_ff, seq_len=seq_len, attn_gate=attn_gate,
                         value_residual=value_residual, short_conv=short_conv, conv_k=conv_k,
                         n_slices=n_slices, freeze_rank=freeze_rank,
                         freeze_init_std=freeze_init_std)
        self.freeze_kb = FreezeKBSlices(n_layers, d_model, ranks=kb_ranks)
        self.cfg.update(arch="progressive_kb", kb_ranks=list(map(int, kb_ranks)),
                        kb_slices=len(self.freeze_kb.ranks), kb_domains=KB_SLICE_NAMES)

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
            x = self.freeze_kb.forward_layer(i, x)
        logits = self.head(self.ln_f(x))
        self.aux_loss = torch.zeros((), device=idx.device, dtype=torch.float32)
        self.last_aux = {}
        return logits

    def kb_active_slice_ids(self):
        return [k for k, a in enumerate(self.freeze_kb.active) if a]


def load_base_model(ckpt_path, device="cpu"):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    m = KBProgressiveLM(vocab=cfg["vocab_size"], d_model=cfg["d_model"], n_heads=cfg["n_heads"],
                        n_layers=cfg["n_layers"], d_ff=cfg["d_ff"], seq_len=cfg.get("seq_len", 128),
                        attn_gate=cfg.get("attn_gate", False),
                        value_residual=cfg.get("value_residual", True),
                        short_conv=cfg.get("short_conv", True), conv_k=cfg.get("conv_k", 4),
                        n_slices=cfg.get("n_slices", 8), freeze_rank=cfg.get("freeze_rank", 48),
                        freeze_init_std=cfg.get("freeze_init_std", 0.01))
    sd = ck["state_dict"]
    missing, unexpected = m.load_state_dict(sd, strict=False)
    m.set_active_slices(list(range(m.freeze.n_slices)))
    m.to(device)
    info = {"base_state_keys": len(sd), "missing_keys": list(missing),
            "unexpected_keys": list(unexpected),
            "base_params": sum(p.numel() for p in m.parameters()) - m.freeze_kb.total_params(),
            "kb_params": m.freeze_kb.total_params(),
            "kb_ranks": m.freeze_kb.ranks,
            "total_params": sum(p.numel() for p in m.parameters())}
    return m, cfg, ck, info


def save_kb_checkpoint(path, model, extra=None, trained=None, active=None):
    ck = {"state_dict": model.state_dict(), "cfg": model.cfg,
          "kb_trained": list(model.freeze_kb.trained) if trained is None else list(trained),
          "kb_active": [i for i, a in enumerate(model.freeze_kb.active) if a] if active is None else list(active),
          "base_ckpt": "soup_12.pt"}
    if extra:
        ck.update(extra)
    tmp = path + ".tmp"
    torch.save(ck, tmp)
    os.replace(tmp, path)


# ------------------------------------------------------------------ router
class KBEmbeddingRouter(nn.Module):
    """Self-router: mean-pooled frozen token embeddings -> linear topic logits."""

    def __init__(self, d: int, n_classes: int):
        super().__init__()
        self.d, self.n_classes = d, n_classes
        self.cls = nn.Linear(d, n_classes)

    @torch.no_grad()
    def features(self, ids: torch.Tensor, emb_weight: torch.Tensor, mask: torch.Tensor):
        e = F.embedding(ids, emb_weight)
        m = mask.float().unsqueeze(-1)
        return (e * m).sum(1) / m.sum(1).clamp_min(1.0)

    def forward(self, feats):
        return self.cls(feats)


def train_router(model, router, samples, steps=300, lr=5e-3, batch=256, seed=0):
    """samples: list of (ids_list, label). Trains linear router over frozen embeddings."""
    rng = np.random.default_rng(seed)
    emb = model.tok.weight.detach()
    lens = np.array([len(s[0]) for s in samples])
    labels = np.array([s[1] for s in samples])
    order = rng.permutation(len(samples))
    opt = torch.optim.AdamW(router.parameters(), lr=lr, weight_decay=1e-4)
    for step in range(steps):
        idx = order[(step * batch) % len(samples): (step * batch) % len(samples) + batch]
        if len(idx) < 4:
            idx = order[:batch]
        L = int(lens[idx].max())
        ids = torch.zeros((len(idx), L), dtype=torch.long)
        mask = torch.zeros((len(idx), L), dtype=torch.bool)
        for j, ii in enumerate(idx):
            seq = samples[int(ii)][0]
            ids[j, :len(seq)] = torch.tensor(seq, dtype=torch.long)
            mask[j, :len(seq)] = True
        with torch.no_grad():
            feats = router.features(ids, emb, mask)
        logits = router(feats)
        loss = F.cross_entropy(logits, torch.tensor(labels[idx], dtype=torch.long))
        opt.zero_grad(); loss.backward(); opt.step()
    router.eval()
    return router


@torch.no_grad()
def route_query(model, router, tok, text, device="cpu"):
    ids = tok.encode(text, add_special_tokens=False).ids
    if not ids:
        ids = [EOS]
    ids_t = torch.tensor([ids], dtype=torch.long, device=device)
    mask = torch.ones_like(ids_t, dtype=torch.bool)
    feats = router.features(ids_t, model.tok.weight, mask)
    probs = F.softmax(router(feats), dim=-1)[0].cpu().numpy()
    k = int(probs.argmax())
    return k, probs


# ------------------------------------------------------------------ defrost + train cycle
def _load_ids(path):
    return np.fromfile(path, dtype=np.uint16)


def eval_nll(model, ids, steps=24, batch=16, seq=128, seed=777, device="cpu"):
    """Held-out LM NLL over fixed windows of a token array."""
    model.eval()
    rng = np.random.default_rng(seed)
    if len(ids) < seq + 2:
        return float("nan")
    starts = rng.integers(0, len(ids) - seq - 1, size=steps * batch)
    tot, n = 0.0, 0
    with torch.no_grad():
        for s in range(steps):
            st = starts[s * batch:(s + 1) * batch]
            x = torch.stack([torch.from_numpy(ids[int(i):int(i) + seq].astype(np.int64)) for i in st]).to(device)
            y = torch.stack([torch.from_numpy(ids[int(i) + 1:int(i) + seq + 1].astype(np.int64)) for i in st]).to(device)
            logits = model(x)
            loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum")
            tot += float(loss.item()); n += y.numel()
    model.train()
    return tot / max(1, n)


def defrost_and_train(model, k, ids, steps=200, batch=16, seq=128, lr=3e-4, wd=0.0,
                      val_ids=None, seed=0, log_every=25, device="cpu", time_budget_s=None,
                      min_lr_frac=0.1, max_eval_steps=16):
    """Defrost ONLY slice k of the KB freeze, train it on its routed domain corpus, re-freeze.

    All base parameters and all other KB slices stay frozen (requires_grad=False).
    Returns a stats dict (includes held-out domain NLL before/after).
    """
    k = int(k)
    rng = np.random.default_rng(seed)
    model.to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    model.freeze_kb.defrost(k)  # active=True + requires_grad=True for slice k ONLY
    params = list(model.freeze_kb.A[k]) + list(model.freeze_kb.B[k])
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd, betas=(0.9, 0.95))
    before = eval_nll(model, val_ids if val_ids is not None else ids, steps=max_eval_steps,
                      batch=batch, seq=seq, seed=seed + 999, device=device) if val_ids is not None else None
    model.train()
    t0 = time.time()
    tokens = 0
    hist = []
    running = 0.0
    n_run = 0
    done_steps = 0
    for step in range(1, steps + 1):
        if time_budget_s and (time.time() - t0) >= time_budget_s:
            break
        st = rng.integers(0, max(1, len(ids) - seq - 1), size=batch)
        x = torch.stack([torch.from_numpy(ids[int(i):int(i) + seq].astype(np.int64)) for i in st]).to(device)
        y = torch.stack([torch.from_numpy(ids[int(i) + 1:int(i) + seq + 1].astype(np.int64)) for i in st]).to(device)
        # cosine LR with warmup over first 5% steps
        warm = max(1, int(0.05 * steps))
        if step <= warm:
            mult = step / warm
        else:
            prog = (step - warm) / max(1, steps - warm)
            mult = min_lr_frac + (1 - min_lr_frac) * 0.5 * (1 + np.cos(np.pi * prog))
        for g in opt.param_groups:
            g["lr"] = lr * mult
        logits = model(x)
        loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        done_steps = step
        tokens += batch * seq
        running += float(loss.item()); n_run += 1
        if step % log_every == 0 or step == steps:
            hist.append({"step": step, "loss": round(running / max(1, n_run), 5),
                         "tokens": tokens, "elapsed_s": round(time.time() - t0, 1)})
            print(f"[kb-defrost] slice={k} step={step}/{steps} loss={running/max(1,n_run):.4f} "
                  f"tok={tokens} elapsed={time.time()-t0:.0f}s", flush=True)
            running, n_run = 0.0, 0
    after = eval_nll(model, val_ids if val_ids is not None else ids, steps=max_eval_steps,
                     batch=batch, seq=seq, seed=seed + 999, device=device)
    model.freeze_kb.freeze_slice(k)  # keep active, stop gradients
    model.freeze_kb.trained[k] = True
    model.eval()
    return {"slice": k, "domain": KB_SLICE_NAMES[k] if k < len(KB_SLICE_NAMES) else str(k),
            "steps_done": done_steps, "tokens": tokens, "elapsed_s": round(time.time() - t0, 1),
            "tokens_per_s": round(tokens / max(1e-9, time.time() - t0), 1),
            "val_nll_before": None if before is None else round(before, 5),
            "val_nll_after": round(after, 5),
            "params_in_slice": model.freeze_kb.params_per_slice(k), "history": hist,
            "lr": lr, "batch": batch, "seq": seq}
