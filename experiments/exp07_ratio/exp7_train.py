"""Exp6 training: causal LM training for Anthracite v3 and the standard baseline.

Examples:
  python exp6_train.py --data ./data_synth --config v3_tiny --tokens 500000 \
      --batch 2 --seq 128 --eval-every 50 --out ./runs/smoke
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from exp7_core import build_model, param_breakdown


def load_splits(data_dir):
    with open(os.path.join(data_dir, "splits.json"), encoding="utf-8") as f:
        return json.load(f)


def get_lr(step, total_steps, warmup, base_lr, min_frac=0.1):
    if step < warmup:
        return base_lr * (step + 1) / max(1, warmup)
    t = (step - warmup) / max(1, total_steps - warmup)
    t = min(1.0, max(0.0, t))
    return base_lr * (min_frac + (1.0 - min_frac) * 0.5 * (1.0 + math.cos(math.pi * t)))


def make_optimizer(model, lr, wd):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2 and "emb" not in name:
            decay.append(p)
        else:
            no_decay.append(p)
    return torch.optim.AdamW([
        {"params": decay, "weight_decay": wd},
        {"params": no_decay, "weight_decay": 0.0},
    ], lr=lr, betas=(0.9, 0.95), eps=1e-8)


class WindowSampler:
    def __init__(self, tokens, start, n_tokens, seq, batch, seed=0):
        self.tokens = tokens
        self.start = int(start)
        self.n_tokens = int(n_tokens)
        self.seq = int(seq)
        self.batch_size = int(batch)
        self.n_windows = max(1, self.n_tokens // self.seq)
        self.rng = np.random.default_rng(seed)
        self.order = self.rng.permutation(self.n_windows)
        self.ptr = 0

    def _next_windows(self, n):
        out = []
        while len(out) < n:
            if self.ptr >= len(self.order):
                self.order = self.rng.permutation(self.n_windows)
                self.ptr = 0
            take = min(n - len(out), len(self.order) - self.ptr)
            out.extend(self.order[self.ptr:self.ptr + take].tolist())
            self.ptr += take
        return out

    def next_batch(self):
        ws = self._next_windows(self.batch_size)
        idx = np.empty((len(ws), self.seq), dtype=np.int64)
        for j, w in enumerate(ws):
            off = self.start + w * self.seq
            idx[j] = self.tokens[off:off + self.seq]
        return torch.from_numpy(idx)

    def state_dict(self):
        return {"ptr": self.ptr, "order": self.order, "rng": self.rng.bit_generator.state}

    def load_state_dict(self, st):
        self.ptr = st["ptr"]
        self.order = st["order"]
        self.rng.bit_generator.state = st["rng"]


@torch.no_grad()
def evaluate(model, tokens, split, seq, n_windows, batch, device, amp):
    model.eval()
    start = split["start"]
    n_tok = split["tokens"]
    n_windows = min(n_windows, max(1, n_tok // seq))
    idx = np.empty((min(batch, n_windows), seq), dtype=np.int64)
    total_loss = 0.0
    total_tok = 0
    for w0 in range(0, n_windows, batch):
        wb = min(batch, n_windows - w0)
        for j in range(wb):
            off = start + (w0 + j) * seq
            idx[j] = tokens[off:off + seq]
        x = torch.from_numpy(idx[:wb]).to(device)
        y = x[:, 1:].contiguous()
        x = x[:, :-1].contiguous()
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                   y.reshape(-1), reduction="sum")
        total_loss += float(loss.item())
        total_tok += y.numel()
    model.train()
    nll = total_loss / max(1, total_tok)
    return {"nll": nll, "ppl": math.exp(min(20.0, nll)), "tokens": total_tok}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--config", default="v3_tiny")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokens", type=int, default=None, help="training token budget")
    ap.add_argument("--steps", type=int, default=None, help="override step count")
    ap.add_argument("--seq", type=int, default=None, help="training sequence length")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--min-lr-frac", type=float, default=0.1)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--eval-windows", type=int, default=64)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", default=None)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"

    meta = load_splits(args.data)
    tokens = np.memmap(os.path.join(args.data, "tokens.bin"), dtype=np.uint16, mode="r")
    seq = args.seq or min(meta.get("seq_len", 1024), 1024)
    model = build_model(args.config).to(device)
    seq = min(seq, model.cfg["seq_len"])
    pb = param_breakdown(model)
    print(f"[train] config={args.config} params={pb['total']:,} device={device} "
          f"seq={seq} amp={amp}", flush=True)
    with open(os.path.join(args.out, "run_meta.json"), "w", encoding="utf-8") as f:
        json.dump({"config": args.config, "params": pb, "seq": seq,
                   "batch": args.batch, "grad_accum": args.grad_accum,
                   "tokens_per_step": args.batch * seq * args.grad_accum,
                   "data": args.data, "args": vars(args)}, f, indent=1)

    if args.tokens is None:
        # default: 20 tokens/param, capped by train split
        args.tokens = min(meta["splits"]["train"]["tokens"], 20 * pb["total"])
    steps = args.steps or max(1, args.tokens // (args.batch * seq * args.grad_accum))
    tokens_per_step = args.batch * seq * args.grad_accum
    total_tokens = steps * tokens_per_step
    print(f"[train] steps={steps} tokens/step={tokens_per_step:,} "
          f"total_tokens={total_tokens:,}", flush=True)

    sampler = WindowSampler(tokens, meta["splits"]["train"]["start"],
                            meta["splits"]["train"]["tokens"], seq, args.batch,
                            seed=args.seed)
    opt = make_optimizer(model, args.lr, args.wd)
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    start_step = 0
    if args.resume and os.path.exists(args.resume):
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state_dict"])
        if "optimizer" in ck:
            opt.load_state_dict(ck["optimizer"])
        if "sampler" in ck:
            sampler.load_state_dict(ck["sampler"])
        start_step = int(ck.get("step", 0))
        print(f"[train] resumed from {args.resume} at step {start_step}", flush=True)

    log_path = os.path.join(args.out, "train_log.jsonl")
    t0 = time.time()
    run_tokens = 0
    model.train()
    for step in range(start_step, steps):
        lr = get_lr(step, steps, args.warmup, args.lr, args.min_lr_frac)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        micro_loss = 0.0
        for _ in range(args.grad_accum):
            x = sampler.next_batch().to(device)
            y = x[:, 1:].contiguous()
            x = x[:, :-1].contiguous()
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                logits = model(x)
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                       y.reshape(-1))
            scaler.scale(loss / args.grad_accum).backward()
            micro_loss += float(loss.item()) / args.grad_accum
        if args.clip > 0:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        scaler.step(opt)
        scaler.update()
        run_tokens += tokens_per_step

        if (step + 1) % args.log_every == 0 or step == 0:
            el = time.time() - t0
            rec = {"step": step + 1, "lr": lr, "train_nll": micro_loss,
                   "tokens": run_tokens, "tok_s": run_tokens / max(1e-9, el),
                   "elapsed_s": round(el, 1)}
            print(f"[train] step {step+1}/{steps} lr {lr:.2e} loss {micro_loss:.4f} "
                  f"tok/s {rec['tok_s']:,.0f} elapsed {el:.0f}s", flush=True)
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")

        if (step + 1) % args.eval_every == 0 or (step + 1) == steps:
            ev = evaluate(model, tokens, meta["splits"]["val"], seq, args.eval_windows,
                          args.batch, device, amp)
            print(f"[train] eval step {step+1} val_nll {ev['nll']:.4f} "
                  f"val_ppl {ev['ppl']:.3f}", flush=True)
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"step": step + 1, "val": ev}) + "\n")
            ck = {"config": model.cfg, "state_dict": model.state_dict(),
                  "optimizer": opt.state_dict(), "sampler": sampler.state_dict(),
                  "step": step + 1, "tokens_seen": run_tokens,
                  "val": ev, "param_breakdown": pb, "args": vars(args)}
            torch.save(ck, os.path.join(args.out, "ckpt_last.pt"))
            if (step + 1) % args.save_every == 0:
                torch.save(ck, os.path.join(args.out, f"ckpt_{step+1}.pt"))

    ev = evaluate(model, tokens, meta["splits"]["val"], seq, args.eval_windows,
                  args.batch, device, amp)
    ck = {"config": model.cfg, "state_dict": model.state_dict(),
          "optimizer": opt.state_dict(), "sampler": sampler.state_dict(),
          "step": steps, "tokens_seen": run_tokens,
          "val": ev, "param_breakdown": pb, "args": vars(args)}
    torch.save(ck, os.path.join(args.out, "final.pt"))
    summary = {"config": args.config, "params": pb, "steps": steps,
               "tokens_seen": run_tokens, "final_val": ev,
               "seq_used": seq, "tokens_per_step": tokens_per_step,
               "elapsed_s": round(time.time() - t0, 1), "args": vars(args)}
    with open(os.path.join(args.out, "train_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    print(f"[train] done: {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
