"""Train AGI-2 v2 ablation configs on FineWeb-Edu."""
import argparse, json, math, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agi2v2_core import build_agi2v2


def get_lr(step, total, warmup, lr, min_lr_frac=0.05):
    if step < warmup:
        return lr * max(1, step) / max(1, warmup)
    t = min(1.0, max(0.0, (step - warmup) / max(1, total - warmup)))
    return lr * (min_lr_frac + 0.5 * (1.0 - min_lr_frac) * (1.0 + math.cos(math.pi * t)))


class WindowSampler:
    def __init__(self, tokens, start, n_tokens, seq, batch, seed=0):
        self.tokens = tokens
        self.start = int(start)
        self.n_tok = int(n_tokens)
        self.seq = int(seq)
        self.batch = int(batch)
        self.rng = np.random.default_rng(seed)

    def next_batch(self):
        max_start = max(1, self.n_tok - self.seq - 1)
        offs = self.rng.integers(0, max_start, size=self.batch)
        idx = np.empty((self.batch, self.seq + 1), dtype=np.int64)
        for i, off in enumerate(offs):
            idx[i] = self.tokens[self.start + off: self.start + off + self.seq + 1]
        return torch.from_numpy(idx)


@torch.no_grad()
def evaluate(model, tokens, meta, seq, device, n_windows=256):
    model.eval()
    sp = meta["splits"]["val"]
    total_loss, total_tok = 0.0, 0
    for w in range(min(n_windows, sp["tokens"] // seq)):
        pos = sp["start"] + w * seq
        ids = torch.from_numpy(np.asarray(tokens[pos:pos + seq + 1], dtype=np.int64)).unsqueeze(0).to(device)
        x, y = ids[:, :-1], ids[:, 1:]
        with torch.autocast(device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
            logits, _ = model(x, force_loops=model.n_loops)
        loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum")
        total_loss += loss.item()
        total_tok += y.numel()
    model.train()
    nll = total_loss / max(1, total_tok)
    return {"nll": round(nll, 4), "ppl": round(math.exp(min(nll, 15.0)), 3), "tokens": total_tok}


@torch.no_grad()
def test_thinkgate(model, tokens, meta, seq, device, n_windows=100):
    """Test if ThinkGate is adaptive: measure loops on easy vs hard text."""
    if not model.use_think_gate:
        return {"adaptive": False, "reason": "think_gate disabled"}
    
    model.eval()
    sp = meta["splits"]["val"]
    
    easy_loops, hard_loops = [], []
    easy_gates, hard_gates = [], []
    
    for w in range(min(n_windows, sp["tokens"] // seq)):
        pos = sp["start"] + w * seq
        ids = torch.from_numpy(np.asarray(tokens[pos:pos + seq + 1], dtype=np.int64)).unsqueeze(0).to(device)
        x = ids[:, :-1]
        
        # Run with gate (force_loops=None lets gate decide)
        logits, _ = model(x, force_loops=None)
        loops = model._last_loops
        gates = model._last_gates
        
        # Classify as easy/hard based on loss
        y = ids[:, 1:]
        loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1)).item()
        
        if loss < 4.0:  # easy
            easy_loops.append(loops)
            easy_gates.append(gates)
        else:  # hard
            hard_loops.append(loops)
            hard_gates.append(gates)
    
    model.train()
    
    if not easy_loops or not hard_loops:
        return {"adaptive": False, "reason": "not enough easy/hard samples",
                "n_easy": len(easy_loops), "n_hard": len(hard_loops)}
    
    mean_easy = np.mean(easy_loops)
    mean_hard = np.mean(hard_loops)
    
    result = {
        "adaptive": bool(mean_hard > mean_easy + 0.5),
        "mean_easy_loops": round(float(mean_easy), 2),
        "mean_hard_loops": round(float(mean_hard), 2),
        "n_easy": len(easy_loops),
        "n_hard": len(hard_loops),
        "loop_diff": round(float(mean_hard - mean_easy), 2),
        "easy_gate_means": [round(float(np.mean([g[i] for g in easy_gates if len(g) > i])), 4)
                           for i in range(model.n_loops)],
        "hard_gate_means": [round(float(np.mean([g[i] for g in hard_gates if len(g) > i])), 4)
                           for i in range(model.n_loops)],
    }
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokens", type=int, default=30_000_000)
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    meta = json.load(open(os.path.join(args.data, "splits.json")))
    tokens = np.memmap(os.path.join(args.data, "tokens.bin"), dtype=np.uint16, mode="r")
    vocab = int(meta["vocab_size"])

    model = build_agi2v2(args.config, vocab_size=vocab, seq_len=args.seq).to(device)
    pc = model.param_count()
    print(f"[train] config={args.config} params={pc['total']:,} device={device}", flush=True)
    print(f"[train] breakdown={json.dumps(pc)}", flush=True)
    print(f"[train] cfg={json.dumps(model.cfg)}", flush=True)

    tr = meta["splits"]["train"]
    sampler = WindowSampler(tokens, tr["start"], tr["tokens"], args.seq, args.batch, seed=args.seed)
    tokens_per_step = args.batch * args.seq
    steps = max(1, args.tokens // tokens_per_step)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1, betas=(0.9, 0.95))
    scaler = torch.amp.GradScaler(device.type, enabled=True)
    log_path = os.path.join(args.out, "train_log.jsonl")
    t0 = time.time()
    model.train()

    for step in range(steps):
        lr = get_lr(step, steps, args.warmup, args.lr)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        batch = sampler.next_batch().to(device)
        x, y = batch[:, :-1], batch[:, 1:]
        with torch.autocast(device.type, dtype=torch.float16):
            logits, aux_loss = model(x)
            lm_loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1))
            loss = lm_loss + aux_loss

        if torch.isnan(loss) or torch.isinf(loss):
            continue
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        scaler.step(opt)
        scaler.update()

        if step == 0 or (step + 1) % 100 == 0:
            el = time.time() - t0
            tok_s = (step + 1) * tokens_per_step / max(1e-9, el)
            rec = {"step": step + 1, "lr": round(lr, 7), "loss": round(float(lm_loss), 4),
                   "aux": round(float(aux_loss), 6), "gn": round(float(gn), 3),
                   "tok_s": round(tok_s), "loops": model._last_loops}
            print(f"[train] step {step+1}/{steps} lr {lr:.2e} loss {float(lm_loss):.4f} "
                  f"aux {float(aux_loss):.4f} loops {model._last_loops} "
                  f"tok/s {tok_s:,.0f} ({el:.0f}s)", flush=True)
            with open(log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")

        if (step + 1) % args.eval_every == 0 or (step + 1) == steps:
            ev = evaluate(model, tokens, meta, args.seq, device)
            print(f"[train] eval step {step+1} nll={ev['nll']} ppl={ev['ppl']}", flush=True)
            with open(log_path, "a") as f:
                f.write(json.dumps({"step": step + 1, "val": ev}) + "\n")

    # Final eval
    ev = evaluate(model, tokens, meta, args.seq, device, n_windows=512)
    tg = test_thinkgate(model, tokens, meta, args.seq, device)

    # Save
    ck = {"config_name": args.config, "config": model.cfg, "state_dict": model.state_dict(),
          "step": steps, "tokens_seen": steps * tokens_per_step, "val": ev,
          "param_count": pc, "thinkgate_test": tg}
    torch.save(ck, os.path.join(args.out, "final.pt"))

    summary = {"config_name": args.config, "params": pc, "model_cfg": model.cfg,
               "steps": steps, "tokens_seen": steps * tokens_per_step,
               "final_val": ev, "thinkgate": tg,
               "elapsed_s": round(time.time() - t0, 1)}
    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
    print(f"[train] DONE config={args.config} val_nll={ev['nll']} "
          f"thinkgate_adaptive={tg.get('adaptive')} elapsed={summary['elapsed_s']}s", flush=True)
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
