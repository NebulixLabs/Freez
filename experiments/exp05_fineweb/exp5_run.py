"""Exp5: Growable Anthracite on FineWeb at 1M params — 20M train tokens, 100M Freeze tokens (T4 GPU).

Stages:
  python exp5_run.py data   --profile full|smoke    # FineWeb -> BPE-4096 -> uint16 memmap + splits
  python exp5_run.py train  --profile full|smoke    # base model on train split only
  python exp5_run.py freeze --profile full|smoke    # encode 100M Freeze tokens -> keys, k-means, expert slices
  python exp5_run.py eval   --profile full|smoke    # evaluate routers/controls + generation + plots
  python exp5_run.py rag    --profile full|smoke    # basic RAG vs Freeze speed + accuracy benchmark
  python exp5_run.py all    --profile full|smoke    # all of the above in order

Split layout (contiguous, disjoint, exact token counts):
  train | freeze_fit | calib_mem | test_mem | calib_gen | test_gen
  Freeze corpus (100M) = freeze_fit + calib_mem + test_mem.
  Base trains ONLY on `train`. Expert slices fit ONLY on sampled positions from `freeze_fit`.
  `calib_mem`/`calib_gen` calibrate routers; `test_mem`/`test_gen` are untouched final tests.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from exp5_core import GrowableAnthracite, param_breakdown, VOCAB_SIZE, EOS_ID  # noqa: E402

FULL = {
    "tokenizer_docs": 5000,
    "train_tokens": 20_000_000,
    "freeze_fit_tokens": 90_000_000,
    "calib_mem_tokens": 3_000_000,
    "test_mem_tokens": 7_000_000,
    "calib_gen_tokens": 3_000_000,
    "test_gen_tokens": 7_000_000,
    "seq_len": 512,
    "batch_size": 16,
    "train_lr": 2e-3,
    "min_lr_ratio": 0.1,
    "warmup_steps": 100,
    "weight_decay": 0.1,
    "grad_clip": 1.0,
    "eval_every": 200,
    "val_tokens": 524288,
    "chunk": 64,
    "n_experts": 64,
    "expert_rank": 8,
    "sample_prob": 0.8,
    "kmeans_iters": 25,
    "expert_steps": 400,
    "expert_batch": 512,
    "expert_eval_every": 50,
    "expert_lr": 1e-2,
    "expert_wd": 1e-4,
    "max_expert_samples": 20000,
    "global_samples": 40000,
    "global_steps": 400,
    "router_lr_samples": 300000,
    "router_lracc_samples": 250000,
    "router_hgb_samples": 400000,
    "frz_batch_windows": 16,
    "eval_batch_windows": 8,
    "eval_tokens": {
        "train": 524288,
        "freeze_fit": 524288,
        "calib_mem": 1048576,
        "calib_gen": 1048576,
        "test_mem": 2097152,
        "test_gen": 2097152,
    },
    "gen_prompts": 4,
    "gen_prompt_len": 128,
    "gen_new_tokens": 48,
    "crit_min_rel_gain": 0.005,
    "crit_min_index_integrity": 0.999,
    "rag_n_queries_mem": 2048,
    "rag_n_queries_gen": 2048,
    "rag_context_len": 64,
    "rag_topk": 4,
    "rag_blend_lambda": 0.5,
    "rag_eval_batch": 64,
    "rag_latency_queries": 128,
    "rag_latency_repeats": 5,
    "rag_batch_size": 64,
    "seed": 1234,
}

CRITERIA_KEYS = [
    "base_trained_sanity", "base_ppl_reasonable", "router_improves_memory",
    "router_beats_entropy_test_mem", "router_beats_always_test_mem", "router_beats_random_test_mem",
    "router_beats_global_adapter", "router_no_harm_general", "oracle_upper_bound",
    "controls_worse_than_router", "index_integrity", "active_params_grow", "train_not_harmed",
    "best_is_calibrated_on_val",
]
RAG_CHECKS = [
    "queries_identical_across_methods", "split_counts_ok", "queries_grid_aligned", "index_sizes_recorded",
    "latency_measured", "bootstrap_done", "all_methods_ran", "exact_memory_retrieval_sanity",
]

SMOKE = dict(FULL)
SMOKE.update({
    "tokenizer_docs": 800,
    "train_tokens": 1_000_000,
    "freeze_fit_tokens": 4_000_000,
    "calib_mem_tokens": 300_000,
    "test_mem_tokens": 500_000,
    "calib_gen_tokens": 300_000,
    "test_gen_tokens": 500_000,
    "batch_size": 8,
    "warmup_steps": 20,
    "eval_every": 100,
    "val_tokens": 65536,
    "n_experts": 16,
    "kmeans_iters": 15,
    "expert_steps": 150,
    "expert_batch": 256,
    "expert_eval_every": 50,
    "global_samples": 8000,
    "global_steps": 150,
    "router_lr_samples": 100000,
    "router_lracc_samples": 100000,
    "router_hgb_samples": 150000,
    "frz_batch_windows": 8,
    "eval_batch_windows": 8,
    "eval_tokens": {
        "train": 102400,
        "freeze_fit": 102400,
        "calib_mem": 204800,
        "calib_gen": 204800,
        "test_mem": 307200,
        "test_gen": 307200,
    },
    "gen_prompts": 2,
    "gen_new_tokens": 24,
    "rag_n_queries_mem": 256,
    "rag_n_queries_gen": 256,
    "rag_latency_queries": 32,
    "rag_latency_repeats": 3,
    "rag_batch_size": 32,
})

SPLIT_ORDER = ["train", "freeze_fit", "calib_mem", "test_mem", "calib_gen", "test_gen"]


def seed_all(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_paths(profile):
    root = os.path.join("/content/anthracite", profile)
    return {
        "root": root,
        "data": os.path.join(root, "data"),
        "artifacts": os.path.join(root, "artifacts"),
        "logs": os.path.join(root, "logs"),
    }


def get_cfg(profile):
    return dict(SMOKE if profile == "smoke" else FULL)


def ensure_dirs(paths):
    for k in ("data", "artifacts", "logs"):
        os.makedirs(paths[k], exist_ok=True)


def total_tokens(cfg):
    return sum(cfg[f"{n}_tokens"] for n in SPLIT_ORDER)


def model_cfg(cfg):
    return dict(vocab_size=VOCAB_SIZE, d_model=160, n_heads=4, n_loops=4,
                d_ff=500, seq_len=cfg["seq_len"])


# ----------------------------------------------------------------------------- data
def stage_data(paths, cfg, profile):
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
    from datasets import load_dataset

    os.makedirs(paths["data"], exist_ok=True)
    tok_path = os.path.join(paths["data"], "tokenizer.json")
    t0 = time.time()
    seed_all(cfg["seed"])
    print(f"[data] profile={profile} need={total_tokens(cfg):,} tokens; streaming FineWeb sample-10BT", flush=True)
    ds = load_dataset("HuggingFaceFW/fineweb", name="sample-10BT", split="train", streaming=True)
    it = iter(ds)
    n_tok_docs = cfg["tokenizer_docs"]
    seed_texts = []
    for _ in range(n_tok_docs):
        seed_texts.append(next(it)["text"])
    if os.path.exists(tok_path):
        tok = Tokenizer.from_file(tok_path)
        print(f"[data] loaded tokenizer {tok_path} (vocab {tok.get_vocab_size()})", flush=True)
    else:
        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(vocab_size=VOCAB_SIZE, special_tokens=["<pad>", "<eos>"],
                                      initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
        tok.train_from_iterator(seed_texts, trainer=trainer)
        tok.save(tok_path)
        print(f"[data] trained tokenizer on {n_tok_docs} docs -> vocab {tok.get_vocab_size()} ({time.time()-t0:.1f}s)", flush=True)
    eos_id = tok.token_to_id("<eos>")
    tok_bytes = sum(len(t) for t in seed_texts)
    print(f"[data] tokenizer docs chars={tok_bytes:,} eos_id={eos_id}", flush=True)
    del seed_texts

    needed = total_tokens(cfg)
    buf = np.empty(needed, dtype=np.uint16)
    pos = 0
    docs_tok = 0
    chars_enc = 0
    batch = []

    def flush(batch):
        nonlocal pos, docs_tok, chars_enc
        chars_enc += sum(len(t) for t in batch)
        encs = tok.encode_batch(batch)
        for e in encs:
            ids = e.ids
            n = min(len(ids), needed - pos)
            if n > 0:
                buf[pos:pos + n] = np.asarray(ids[:n], dtype=np.uint16)
                pos += n
            if pos < needed:
                buf[pos] = eos_id
                pos += 1
            docs_tok += 1
            if pos >= needed:
                break

    t_stream = time.time()
    for ex in it:
        batch.append(ex["text"])
        if len(batch) >= 256:
            flush(batch)
            batch = []
            if pos >= needed:
                break
    if pos < needed and batch:
        flush(batch)
    assert pos == needed, f"collected {pos} != {needed}"
    tok_bin = os.path.join(paths["data"], "tokens.bin")
    buf.tofile(tok_bin)
    splits = {}
    off = 0
    for name in SPLIT_ORDER:
        n = cfg[f"{name}_tokens"]
        splits[name] = {"start": off, "end": off + n, "tokens": n}
        off += n
    assert off == needed
    meta = {
        "profile": profile,
        "vocab_size": tok.get_vocab_size(),
        "eos_id": eos_id,
        "pad_id": tok.token_to_id("<pad>"),
        "total_tokens": needed,
        "splits": splits,
        "freeze_corpus": {"start": splits["freeze_fit"]["start"], "end": splits["test_mem"]["end"],
                          "tokens": splits["freeze_fit"]["tokens"] + splits["calib_mem"]["tokens"] + splits["test_mem"]["tokens"]},
        "tokenizer_docs": n_tok_docs,
        "tokenizer_docs_chars": tok_bytes,
        "docs_tokenized": docs_tok,
        "chars_tokenized": chars_enc,
        "chars_per_token": round(chars_enc / max(1, needed), 3),
        "stream_elapsed_s": round(time.time() - t_stream, 1),
        "elapsed_s": round(time.time() - t0, 1),
    }
    meta["preview"] = tok.decode([int(x) for x in buf[:60]])
    with open(os.path.join(paths["data"], "splits.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    print(f"[data] wrote {tok_bin} ({needed:,} tokens) splits={[(k, splits[k]['start'], splits[k]['end']) for k in SPLIT_ORDER]}", flush=True)
    print(f"[data] elapsed {time.time()-t0:.1f}s; preview={meta['preview']!r}", flush=True)


# ----------------------------------------------------------------------------- train
def make_batch(tokens, starts, seq_len, device):
    b = len(starts)
    idx = np.empty((b, seq_len), dtype=np.int64)
    tgt = np.empty((b, seq_len), dtype=np.int64)
    for i, s in enumerate(starts):
        idx[i] = tokens[s:s + seq_len]
        tgt[i] = tokens[s + 1:s + seq_len + 1]
    return torch.from_numpy(idx).to(device, non_blocking=True), torch.from_numpy(tgt).to(device, non_blocking=True)


@torch.no_grad()
def eval_nll(model, tokens, start, end, n_tokens, seq_len, device, batch_w=8):
    model.eval()
    n_win = max(1, n_tokens // seq_len)
    stride = max(seq_len, (end - start - seq_len - 1) // n_win)
    rng = np.random.default_rng(4242)
    offs = np.arange(n_win, dtype=np.int64) * stride
    if stride > seq_len:
        offs += rng.integers(0, stride - seq_len + 1, size=n_win)
    starts = start + offs
    total_loss, total_n = 0.0, 0
    for i in range(0, n_win, batch_w):
        st = starts[i:i + batch_w]
        idx, tgt = make_batch(tokens, st, seq_len, device)
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(idx)
            loss = torch.nn.functional.cross_entropy(logits.view(-1, logits.size(-1)).float(), tgt.view(-1), reduction="sum")
        total_loss += float(loss.item())
        total_n += tgt.numel()
    mean_nll = total_loss / max(1, total_n)
    return {"nll": mean_nll, "ppl": math.exp(min(mean_nll, 20.0)), "ppl_capped": mean_nll > 20.0, "tokens": total_n}


def load_base_model(paths, cfg, device="cuda"):
    ck = torch.load(os.path.join(paths["artifacts"], "base_model.pt"), map_location="cpu", weights_only=False)
    model = GrowableAnthracite(**ck["config"])
    model.load_state_dict(ck["state_dict"])
    model.to(device).eval()
    return model, ck


def stage_train(paths, cfg, profile):
    seed_all(cfg["seed"])
    device = "cuda"
    tokens = np.memmap(os.path.join(paths["data"], "tokens.bin"), dtype=np.uint16, mode="r")
    with open(os.path.join(paths["data"], "splits.json"), encoding="utf-8") as f:
        splits = json.load(f)["splits"]
    tr = splits["train"]
    seq = cfg["seq_len"]
    bs = cfg["batch_size"]
    steps = tr["tokens"] // (bs * seq)
    tokens_seen = steps * bs * seq
    model = GrowableAnthracite(**model_cfg(cfg)).to(device)
    pb = param_breakdown(model)
    print(f"[train] params={pb}", flush=True)
    print(f"[train] steps={steps} batch={bs} seq={seq} tokens_seen={tokens_seen:,} (train split {tr['start']}..{tr['end']})", flush=True)

    decay, nodecay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2:
            decay.append(p)
        else:
            nodecay.append(p)
    opt = torch.optim.AdamW([
        {"params": decay, "weight_decay": cfg["weight_decay"]},
        {"params": nodecay, "weight_decay": 0.0},
    ], lr=cfg["train_lr"], betas=(0.9, 0.95))

    def lr_lambda(step):
        w = cfg["warmup_steps"]
        if step < w:
            return (step + 1) / max(1, w)
        prog = (step - w) / max(1, steps - w)
        return cfg["min_lr_ratio"] + (1.0 - cfg["min_lr_ratio"]) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler("cuda")
    rng = np.random.default_rng(cfg["seed"] + 1)
    val_split = splits["calib_gen"]  # monitoring only (calibration split; final test_gen untouched)
    log = {"params": pb, "steps": steps, "tokens_seen": tokens_seen, "model_config": model.cfg,
           "train_config": {k: cfg[k] for k in ["batch_size", "seq_len", "train_lr", "min_lr_ratio",
                                                 "warmup_steps", "weight_decay", "grad_clip", "val_tokens"]},
           "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
           "torch": torch.__version__, "train": [], "val": []}
    t0 = time.time()
    run_loss, run_n = 0.0, 0
    ckpt_path = os.path.join(paths["artifacts"], "base_model.pt")
    for step in range(1, steps + 1):
        model.train()
        starts = rng.integers(tr["start"], tr["end"] - seq - 2, size=bs)
        idx, tgt = make_batch(tokens, starts, seq, device)
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(idx)
            loss = torch.nn.functional.cross_entropy(logits.view(-1, logits.size(-1)).float(), tgt.view(-1))
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}: {loss.item()}")
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
        scaler.step(opt)
        scaler.update()
        sched.step()
        run_loss += float(loss.item())
        run_n += 1
        if step % 50 == 0 or step == 1:
            el = time.time() - t0
            print(f"[train] step {step}/{steps} loss {run_loss/run_n:.4f} lr {sched.get_last_lr()[0]:.2e} "
                  f"tok/s {step*bs*seq/el:,.0f} elapsed {el:.0f}s", flush=True)
            log["train"].append({"step": step, "loss": run_loss / run_n, "lr": sched.get_last_lr()[0],
                                 "tokens": step * bs * seq, "elapsed_s": round(el, 1)})
            run_loss, run_n = 0.0, 0
        if step % cfg["eval_every"] == 0 or step == steps:
            ev = eval_nll(model, tokens, val_split["start"], val_split["end"], cfg["val_tokens"], seq, device)
            el = time.time() - t0
            print(f"[train] VAL step {step}: nll {ev['nll']:.4f} ppl {ev['ppl']:.2f} (capped={ev['ppl_capped']}) elapsed {el:.0f}s", flush=True)
            log["val"].append({"step": step, "tokens": step * bs * seq, **ev, "elapsed_s": round(el, 1)})
            ckpt = {"config": model.cfg, "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "step": step, "tokens_seen": step * bs * seq, "profile": profile,
                    "param_breakdown": pb, "val": ev, "elapsed_s": round(el, 1)}
            torch.save(ckpt, ckpt_path)
    log["elapsed_s"] = round(time.time() - t0, 1)
    log["final_val"] = log["val"][-1] if log["val"] else None
    with open(os.path.join(paths["artifacts"], "train_log.json"), "w", encoding="utf-8") as f:
        json.dump(log, f, indent=1)
    print(f"[train] done in {log['elapsed_s']}s; saved {ckpt_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["data", "train", "freeze", "eval", "rag", "all"])
    ap.add_argument("--profile", choices=["full", "smoke"], default="full")
    args = ap.parse_args()
    paths = get_paths(args.profile)
    cfg = get_cfg(args.profile)
    ensure_dirs(paths)
    t0 = time.time()
    if args.stage in ("data", "all"):
        stage_data(paths, cfg, args.profile)
    if args.stage in ("train", "all"):
        stage_train(paths, cfg, args.profile)
    if args.stage in ("freeze", "all"):
        import exp5_freeze
        exp5_freeze.stage_freeze(paths, cfg, args.profile)
    if args.stage in ("eval", "all"):
        import exp5_eval
        exp5_eval.stage_eval(paths, cfg, args.profile)
    if args.stage in ("rag", "all"):
        import exp5_rag_compare
        exp5_rag_compare.stage_rag_compare(paths, cfg, args.profile)
    print(f"[done] stage={args.stage} profile={args.profile} total {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
