"""
Experiment 4 - Growable Anthracite: Freeze vector index + auto-router + Defreeze
================================================================================
Protocol (per seed, per scale):
  1. Train BASE model on train_200 ONLY (200 tokens, clean web prose).
     BASE = looped Anthracite block + embeddings + ln_f + lm_head + query_proj.
  2. Encode freeze_1400 (1400 tokens, unseen) with the trained BASE into vectors:
        key   = normalize(query_proj(h_t))   -> indexed in Freeze vector store
        value = h_t
        owner = expert slice bound to the position's 40-token chunk
  3. Fit N_EXPERTS=35 frozen expert slices (rank-8 residual MLP adapters on h)
     from the cached BASE hidden states of the Freeze chunks. BASE is untouched.
  4. Calibrate the router threshold on TRAIN data only:
        tau = 2 * max(train entropy) + 0.02
  5. Evaluate next-token prediction along the 1400-token Freeze stream:
        base              : no Freeze
        router            : entropy > tau -> retrieve top-1 key -> defreeze owner
                            slice -> mix h' = h + W_out GELU(W_in h) -> lm_head
        oracle            : always apply true chunk slice (upper bound)
        wrong_slices      : router retrieval, slice shifted by +7
        random_slices     : router retrieval, random untrained slices
        shuffled_keys     : trained slices, index keys permuted (wrong retrieval)
     Also: router check on train_200 (must NOT consult Freeze), tau sweep,
     active-parameter growth trace, segment report, prefix growth report.
  6. Generation demo: 8 prompts taken at window boundaries of the Freeze stream;
     greedy 16-24 tokens, base-only vs router+Freeze, compared with ground truth.

Run:
  python3 -u experiments/exp4_defreeze/exp4_run.py 100k
  python3 -u experiments/exp4_defreeze/exp4_run.py 1m
Options:
  --seeds 0,1,2   --epochs N   --slice-steps N
"""
import os
import sys
import json
import time
import math
import argparse

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
EXP_DIR = os.path.dirname(HERE)
sys.path.insert(0, EXP_DIR)
sys.path.insert(0, HERE)

from defreeze_core import (GrowableModel, ExpertPool, FreezeIndex, train_base,
                           encode_stream, build_freeze_store, fit_expert_slice,
                           chunk_owner, evaluate_stream, segment_report,
                           growth_report, generate_with_router, entropy_from_logits)

DATA = os.path.join(HERE, "data")
RESULTS = os.path.join(HERE, "results")
os.makedirs(RESULTS, exist_ok=True)

VOCAB = 640
SEQ = 64
CHUNK = 40
N_EXPERTS = 35
SLICE_LR = 1e-2
SLICE_WD = 1e-4
WRONG_OFFSET = 7
TAU_MARGIN = 0.02
TAU_GRID = [0.03, 0.05, 0.1, 0.15, 0.3, 0.5, 1.0, 2.0, 3.0]
GEN_WINDOWS = [0, 3, 6, 9, 12, 15, 18, 21]

SCALES = {
    "100k": dict(
        model=dict(d_model=64, n_heads=4, d_ff=256, n_loops=4, d_memory=64),
        base_epochs=400, base_lr=3e-3, rank=8, slice_steps=400,
    ),
    "1m": dict(
        model=dict(d_model=256, n_heads=8, d_ff=1024, n_loops=4, d_memory=64),
        base_epochs=300, base_lr=2e-3, rank=8, slice_steps=400,
    ),
}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def tok_decode(tok, ids):
    try:
        return tok.decode(list(ids))
    except Exception:
        return ""


@torch.no_grad()
def greedy_base(model, prompt, max_new):
    ids = list(prompt)
    model.eval()
    for _ in range(max_new):
        x = torch.tensor([ids], dtype=torch.long)
        nxt = int(model(x, return_hidden=True)["logits"][0, -1].argmax().item())
        ids.append(nxt)
    return ids[len(prompt):]


def stream_stats(cache):
    nll = F.cross_entropy(cache["logits"], cache["targets"], reduction="none")
    e = cache["entropy"]
    return {
        "n_positions": int(len(cache["targets"])),
        "ppl": float(math.exp(min(nll.mean().item(), 20))),
        "nll": float(nll.mean().item()),
        "acc": float((cache["logits"].argmax(-1) == cache["targets"]).float().mean().item()),
        "entropy_mean": float(e.mean().item()),
        "entropy_p95": float(e.quantile(0.95).item()),
        "entropy_min": float(e.min().item()),
        "entropy_max": float(e.max().item()),
    }


def compact(ev, trace=False):
    keys = ["mode", "n_positions", "n_routed", "route_rate", "n_defrozen",
            "base_active_params", "slice_params", "final_active_params",
            "base", "final", "retrieval_owner_acc", "retrieval_sim_mean",
            "retrieval_sim_min", "defreeze_order"]
    d = {k: ev.get(k) for k in keys if k in ev}
    if trace:
        for k in ["gpos", "nll_base_original", "nll_final", "entropy_base",
                  "entropy_final", "routed", "slice_used", "true_owner",
                  "ret_owner", "sims", "active_count_per_pos",
                  "correct_base", "correct_final"]:
            d[k] = ev[k]
    return d


def make_random_pool(pool: ExpertPool):
    rp = ExpertPool(pool.n_experts, pool.d_model, pool.rank)
    with torch.no_grad():
        si = pool.W_in.std().item()
        so = pool.W_out.std().item()
        rp.W_in.normal_(0.0, si)
        rp.W_out.normal_(0.0, so)
        rp.written[:] = True
    return rp


def shuffle_index(idx: FreezeIndex, seed: int):
    """Control: keys permuted against FIXED owner labels -> wrong slices retrieved."""
    g = torch.Generator().manual_seed(seed + 777)
    perm = torch.randperm(len(idx), generator=g)
    return FreezeIndex(keys=idx.keys[perm], values=idx.values[perm],
                       owner=idx.owner, token_ids=idx.token_ids[perm],
                       positions=idx.positions, n_experts=idx.n_experts)


# ---------------------------------------------------------------------------
# one seed
# ---------------------------------------------------------------------------
def run_seed(scale, cfg, seed, A, B, tok, log_file=None):
    t_seed = time.time()
    torch.manual_seed(seed)
    mcfg = cfg["model"]
    model = GrowableModel(vocab_size=VOCAB, max_seq_len=SEQ, tie_weights=True, **mcfg)
    rank = cfg["rank"]
    base_params = model.base_param_count()
    pool = ExpertPool(N_EXPERTS, mcfg["d_model"], rank)
    slice_params = pool.slice_params
    pool_params = N_EXPERTS * slice_params

    def log(msg):
        print(msg, flush=True)
        if log_file is not None:
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(msg + "\n")

    log(f"\n=== scale={scale} seed={seed} | base={base_params:,} pool={pool_params:,} "
        f"({N_EXPERTS} x {slice_params:,}) total={base_params+pool_params:,} ===")

    # 1. train BASE on train_200 only -------------------------------------
    t0 = time.time()
    hist = train_base(model, A, epochs=cfg["base_epochs"], lr=cfg["base_lr"],
                      seed=seed, log_path=None)
    base_train_time = time.time() - t0
    log(f"  base trained: {cfg['base_epochs']} ep, lr={cfg['base_lr']}, "
        f"loss {hist[0]:.4f} -> {hist[-1]:.4f}, time {base_train_time:.1f}s")

    # 2. encode both streams with BASE ------------------------------------
    cA = encode_stream(model, A, SEQ)
    cB = encode_stream(model, B, SEQ)
    stA = stream_stats(cA)
    stB = stream_stats(cB)
    tau = 2.0 * stA["entropy_max"] + TAU_MARGIN
    log(f"  train_200 : PPL={stA['ppl']:.4f} acc={stA['acc']:.3f} "
        f"ent mean={stA['entropy_mean']:.4f} max={stA['entropy_max']:.4f}")
    log(f"  freeze_1400 (BASE, unseen): PPL={stB['ppl']:.1f} acc={stB['acc']:.3f} "
        f"ent mean={stB['entropy_mean']:.3f} max={stB['entropy_max']:.3f}")
    log(f"  router tau calibrated on train only: 2*{stA['entropy_max']:.4f}+{TAU_MARGIN} = {tau:.4f}")

    # 3. fit expert slices on freeze chunks (BASE untouched) --------------
    H, Y = cB["H"], cB["targets"]
    owner = chunk_owner(cB["gpos"], CHUNK, N_EXPERTS)
    W = model.lm_head.weight.detach()
    t0 = time.time()
    per_chunk = []
    for cidx in range(N_EXPERTS):
        sel = owner == cidx
        wi, wo, st = fit_expert_slice(H[sel], Y[sel], W, rank=rank,
                                      steps=cfg["slice_steps"], lr=SLICE_LR,
                                      weight_decay=SLICE_WD, seed=seed * 1000 + 100 + cidx)
        pool.write(cidx, wi, wo)
        st["chunk"] = cidx
        st["base_ppl"] = float(math.exp(min(st["base_loss"], 20)))
        st["final_ppl"] = float(math.exp(min(st["final_loss"], 20)))
        per_chunk.append(st)
    slice_time = time.time() - t0
    mean_base_loss = sum(s["base_loss"] for s in per_chunk) / N_EXPERTS
    mean_final_loss = sum(s["final_loss"] for s in per_chunk) / N_EXPERTS
    mean_base_acc = sum(s["base_acc"] for s in per_chunk) / N_EXPERTS
    mean_final_acc = sum(s["final_acc"] for s in per_chunk) / N_EXPERTS
    log(f"  slices fit: {slice_time:.1f}s | chunk loss {mean_base_loss:.3f} -> {mean_final_loss:.4f} "
        f"| acc {mean_base_acc:.3f} -> {mean_final_acc:.3f}")

    # 4. Freeze vector index ----------------------------------------------
    idx = build_freeze_store(model, cB, CHUNK, N_EXPERTS)

    # 5. evaluations -------------------------------------------------------
    ev_base = evaluate_stream(model, pool, idx, cB, tau=tau, mode="base",
                              n_experts=N_EXPERTS, chunk=CHUNK)
    ev_router = evaluate_stream(model, pool, idx, cB, tau=tau, mode="router",
                                n_experts=N_EXPERTS, chunk=CHUNK)
    ev_oracle = evaluate_stream(model, pool, idx, cB, tau=tau, mode="oracle",
                                n_experts=N_EXPERTS, chunk=CHUNK)
    ev_wrong = evaluate_stream(model, pool, idx, cB, tau=tau, mode="wrong",
                               n_experts=N_EXPERTS, chunk=CHUNK, wrong_offset=WRONG_OFFSET)
    rpool = make_random_pool(pool)
    ev_random = evaluate_stream(model, rpool, idx, cB, tau=tau, mode="random",
                                n_experts=N_EXPERTS, chunk=CHUNK)
    sidx = shuffle_index(idx, seed)
    ev_shuffled = evaluate_stream(model, pool, sidx, cB, tau=tau, mode="router",
                                  n_experts=N_EXPERTS, chunk=CHUNK)
    ev_train = evaluate_stream(model, pool, idx, cA, tau=tau, mode="router",
                               n_experts=N_EXPERTS, chunk=CHUNK)

    for nm, ev in [("base", ev_base), ("router", ev_router), ("oracle", ev_oracle),
                   ("wrong_slices", ev_wrong), ("random_slices", ev_random),
                   ("shuffled_keys", ev_shuffled)]:
        extra = ""
        if "retrieval_owner_acc" in ev:
            extra = f" ret_owner_acc={ev['retrieval_owner_acc']:.3f} sim_mean={ev['retrieval_sim_mean']:.3f}"
        log(f"  {nm:14s}: PPL={ev['final']['ppl']:12.4f} acc={ev['final']['acc']:.3f} "
            f"ent={ev['final']['mean_entropy']:.2f} routed={ev['n_routed']:4d}/{ev['n_positions']} "
            f"defrozen={ev['n_defrozen']:2d} active={ev['final_active_params']:,}{extra}")
    log(f"  train_200 via router: routed={ev_train['n_routed']}/{ev_train['n_positions']} "
        f"PPL={ev_train['final']['ppl']:.4f} acc={ev_train['final']['acc']:.3f} "
        f"defrozen={ev_train['n_defrozen']} active={ev_train['final_active_params']:,}")

    # tau sweep on Freeze
    tau_grid = []
    for t in sorted(set(TAU_GRID + [round(tau, 4)])):
        is_cal = abs(t - tau) < 5e-4
        ev = ev_router if is_cal else evaluate_stream(
            model, pool, idx, cB, tau=t, mode="router", n_experts=N_EXPERTS, chunk=CHUNK)
        unrouted = ~torch.tensor(ev["routed"])
        base_acc_unrouted = (float(torch.tensor(ev["correct_base"], dtype=torch.float)[unrouted].mean().item())
                             if unrouted.any() else None)
        tau_grid.append({
            "tau": float(t),
            "is_calibrated": bool(is_cal),
            "n_routed": ev["n_routed"],
            "route_rate": ev["route_rate"],
            "ppl": ev["final"]["ppl"],
            "acc": ev["final"]["acc"],
            "mean_entropy": ev["final"]["mean_entropy"],
            "n_defrozen": ev["n_defrozen"],
            "final_active_params": ev["final_active_params"],
            "base_acc_on_unrouted": base_acc_unrouted,
        })

    segments = segment_report(ev_router, N_EXPERTS, base_params, slice_params, n_segments=7)
    growth = growth_report(ev_router, N_EXPERTS, base_params, slice_params, CHUNK, n_checkpoints=8)

    # 6. generation demo ---------------------------------------------------
    gen_rows = []
    for w in GEN_WINDOWS:
        s = w * SEQ
        if s + 40 >= len(B):
            continue
        prompt = B[s:s + 40]
        allow = min(SEQ, len(B) - s)
        truth = B[s + 40:s + allow]
        n_new = len(truth)
        base_ids = greedy_base(model, prompt, n_new)
        fr = generate_with_router(model, pool, idx, prompt, tau=tau,
                                  max_new=n_new, allow_window=allow)
        fr_ids = fr["generated"]
        gen_rows.append({
            "window": w,
            "prompt_start": s,
            "n_new": n_new,
            "base_matches": int(sum(a == b for a, b in zip(base_ids, truth))),
            "freeze_matches": int(sum(a == b for a, b in zip(fr_ids, truth))),
            "base_gen_ids": base_ids,
            "freeze_gen_ids": fr_ids,
            "truth_ids": truth,
            "base_text": tok_decode(tok, base_ids),
            "freeze_text": tok_decode(tok, fr_ids),
            "truth_text": tok_decode(tok, truth),
            "defrozen": fr["defrozen"],
            "n_routed": fr["n_routed"],
            "active_params": fr["active_params"],
            "step_entropies": [round(st["entropy"], 4) for st in fr["steps"]],
        })
    tot_b = sum(r["base_matches"] for r in gen_rows)
    tot_f = sum(r["freeze_matches"] for r in gen_rows)
    tot_n = sum(r["n_new"] for r in gen_rows)
    log(f"  generation demo: base {tot_b}/{tot_n} exact tokens, freeze-router {tot_f}/{tot_n}")

    # verdict criteria ------------------------------------------------------
    crit = {
        "base_memorized_train": bool(stA["ppl"] < 1.05 and stA["acc"] >= 0.99),
        "base_ignores_freeze": bool(stB["ppl"] > 100.0 and stB["acc"] < 0.10),
        "router_zero_on_train": bool(ev_train["n_routed"] == 0),
        "router_works_on_freeze": bool(ev_router["final"]["ppl"] < 10.0 and ev_router["final"]["acc"] >= 0.80
                                       and ev_router["final"]["ppl"] < stB["ppl"] / 100.0),
        "all_35_slices_defrozen": bool(ev_router["n_defrozen"] == N_EXPERTS
                                       and ev_router["final_active_params"] == base_params + pool_params),
        "retrieval_owner_acc>=0.99": bool(ev_router.get("retrieval_owner_acc", 0.0) >= 0.99),
        "oracle_near_perfect": bool(ev_oracle["final"]["ppl"] < 1.2 and ev_oracle["final"]["acc"] >= 0.99),
        "wrong_slices_control_worse": bool(ev_wrong["final"]["ppl"] > 100.0 * ev_router["final"]["ppl"]),
        "shuffled_keys_control_worse": bool(ev_shuffled["final"]["ppl"] > 10.0 * ev_router["final"]["ppl"]),
        "random_slices_control_worse": bool(ev_random["final"]["ppl"] > 10.0 * ev_router["final"]["ppl"]),
        "generation_router_high": bool(tot_n > 0 and tot_f >= 0.8 * tot_n and tot_f > tot_b),
    }
    verdict = "PASS" if all(crit.values()) else "FAIL"

    # save checkpoint ------------------------------------------------------
    ckpt_dir = os.path.join(RESULTS, f"checkpoints_{scale}")
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(ckpt_dir, f"seed_{seed}.pt")
    torch.save({
        "scale": scale, "seed": seed, "model_cfg": mcfg, "rank": rank,
        "base_state": model.state_dict(),
        "pool_W_in": pool.W_in, "pool_W_out": pool.W_out,
        "tau": tau, "chunk": CHUNK, "n_experts": N_EXPERTS,
    }, ckpt_path)

    out = {
        "scale": scale, "seed": seed,
        "config": {
            "model": mcfg, "vocab": VOCAB, "seq_len": SEQ, "tie_weights": True,
            "base_epochs": cfg["base_epochs"], "base_lr": cfg["base_lr"],
            "chunk": CHUNK, "n_experts": N_EXPERTS, "expert_rank": rank,
            "slice_params": slice_params, "slice_steps": cfg["slice_steps"],
            "slice_lr": SLICE_LR, "slice_weight_decay": SLICE_WD,
            "wrong_offset": WRONG_OFFSET, "tau_rule": "2*max(train_entropy)+0.02",
            "tau": tau, "tau_margin": TAU_MARGIN,
        },
        "params": {
            "base_active": base_params, "slice_params": slice_params,
            "pool_total": pool_params, "total_all": base_params + pool_params,
            "base_share_of_total": base_params / (base_params + pool_params),
            "base_share_without_defreeze": base_params / (base_params + pool_params),
            "pool_share_of_total": pool_params / (base_params + pool_params),
        },
        "base_training": {
            "epochs": cfg["base_epochs"], "lr": cfg["base_lr"],
            "time_s": base_train_time,
            "loss_first": hist[0], "loss_last": hist[-1],
            "history": [round(x, 5) for x in hist],
        },
        "train_eval_base": stA,
        "freeze_eval_base": stB,
        "slice_fit": {
            "time_s": slice_time,
            "mean_base_loss": mean_base_loss, "mean_final_loss": mean_final_loss,
            "mean_base_acc": mean_base_acc, "mean_final_acc": mean_final_acc,
            "worst_final_loss": max(s["final_loss"] for s in per_chunk),
            "best_final_loss": min(s["final_loss"] for s in per_chunk),
            "per_chunk": per_chunk,
        },
        "train_router_check": compact(ev_train),
        "eval_base": compact(ev_base),
        "eval_router": compact(ev_router, trace=True),
        "eval_oracle": compact(ev_oracle),
        "eval_wrong_slices": compact(ev_wrong),
        "eval_random_slices": compact(ev_random),
        "eval_shuffled_keys": compact(ev_shuffled),
        "segments_router": segments,
        "growth_router": growth,
        "tau_grid": tau_grid,
        "generation": gen_rows,
        "criteria": crit,
        "verdict": verdict,
        "time_s": time.time() - t_seed,
        "checkpoint": os.path.relpath(ckpt_path, HERE),
    }
    log(f"  verdict: {verdict}  (failed criteria: {[k for k, v in crit.items() if not v]})  "
        f"time {out['time_s']:.1f}s")
    return out


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scale", choices=list(SCALES.keys()))
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--slice-steps", type=int, default=None)
    args = ap.parse_args()

    scale = args.scale
    cfg = dict(SCALES[scale])
    if args.epochs is not None:
        cfg["base_epochs"] = args.epochs
    if args.slice_steps is not None:
        cfg["slice_steps"] = args.slice_steps
    seeds = [int(s) for s in args.seeds.split(",") if s.strip() != ""]

    torch.set_num_threads(2)
    A = json.load(open(os.path.join(DATA, "train_200.json"), encoding="utf-8"))["token_ids"]
    B = json.load(open(os.path.join(DATA, "freeze_1400.json"), encoding="utf-8"))["token_ids"]
    assert len(A) == 200 and len(B) == 1400, (len(A), len(B))

    try:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(os.path.join(DATA, "tokenizer.json"))
    except Exception as e:
        print("tokenizer load failed:", e)
        tok = None

    log_file = os.path.join(RESULTS, f"exp4_{scale}_run.log")
    with open(log_file, "w", encoding="utf-8") as f:
        f.write("")

    t_all = time.time()
    seeds_out = {}
    for s in seeds:
        seeds_out[f"seed_{s}"] = run_seed(scale, cfg, s, A, B, tok, log_file=log_file)

    # summary ---------------------------------------------------------------
    summary = {}
    for s, r in seeds_out.items():
        summary[s] = {
            "verdict": r["verdict"],
            "base_train_ppl": r["train_eval_base"]["ppl"],
            "freeze_base_ppl": r["freeze_eval_base"]["ppl"],
            "tau": r["config"]["tau"],
            "router_ppl": r["eval_router"]["final"]["ppl"],
            "router_acc": r["eval_router"]["final"]["acc"],
            "router_routed": r["eval_router"]["n_routed"],
            "router_defrozen": r["eval_router"]["n_defrozen"],
            "router_active_final": r["eval_router"]["final_active_params"],
            "router_ret_owner_acc": r["eval_router"].get("retrieval_owner_acc"),
            "oracle_ppl": r["eval_oracle"]["final"]["ppl"],
            "oracle_acc": r["eval_oracle"]["final"]["acc"],
            "wrong_ppl": r["eval_wrong_slices"]["final"]["ppl"],
            "random_ppl": r["eval_random_slices"]["final"]["ppl"],
            "shuffled_keys_ppl": r["eval_shuffled_keys"]["final"]["ppl"],
            "train_router_routed": r["train_router_check"]["n_routed"],
            "train_router_ppl": r["train_router_check"]["final"]["ppl"],
            "gen_base_matches": sum(g["base_matches"] for g in r["generation"]),
            "gen_freeze_matches": sum(g["freeze_matches"] for g in r["generation"]),
            "gen_total": sum(g["n_new"] for g in r["generation"]),
            "time_s": r["time_s"],
        }

    all_pass = all(r["verdict"] == "PASS" for r in seeds_out.values())
    result = {
        "experiment": "exp4_defreeze",
        "scale": scale,
        "description": "Growable Anthracite: BASE trained on 200 tokens, Freeze vector index from 1400 tokens, auto-router defreezes low-rank expert slices; active params grow at inference.",
        "data": {"train": "data/train_200.json", "freeze": "data/freeze_1400.json",
                 "tokenizer": "data/tokenizer.json", "vocab": VOCAB},
        "config": {
            "model": cfg["model"], "base_epochs": cfg["base_epochs"], "base_lr": cfg["base_lr"],
            "rank": cfg["rank"], "slice_steps": cfg["slice_steps"], "slice_lr": SLICE_LR,
            "chunk": CHUNK, "n_experts": N_EXPERTS, "wrong_offset": WRONG_OFFSET,
            "tau_rule": "2*max(train_entropy)+0.02", "tau_margin": TAU_MARGIN,
            "seeds": seeds, "gen_windows": GEN_WINDOWS,
        },
        "total_time_s": time.time() - t_all,
        "all_pass": all_pass,
        "summary": summary,
        "seeds": seeds_out,
    }
    out_path = os.path.join(RESULTS, f"exp4_{scale}_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    print(f"\nSaved: {out_path}")
    print(f"ALL PASS ({scale}): {all_pass}  total time {result['total_time_s']:.1f}s")


if __name__ == "__main__":
    main()
