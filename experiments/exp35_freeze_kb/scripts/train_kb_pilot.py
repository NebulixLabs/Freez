"""Exp35 CPU pilot: attach 1M frozen KB slices to pf_11m (soup_12), train the self-router,
then for each domain slice defrost -> train on its routed 50M-corpus shard -> re-freeze."""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from freeze_kb import (load_base_model, save_kb_checkpoint, KBEmbeddingRouter, train_router,
                       defrost_and_train, KB_DOMAINS, KB_SLICE_NAMES, route_query)
from kb_sources import math_item, MATH_KINDS, norm_q
from build_kb_data import make_pools, fetch_tables, DOMAIN_ORDER


def build_router_data(pools, seed=3502, n_train_per_domain=1600, n_test_per_domain=600):
    rng = random.Random(seed)
    train, test = [], []
    dom_idx = {d: i for i, d in enumerate(DOMAIN_ORDER)}
    for d in DOMAIN_ORDER:
        if d == "maths":
            # maths questions are procedural; make disjoint train/test sets
            seen_t = set(); c = 0
            while c < n_train_per_domain:
                q, a = math_item(rng.choice(MATH_KINDS), rng)
                if q in seen_t:
                    continue
                seen_t.add(q); train.append((q, dom_idx[d])); c += 1
            seen_e = set(); c = 0
            while c < n_test_per_domain:
                q, a = math_item(rng.choice(MATH_KINDS), rng)
                if q in seen_e or q in seen_t:
                    continue
                seen_e.add(q); test.append((q, dom_idx[d])); c += 1
            continue
        train_items = [it for it in pools[d] if not it[3]]
        test_items = [it for it in pools[d] if it[3]]
        rng.shuffle(train_items)
        tr = train_items[:n_train_per_domain]
        te = train_items[n_train_per_domain:n_train_per_domain + n_test_per_domain] + test_items
        for it in tr:
            train.append((it[0], dom_idx[d]))
        for it in te:
            test.append((it[0], dom_idx[d]))
    return train, test


@torch.no_grad()
def eval_router(model, router, items, tok):
    router.eval()
    emb = model.tok.weight
    correct = 0
    conf = np.zeros((len(DOMAIN_ORDER), len(DOMAIN_ORDER)), dtype=int)
    for q, y in items:
        ids = tok.encode(q, add_special_tokens=False).ids or [1]
        ids_t = torch.tensor([ids], dtype=torch.long)
        feats = router.features(ids_t, emb, torch.ones_like(ids_t, dtype=torch.bool))
        pred = int(router(feats).argmax(-1).item())
        correct += int(pred == y)
        conf[y, pred] += 1
    n = max(1, len(items))
    per = {}
    for i, d in enumerate(DOMAIN_ORDER):
        m = conf[i].sum()
        per[d] = round(float(conf[i, i] / m), 3) if m else None
    return {"acc": round(correct / n, 4), "n": len(items), "per_domain": per,
            "confusion": conf.tolist(), "labels": DOMAIN_ORDER}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/content/exp35/ckpts/soup_12.pt")
    ap.add_argument("--data", default="/content/exp35/data")
    ap.add_argument("--data-src", default="/content/exp35/data_src")
    ap.add_argument("--raw", default="/content/exp35/data/raw_tables")
    ap.add_argument("--out-dir", default="/content/exp35/results")
    ap.add_argument("--ckpt-dir", default="/content/exp35/ckpts")
    ap.add_argument("--tag", default="kb_cpu_pilot")
    ap.add_argument("--steps-per-slice", type=int, default=60)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--router-steps", type=int, default=300)
    ap.add_argument("--time-budget-min", type=float, default=45.0)
    ap.add_argument("--domains", default="all")
    ap.add_argument("--seed", type=int, default=3503)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    os.makedirs(a.ckpt_dir, exist_ok=True)
    torch.set_num_threads(a.threads)
    t_start = time.time()
    model, cfg, ck, info = load_base_model(a.ckpt)
    tok = Tokenizer.from_file(os.path.join(a.data, "tokenizer.json"))
    print(f"[kb-train] base={info['base_params']} kb={info['kb_params']} total={info['total_params']} "
          f"ranks={info['kb_ranks']}", flush=True)

    # ---------------- router (self-routing over frozen token embeddings)
    rc, elements = fetch_tables(a.raw)
    pools, bad, files, cur_stats, dedup_stats, heldout_eval = make_pools(a.data_src, rc, elements)
    train_items, test_items = build_router_data(pools, seed=a.seed)
    print(f"[kb-train] router samples train={len(train_items)} test={len(test_items)}", flush=True)
    rng = np.random.default_rng(a.seed)
    enc = [tok.encode(q, add_special_tokens=False).ids or [1] for q, _ in train_items]
    samples = [(ids, y) for ids, (_, y) in zip(enc, train_items)]
    router = KBEmbeddingRouter(int(model.d), len(DOMAIN_ORDER))
    t0 = time.time()
    train_router(model, router, samples, steps=a.router_steps, lr=5e-3, batch=256, seed=a.seed)
    r_train = eval_router(model, router, train_items, tok)
    r_test = eval_router(model, router, test_items, tok)
    print(f"[kb-router] train_acc={r_train['acc']} test_acc={r_test['acc']} per={r_test['per_domain']} "
          f"elapsed={time.time()-t0:.1f}s", flush=True)
    torch.save({"state_dict": router.state_dict(), "d": model.d, "labels": DOMAIN_ORDER,
                "train_acc": r_train["acc"], "test_acc": r_test["acc"]}, os.path.join(a.out_dir, f"{a.tag}_router.pt"))
    json.dump({"train": r_train, "test": r_test}, open(os.path.join(a.out_dir, f"{a.tag}_router_eval.json"), "w"), indent=1)

    # ---------------- per-slice defrost -> train -> re-freeze
    if a.domains == "all":
        doms = list(enumerate(DOMAIN_ORDER))
    else:
        want = [x.strip() for x in a.domains.split(",") if x.strip()]
        doms = [(DOMAIN_ORDER.index(x), x) for x in want]
    slices = []
    for k, d in doms:
        elapsed_min = (time.time() - t_start) / 60.0
        remain = a.time_budget_min - elapsed_min
        if remain <= 0.5:
            print(f"[kb-train] time budget reached before slice {d}; stopping", flush=True)
            break
        ids = np.fromfile(os.path.join(a.data, f"kb_{d}.bin"), dtype=np.uint16)
        vids = np.fromfile(os.path.join(a.data, f"val_kb_{d}.bin"), dtype=np.uint16)
        # keep this slice inside its share of remaining time (leave room for later slices)
        share = remain / max(1, len(doms) - len(slices))
        budget_s = max(30.0, min(remain * 60.0, max(share * 60.0 * 1.6, 45.0)))
        print(f"[kb-train] slice {k} ({d}): tokens_available={len(ids):,} steps={a.steps_per_slice} "
              f"time_cap={budget_s:.0f}s", flush=True)
        st = defrost_and_train(model, k, ids, steps=a.steps_per_slice, batch=a.batch, seq=a.seq,
                               lr=a.lr, val_ids=vids, seed=a.seed + 31 * k, log_every=20,
                               time_budget_s=budget_s, max_eval_steps=20)
        st["corpus_tokens"] = int(len(ids))
        st["tokens_seen_pct_of_corpus"] = round(100.0 * st["tokens"] / max(1, len(ids)), 4)
        slices.append(st)
        out = {"slices": slices, "router_test": r_test, "router_train": r_train,
               "elapsed_s": round(time.time() - t_start, 1), "tag": a.tag,
               "steps_per_slice": a.steps_per_slice, "batch": a.batch, "seq": a.seq, "lr": a.lr,
               "base": info}
        json.dump(out, open(os.path.join(a.out_dir, f"{a.tag}_train.json"), "w"), indent=1)
        save_kb_checkpoint(os.path.join(a.ckpt_dir, f"{a.tag}_ckpt.pt"), model,
                           extra={"train_stats": {"slices": slices}, "tag": a.tag})
        print(f"[kb-train] saved checkpoint after slice {d}", flush=True)

    # final checkpoint (only keep KB slices that were trained active; others inactive & zero)
    for k in range(model.freeze_kb.n_slices):
        if not model.freeze_kb.trained[k]:
            model.freeze_kb.deactivate(k)
    save_kb_checkpoint(os.path.join(a.ckpt_dir, f"{a.tag}_final.pt"), model,
                       extra={"train_stats": {"slices": slices}, "tag": a.tag})
    summary = {"slices": [{k: v for k, v in s.items() if k != "history"} for s in slices],
               "router_test": r_test, "router_train": r_train,
               "total_tokens_trained": int(sum(s["tokens"] for s in slices)),
               "total_steps": int(sum(s["steps_done"] for s in slices)),
               "elapsed_s": round(time.time() - t_start, 1), "tag": a.tag,
               "steps_per_slice": a.steps_per_slice, "batch": a.batch, "seq": a.seq, "lr": a.lr,
               "base": info}
    json.dump(summary, open(os.path.join(a.out_dir, f"{a.tag}_train.json"), "w"), indent=1)
    print("[kb-train] DONE", json.dumps({k: summary[k] for k in ("total_tokens_trained", "total_steps", "elapsed_s")}), flush=True)


if __name__ == "__main__":
    main()
