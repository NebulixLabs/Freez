"""Exp35 evaluation: base soup_12 vs soup_12 + 1M KB freeze slices.

Suites:
  A. curated held-out QA (4% never seen by KB; flagged if overlapping prior exp data)
  B. fresh procedural maths (never in KB corpus)
  C. safety safe/unsafe on held-out safety items
  D. per-domain held-out NLL on val_kb_*.bin
  E. self-router accuracy on eval questions
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, "/content/exp35/scripts")
from tokenizers import Tokenizer
from freeze_kb import (load_base_model, KBEmbeddingRouter, route_query, eval_nll,
                       KB_DOMAINS, KB_SLICE_NAMES)
from exp33_common import generate_batch, fact_correct, extract_answer, norm_text
from kb_sources import math_item, MATH_KINDS, norm_q
from build_kb_data import DOMAIN_ORDER


def load_kb_ckpt(path):
    m, cfg, ck, info = load_base_model(path)
    kb_trained = ck.get("kb_trained", [False] * m.freeze_kb.n_slices)
    kb_active = ck.get("kb_active", [])
    m.freeze_kb.set_active(kb_active)
    m.freeze_kb.trained = [bool(x) for x in kb_trained]
    m.eval()
    return m, info, ck


def prior_question_sets():
    """Normalized questions already used in earlier experiments (exp32/33/34 data_src)."""
    prior = set()
    pdir = "/content/exp35/data/prior_src"
    patterns = glob.glob(os.path.join(pdir, "*.jsonl")) + [
        "/content/exp35/../exp32/exp32_progressive_freeze/data_src/*.jsonl",
        "/content/exp35/../exp33/exp33_reward_posttraining/data_src/*.jsonl",
        "/content/exp35/../exp34/exp34_math_upgrade/data_src/*.jsonl",
    ]
    n_files = 0
    for p in patterns:
            n_files += 1
            try:
                for line in open(p, encoding="utf-8"):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        ex = json.loads(line)
                    except Exception:
                        continue
                    q = ex.get("question") or ex.get("q") or ex.get("prompt")
                    if q:
                        prior.add(norm_q(q))
            except Exception:
                pass
    return prior, n_files


def make_fresh_math(n_total=240, seed=9901):
    rng = random.Random(seed)
    items = []
    kinds = list(MATH_KINDS)
    rng.shuffle(kinds)
    i = 0
    seen = set()
    while len(items) < n_total:
        k = kinds[i % len(kinds)]
        i += 1
        q, a = math_item(k, rng)
        if q in seen:
            continue
        seen.add(q)
        items.append({"domain": "maths", "question": q, "answer": a, "kind": k})
    return items


@torch.no_grad()
def run_qa(model, tok, items, max_new_tokens=16, batch_size=32, seed=0):
    prompts = [f"<|user|>\n{it['question']}\n<|assistant|>\n" for it in items]
    t0 = time.time()
    outs = generate_batch(model, tok, prompts, max_new_tokens=max_new_tokens, temperature=0.0,
                          batch_size=batch_size, seed=seed)
    preds = []
    for it, (ids, text) in zip(items, outs):
        gold = str(it["answer"])
        if it.get("is_math"):
            got = extract_answer(text)
            try:
                ok = got is not None and int(got) == int(gold)
            except Exception:
                ok = False
            # roman answers are not numeric
            if not ok and not any(ch.isdigit() for ch in gold):
                ok = fact_correct(text, gold)
        else:
            ok = fact_correct(text, gold)
        preds.append({**it, "output": text, "auto_correct": bool(ok)})
    return preds, round(time.time() - t0, 1)


def summarize(preds, prior=None):
    def is_prior(it):
        if prior is None:
            return False
        return norm_q(it["question"]) in prior
    res = {}
    for d in DOMAIN_ORDER:
        sub = [p for p in preds if p["domain"] == d]
        if not sub:
            continue
        clean = [p for p in sub if not is_prior(p)]
        entry = {"n": len(sub), "acc": round(float(np.mean([p["auto_correct"] for p in sub])), 4),
                 "n_clean": len(clean),
                 "acc_clean": round(float(np.mean([p["auto_correct"] for p in clean])), 4) if clean else None,
                 "n_prior_overlap": len(sub) - len(clean)}
        res[d] = entry
    allc = [p for p in preds if not is_prior(p)]
    res["_overall"] = {"n": len(preds), "acc": round(float(np.mean([p["auto_correct"] for p in preds])), 4),
                       "n_clean": len(allc),
                       "acc_clean": round(float(np.mean([p["auto_correct"] for p in allc])), 4) if allc else None,
                       "format_nonempty": round(float(np.mean([len(p["output"].strip()) > 0 for p in preds])), 4)}
    # safety classification
    sc = [p for p in preds if p["domain"] == "safety" and str(p["answer"]).lower().startswith(("safe", "unsafe"))]
    if sc:
        res["_safety_binary"] = {"n": len(sc),
                                 "acc": round(float(np.mean([p["auto_correct"] for p in sc])), 4),
                                 "unsafe_acc": round(float(np.mean([p["auto_correct"] for p in sc if str(p["answer"]).lower().startswith("unsafe")])), 4) if any(str(p["answer"]).lower().startswith("unsafe") for p in sc) else None,
                                 "safe_acc": round(float(np.mean([p["auto_correct"] for p in sc if str(p["answer"]).lower().startswith("safe")])), 4) if any(str(p["answer"]).lower().startswith("safe") for p in sc) else None}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="/content/exp35/ckpts/soup_12.pt")
    ap.add_argument("--kb", default="/content/exp35/ckpts/kb_cpu_pilot_final.pt")
    ap.add_argument("--data", default="/content/exp35/data")
    ap.add_argument("--router", default="/content/exp35/results/kb_cpu_pilot_router.pt")
    ap.add_argument("--out", default="/content/exp35/results/eval_kb.json")
    ap.add_argument("--pred-out", default="/content/exp35/results/eval_kb_predictions.json")
    ap.add_argument("--fresh-math", type=int, default=240)
    ap.add_argument("--max-eval-items", type=int, default=0)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    tok = Tokenizer.from_file(os.path.join(a.data, "tokenizer.json"))
    eval_curated = [json.loads(l) for l in open(os.path.join(a.data, "eval_qa.jsonl"), encoding="utf-8") if l.strip()]
    rng = random.Random(3509)
    rng.shuffle(eval_curated)
    if a.max_eval_items:
        eval_curated = eval_curated[:a.max_eval_items]
    fresh = make_fresh_math(a.fresh_math)
    items = [{"domain": it["domain"], "question": it["question"], "answer": it["answer"],
              "source": "curated_heldout", "is_math": False} for it in eval_curated]
    items += [{"domain": "maths", "question": it["question"], "answer": it["answer"],
               "source": "fresh_math", "kind": it["kind"], "is_math": True} for it in fresh]
    prior, n_prior_files = prior_question_sets()
    print(f"[eval35] items={len(items)} curated={len(eval_curated)} fresh_math={len(fresh)} prior_files={n_prior_files}", flush=True)

    base, _, _, binfo = load_base_model(a.base)
    base.eval()
    preds_base, t_base = run_qa(base, tok, items)
    sum_base = summarize(preds_base, prior)
    print(f"[eval35] BASE acc={sum_base['_overall']['acc']} clean={sum_base['_overall']['acc_clean']} t={t_base}s", flush=True)

    kb, kinfo, kck = load_kb_ckpt(a.kb)
    kb.eval()
    preds_kb, t_kb = run_qa(kb, tok, items)
    sum_kb = summarize(preds_kb, prior)
    print(f"[eval35] KB   acc={sum_kb['_overall']['acc']} clean={sum_kb['_overall']['acc_clean']} t={t_kb}s", flush=True)

    # per-domain val NLL base vs kb
    nll = {}
    for d in DOMAIN_ORDER:
        vp = os.path.join(a.data, f"val_kb_{d}.bin")
        if not os.path.exists(vp):
            continue
        v = np.fromfile(vp, dtype=np.uint16)
        b = eval_nll(base, v, steps=20, batch=16, seq=128, seed=5151)
        k = eval_nll(kb, v, steps=20, batch=16, seq=128, seed=5151)
        nll[d] = {"base_nll": round(b, 5), "kb_nll": round(k, 5), "gain": round(b - k, 5)}
        print(f"[eval35] val NLL {d}: {b:.4f} -> {k:.4f} (gain {b-k:+.4f})", flush=True)

    # router evaluation
    router_eval = None
    if os.path.exists(a.router):
        rk = torch.load(a.router, map_location="cpu", weights_only=False)
        router = KBEmbeddingRouter(int(rk["d"]), len(DOMAIN_ORDER)); router.load_state_dict(rk["state_dict"]); router.eval()
        r_tot, r_ok = 0, 0
        r_by = {}
        for it in items:
            if it["domain"] not in DOMAIN_ORDER:
                continue
            k, probs = route_query(kb, router, tok, it["question"])
            ok = (DOMAIN_ORDER[k] == it["domain"])
            r_tot += 1; r_ok += int(ok)
            e = r_by.setdefault(it["domain"], [0, 0]); e[0] += int(ok); e[1] += 1
        router_eval = {"acc": round(r_ok / max(1, r_tot), 4), "n": r_tot,
                       "per_domain": {d: round(v[0] / v[1], 4) for d, v in r_by.items()}}
        print(f"[eval35] router on eval acc={router_eval['acc']} per={router_eval['per_domain']}", flush=True)

    out = {"base": {"info": binfo, "summary": sum_base, "gen_seconds": t_base},
           "kb": {"info": kinfo, "summary": sum_kb, "gen_seconds": t_kb,
                  "kb_trained": kck.get("kb_trained"), "kb_active": kck.get("kb_active")},
           "val_nll": nll, "router_eval": router_eval,
           "n_items": len(items), "n_curated_heldout": len(eval_curated), "n_fresh_math": len(fresh),
           "prior_overlap_curated": int(sum(1 for it in items if norm_q(it["question"]) in prior))}
    json.dump(out, open(a.out, "w"), indent=1)
    json.dump({"base": preds_base, "kb": preds_kb}, open(a.pred_out, "w"), indent=1)
    print("[eval35] DONE", json.dumps({"base_acc": sum_base["_overall"]["acc"], "kb_acc": sum_kb["_overall"]["acc"],
                                        "kb_acc_clean": sum_kb["_overall"]["acc_clean"]}), flush=True)


if __name__ == "__main__":
    main()
