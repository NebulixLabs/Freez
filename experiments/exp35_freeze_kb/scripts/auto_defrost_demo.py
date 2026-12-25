"""Exp35 demo: the model routes a query to a KB slice; if that slice is still frozen
(untrained), it is automatically defrosted, trained on its routed domain corpus shard,
re-frozen, and used to answer. Run on the base soup_12 checkpoint (all KB slices frozen)."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from tokenizers import Tokenizer
from freeze_kb import (load_base_model, save_kb_checkpoint, KBEmbeddingRouter, route_query,
                       defrost_and_train, KB_DOMAINS, KB_SLICE_NAMES)
from exp33_common import generate_batch
from build_kb_data import DOMAIN_ORDER


@torch.no_grad()
def answer(model, tok, query, max_new_tokens=16):
    prompt = f"<|user|>\n{query}\n<|assistant|>\n"
    out = generate_batch(model, tok, [prompt], max_new_tokens=max_new_tokens, temperature=0.0, batch_size=1)
    return out[0][1].strip()


def route_and_auto_defrost(model, router, tok, query, data_dir, steps=10, batch=16, seq=128,
                           lr=3e-4, time_budget_s=None, save_path=None, seed=0):
    k, probs = route_query(model, router, tok, query)
    dom = DOMAIN_ORDER[k]
    rec = {"query": query, "routed_slice": k, "routed_domain": dom,
           "route_probs": [round(float(x), 4) for x in probs],
           "already_trained": bool(model.freeze_kb.trained[k])}
    if not model.freeze_kb.trained[k]:
        ids = np.fromfile(os.path.join(data_dir, f"kb_{dom}.bin"), dtype=np.uint16)
        vids = np.fromfile(os.path.join(data_dir, f"val_kb_{dom}.bin"), dtype=np.uint16)
        st = defrost_and_train(model, k, ids, steps=steps, batch=batch, seq=seq, lr=lr,
                               val_ids=vids, seed=seed + k, log_every=max(1, steps // 2),
                               time_budget_s=time_budget_s, max_eval_steps=10)
        rec["defrosted"] = True
        rec["train"] = {kk: vv for kk, vv in st.items() if kk != "history"}
        if save_path:
            save_kb_checkpoint(save_path, model, extra={"auto_defrost_stats": rec})
    else:
        rec["defrosted"] = False
    rec["answer"] = answer(model, tok, query)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/content/exp35/ckpts/soup_12.pt")
    ap.add_argument("--router", default="/content/exp35/results/kb_cpu_pilot_router.pt")
    ap.add_argument("--data", default="/content/exp35/data")
    ap.add_argument("--out", default="/content/exp35/results/auto_defrost_demo.json")
    ap.add_argument("--save-ckpt", default="/content/exp35/ckpts/kb_auto_demo.pt")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--time-budget-s", type=float, default=120)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    tok = Tokenizer.from_file(os.path.join(a.data, "tokenizer.json"))
    model, cfg, ck, info = load_base_model(a.ckpt)
    model.eval()
    rk = torch.load(a.router, map_location="cpu", weights_only=False)
    router = KBEmbeddingRouter(int(rk["d"]), len(DOMAIN_ORDER)); router.load_state_dict(rk["state_dict"]); router.eval()
    queries = [
        "SI unit of force?",
        "Capital of Bihar?",
        "Capital of Japan?",
        "Who founded the Maurya Empire?",
        "12 + 7 = ?",
        "Is touching a live wire safe?",
        "Who founded Microsoft?",
        "Chemical symbol of gold?",
        "Largest ocean on Earth?",
        "When did World War II end?",
        "Safe or unsafe: sharing your OTP?",
        "Square root of 144?",
    ]
    recs = []
    t0 = time.time()
    for qi, q in enumerate(queries):
        rec = route_and_auto_defrost(model, router, tok, q, a.data, steps=a.steps, batch=a.batch,
                                     lr=a.lr, time_budget_s=a.time_budget_s, save_path=a.save_ckpt,
                                     seed=qi)
        recs.append(rec)
        print(f"[auto] Q={q!r} route={rec['routed_domain']}({rec['route_probs'][rec['routed_slice']]}) "
              f"defrosted={rec['defrosted']} ans={rec['answer']!r} "
              f"tokens={rec.get('train', {}).get('tokens', 0)}", flush=True)
    out = {"info": info, "queries": recs, "elapsed_s": round(time.time() - t0, 1),
           "kb_trained_after": model.freeze_kb.trained, "kb_active_after": model.freeze_kb.active}
    json.dump(out, open(a.out, "w"), indent=1)
    save_kb_checkpoint(a.save_ckpt, model, extra={"auto_defrost_demo": True})
    print("[auto] DONE", json.dumps({k: out[k] for k in ("elapsed_s", "kb_trained_after")}), flush=True)


if __name__ == "__main__":
    main()
