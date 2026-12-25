"""Exp35 KB corpus builder: exactly 50,000,000 tokens across 7 domain slices.

Domains / slice budgets (tokens):
  maths 20,000,000 | science 9,000,000 | geography 8,000,000 | india 6,000,000
  history 3,000,000 | safety 2,000,000 | general 2,000,000   -> 50,000,000 total
Slice 8 (reserve) has no corpus.

Sources: subagent-authored curated JSONL (data_src), Colab-fetched tables
(restcountries, periodic table), a verified India states/UT table, hand-verified
safety items, and a procedural maths generator with exact answers.
Held-out curated items (4% per domain) and fresh procedural items form eval_qa.jsonl
and the per-domain val bins; they are excluded from the 50M train corpus.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
from collections import Counter

import numpy as np
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kb_sources import (load_curated, norm_q, MATH_KINDS, math_item, restcountries_items,
                        element_items, india_table_items, safety_extra_items, clean_name)

BUDGETS = {"science": 9_000_000, "india": 6_000_000, "geography": 8_000_000,
           "history": 3_000_000, "maths": 20_000_000, "safety": 2_000_000,
           "general": 2_000_000}
DOMAIN_ORDER = ["science", "india", "geography", "history", "maths", "safety", "general"]
TOTAL = sum(BUDGETS.values())
VAL_TOKENS = 50_000

PREFIXES = ["", "", "Answer briefly. ", "Short answer: ", "Q: ", "Knowledge question: ", "Quick quiz: "]
ANS_STYLES = 4


def wrap(q, a, prefix, style):
    qq = (prefix + q) if prefix else q
    if style == 0:
        ans = a
    elif style == 1:
        ans = f"Answer: {a}"
    elif style == 2:
        ans = a if a.endswith((".", "!", "?")) else a + "."
    else:
        ans = f"The answer is {a}" if a.endswith(".") else f"The answer is {a}."
    return f"<|user|>\n{qq}\n<|assistant|>\n{ans}<|end|>"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def fetch_json(url, tries=4, timeout=30):
    import requests
    last = None
    for i in range(tries):
        try:
            r = requests.get(url, timeout=timeout, headers={"User-Agent": "AnthraciteResearch/1.0"})
            r.raise_for_status()
            return r.json()
        except Exception as e:
            last = e
            time.sleep(2 + 3 * i)
    raise RuntimeError(f"fetch failed {url}: {last}")


def fetch_tables(raw_dir):
    os.makedirs(raw_dir, exist_ok=True)
    rc_path = os.path.join(raw_dir, "restcountries.json")
    el_path = os.path.join(raw_dir, "elements.json")
    if os.path.exists(rc_path):
        rc = json.load(open(rc_path, encoding="utf-8"))
    else:
        # restcountries v3.1 was deprecated in 2026 and now requires an API key;
        # mledoze/countries is the open dataset it was built from (same field names).
        url = "https://raw.githubusercontent.com/mledoze/countries/master/countries.json"
        rc = fetch_json(url)
        json.dump(rc, open(rc_path, "w", encoding="utf-8"))
    if os.path.exists(el_path):
        el = json.load(open(el_path, encoding="utf-8"))
    else:
        el = fetch_json("https://raw.githubusercontent.com/Bowserinator/Periodic-Table-JSON/master/PeriodicTableJSON.json")
        json.dump(el, open(el_path, "w", encoding="utf-8"))
    return rc, el.get("elements", el if isinstance(el, list) else [])


def make_pools(data_src, rc, elements, holdout_frac=0.04, seed=3501):
    """Return pools[domain] = list of (q, a, kind, heldout_flag), plus curated stats."""
    curated, bad, files = load_curated(data_src)
    rng = random.Random(seed)
    by_dom = {d: [] for d in DOMAIN_ORDER}
    unknown = Counter()
    for ex in curated:
        d = ex["domain"]
        if d not in by_dom:
            unknown[d] += 1
            continue
        by_dom[d].append(ex)
    pools = {d: [] for d in DOMAIN_ORDER}
    heldout_eval = []
    cur_stats = {}
    for d in DOMAIN_ORDER:
        items = by_dom[d]
        idx = list(range(len(items)))
        rng.shuffle(idx)
        n_hold = max(1, int(round(len(items) * holdout_frac))) if len(items) >= 20 else 0
        hold = set(idx[:n_hold])
        for i, ex in enumerate(items):
            is_hold = i in hold
            pools[d].append((ex["question"], ex["answer"], "curated:" + (ex.get("sub") or d), is_hold))
            if is_hold:
                heldout_eval.append({"domain": d, "question": ex["question"], "answer": ex["answer"],
                                     "source": "curated_heldout"})
        cur_stats[d] = {"curated": len(items), "curated_heldout": n_hold, "files": files}
    # table pools (all train, marked heldout False)
    for q, a, k in element_items(elements):
        pools["science"].append((q, a, "element:" + k, False))
    for q, a, k in restcountries_items(rc):
        pools["geography"].append((q, a, "country:" + k, False))
    for q, a, k in india_table_items():
        pools["india"].append((q, a, "india_table:" + k, False))
    for q, a, k in safety_extra_items():
        pools["safety"].append((q, a, "safety_extra:" + k, False))
    # dedup each pool by normalized question (first wins; curated first)
    dedup_stats = {}
    for d in DOMAIN_ORDER:
        if d == "maths":
            dedup_stats[d] = {"pool": 0}
            continue
        seen, out = set(), []
        dropped = 0
        for it in pools[d]:
            k = norm_q(it[0])
            if k in seen:
                dropped += 1
                continue
            seen.add(k)
            out.append(it)
        pools[d] = out
        dedup_stats[d] = {"pool": len(out), "dropped_dup_questions": dropped}
    return pools, bad, files, cur_stats, dedup_stats, heldout_eval


def domain_token_stream(domain, pool, budget, tok, rng, val=False, seen_math=None):
    """Yield formatted docs forever (pool) or fresh unique maths (maths)."""
    if domain == "maths":
        while True:
            kind = rng.choice(MATH_KINDS)
            q, a = math_item(kind, rng)
            kq = norm_q(q) + "|" + a
            if seen_math is not None and kq in seen_math:
                continue
            if seen_math is not None:
                seen_math.add(kq)
            variant = rng.randrange(len(PREFIXES) * ANS_STYLES)
            yield wrap(q, a, PREFIXES[variant // ANS_STYLES], variant % ANS_STYLES), q, "math:" + kind
    else:
        train_pool = [it for it in pool if not it[3]]
        hold_pool = [it for it in pool if it[3]]
        use_pool = hold_pool if (val and hold_pool) else train_pool
        if not use_pool:
            raise RuntimeError(f"empty pool for domain {domain!r} (val={val})")
        nvar = len(PREFIXES) * ANS_STYLES
        while True:
            order = list(range(len(use_pool)))
            rng.shuffle(order)
            vbase = rng.randrange(nvar) if val else 0
            for ci in order:
                q, a, kind, _ = use_pool[ci]
                for v in range(nvar):
                    variant = (vbase + v) % nvar
                    yield wrap(q, a, PREFIXES[variant // ANS_STYLES], variant % ANS_STYLES), q, kind


def build_domain(domain, pool, budget, val_tokens, tok, seed, heldout_seen, seen_math):
    rng = random.Random(seed)
    t0 = time.time()
    B = 1024
    gen = domain_token_stream(domain, pool, budget, tok, rng, val=False, seen_math=seen_math)
    chunks = []
    got = 0
    docs = 0
    qlens = []
    kind_counts = Counter()
    last_pct = 0
    while got < budget:
        texts, qs, kinds = [], [], []
        for _ in range(B):
            t, q, k = next(gen)
            texts.append(t); qs.append(q); kinds.append(k)
        encs = tok.encode_batch(texts, add_special_tokens=False)
        for enc, q, k in zip(encs, qs, kinds):
            arr = np.asarray(enc.ids + [1], dtype=np.uint16)
            if len(arr) > 512:
                arr = arr[:512]
            take = min(len(arr), budget - got)
            chunks.append(arr[:take])
            got += take
            docs += 1
            kind_counts[k.split(":")[0]] += 1
            if docs % 97 == 1:
                qlens.append(len(tok.encode(q, add_special_tokens=False).ids))
            if got >= budget:
                break
        pct = int(got * 100 / budget)
        if pct >= last_pct + 20:
            last_pct = pct - pct % 20
            print(f"[kb-data] {domain} {got/1e6:.1f}M/{budget/1e6:.1f}M tokens docs={docs:,} "
                  f"elapsed={time.time()-t0:.0f}s", flush=True)
    ids = np.concatenate(chunks).astype(np.uint16)
    assert len(ids) == budget, (len(ids), budget)
    qlens = np.array(qlens if qlens else [0])
    stats = {"train_tokens": int(len(ids)), "docs": int(docs), "elapsed_s": round(time.time() - t0, 1),
             "kinds": dict(kind_counts), "q_tokens_sample_n": int(len(qlens)),
             "q_tokens_median": float(np.median(qlens)), "q_tokens_mean": round(float(qlens.mean()), 2),
             "q_tokens_pct_le5": round(float((qlens <= 5).mean()) * 100, 1),
             "q_tokens_pct_le7": round(float((qlens <= 7).mean()) * 100, 1)}
    # validation bin from held-out curated items / fresh procedural items (never in train)
    vrng = random.Random(seed + 7777)
    vseen = set() if domain == "maths" else None
    vgen = domain_token_stream(domain, pool, val_tokens, tok, vrng, val=True, seen_math=vseen)
    vchunks, vgot, vdocs = [], 0, 0
    while vgot < val_tokens:
        texts = [next(vgen)[0] for _ in range(256)]
        encs = tok.encode_batch(texts, add_special_tokens=False)
        for enc in encs:
            arr = np.asarray(enc.ids + [1], dtype=np.uint16)
            take = min(len(arr), val_tokens - vgot)
            vchunks.append(arr[:take]); vgot += take; vdocs += 1
            if vgot >= val_tokens:
                break
    vids = np.concatenate(vchunks).astype(np.uint16)
    stats["val_tokens"] = int(len(vids)); stats["val_docs"] = int(vdocs)
    return ids, vids, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok", default="/content/exp35/data/tokenizer.json")
    ap.add_argument("--data-src", default="/content/exp35/data_src")
    ap.add_argument("--out", default="/content/exp35/data")
    ap.add_argument("--raw", default="/content/exp35/data/raw_tables")
    ap.add_argument("--seed", type=int, default=3501)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--no-fetch", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    tok = Tokenizer.from_file(a.tok)
    budgets = {d: int(round(v * a.scale)) for d, v in BUDGETS.items()}
    if a.no_fetch:
        rc, elements = [], []
    else:
        rc, elements = fetch_tables(a.raw)
    print(f"[kb-data] tables: countries={len(rc)} elements={len(elements)} budgets={budgets} total={sum(budgets.values()):,}", flush=True)
    pools, bad, files, cur_stats, dedup_stats, heldout_eval = make_pools(a.data_src, rc, elements, seed=a.seed)
    for d in DOMAIN_ORDER:
        print(f"[kb-data] pool {d}: {len(pools[d])} items  curated={cur_stats[d]['curated']} heldout={cur_stats[d]['curated_heldout']}", flush=True)

    meta = {"experiment": "exp35_freeze_kb", "budgets": budgets, "total_tokens": int(sum(budgets.values())),
            "val_tokens_per_domain": VAL_TOKENS, "curated_files": files, "curated_bad_lines": bad,
            "curated_stats": cur_stats, "pool_stats": dedup_stats,
            "tables": {"countries": len(rc), "elements": len(elements)}, "domains": {},
            "note": "Question/answer content authored by subagents (curated) + fetched tables + verified India/safety tables + procedural maths. 4% curated held out entirely from train."}
    all_ids = []
    seen_math = set()
    for i, d in enumerate(DOMAIN_ORDER):
        ids, vids, st = build_domain(d, pools[d], budgets[d], VAL_TOKENS, tok, a.seed + 100 * i, heldout_eval, seen_math)
        p = os.path.join(a.out, f"kb_{d}.bin")
        ids.tofile(p)
        vp = os.path.join(a.out, f"val_kb_{d}.bin")
        vids.tofile(vp)
        st["sha256"] = sha256(p); st["val_sha256"] = sha256(vp)
        st["pool_items"] = len(pools[d]) if d != "maths" else None
        st["unique_math_questions"] = len(seen_math) if d == "maths" else None
        meta["domains"][d] = st
        all_ids.append(ids)
        print(f"[kb-data] DONE {d}: train={len(ids):,} val={len(vids):,} docs={st['docs']:,} "
              f"median_q_tok={st['q_tokens_median']} <=5tok={st['q_tokens_pct_le5']}% kinds={st['kinds']}", flush=True)
    allarr = np.concatenate(all_ids)
    meta["actual_total_tokens"] = int(len(allarr))
    assert len(allarr) == sum(budgets.values())
    apath = os.path.join(a.out, "kb_all.bin")
    allarr.tofile(apath)
    meta["sha256_all"] = sha256(apath)
    with open(os.path.join(a.out, "eval_qa.jsonl"), "w", encoding="utf-8") as f:
        for ex in heldout_eval:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    meta["heldout_eval_items"] = len(heldout_eval)
    meta["build_elapsed_s"] = round(time.time() - t0, 1)
    json.dump(meta, open(os.path.join(a.out, "kb_meta.json"), "w"), indent=1)
    print(f"[kb-data] ALL DONE total={len(allarr):,} heldout_eval={len(heldout_eval)} elapsed={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
