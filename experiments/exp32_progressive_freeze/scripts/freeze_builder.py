"""Assemble the 50M-token Freeze knowledge corpus from subagent-authored JSONL data.

The factual content (questions, answers, domains) comes from the curated JSONL files in
data_src/, authored directly by subagents. This module does NOT invent facts or procedural
problems; it only loads, validates, wraps in the chat template, shuffles/cycles, and tokenizes
the authored corpus to the requested token budget.
"""
import glob, json, os, time
import numpy as np

BATCH_PREFIXES = [
    "", "Answer concisely. ", "Knowledge question: ", "Give a short factual answer. ",
    "From general world knowledge, ",
]


def load_curated(data_src):
    paths = sorted(glob.glob(os.path.join(data_src, "*.jsonl")))
    items, bad = [], 0
    for p in paths:
        with open(p, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    ex = json.loads(line)
                    q = str(ex["question"]).strip(); a = str(ex["answer"]).strip()
                    d = str(ex.get("domain", "general")).strip()
                    if len(q) < 4 or len(a) < 1:
                        bad += 1; continue
                    items.append({"domain": d, "question": q, "answer": a, "src": os.path.basename(p)})
                except Exception:
                    bad += 1
    # exact-question de-dup
    seen, out = set(), []
    for ex in items:
        key = ex["question"].lower()
        if key in seen:
            continue
        seen.add(key); out.append(ex)
    return out, bad, [os.path.basename(p) for p in paths]


def _wrap(ex, prefix, ans_style):
    q = (prefix + ex["question"]) if prefix else ex["question"]
    a = ex["answer"]
    if ans_style == 0:
        ans = a
    elif ans_style == 1:
        ans = f"Answer: {a}"
    elif ans_style == 2:
        ans = f"{a}."
    else:
        ans = f"The answer is {a}."
    return f"<|user|>\n{q}\n<|assistant|>\n{ans}<|end|>"


def generate_freeze_curated(tok, items, target_tokens, val_tokens=80_000, seed=5032,
                            batch_examples=1024, heldout_frac=0.04, max_seconds=None):
    rng = np.random.default_rng(seed)
    t0 = time.time()
    # domain-stratified held-out items for a true unseen-fact probe; never used for training
    heldout = []
    domains = sorted(set(x["domain"] for x in items))
    for d in domains:
        ds = [x for x in items if x["domain"] == d]
        n = max(1, int(round(len(ds) * heldout_frac))) if len(ds) >= 20 else 0
        if n:
            idx = rng.choice(len(ds), size=n, replace=False)
            heldout.extend(ds[int(i)] for i in idx)
    hq = set(x["question"] for x in heldout)
    train_items = [x for x in items if x["question"] not in hq]

    # validation: 70% seen facts with unseen wrappers, 30% truly held-out facts
    val_chunks, got_val = [], 0
    while got_val < val_tokens:
        texts = []
        for _ in range(batch_examples):
            ex = heldout[int(rng.integers(0, len(heldout)))] if (heldout and rng.random() < 0.30) \
                 else train_items[int(rng.integers(0, len(train_items)))]
            texts.append(_wrap(ex, BATCH_PREFIXES[int(rng.integers(1, len(BATCH_PREFIXES)))], 0))
        encs = tok.encode_batch(texts, add_special_tokens=False)
        for enc in encs:
            arr = np.asarray(enc.ids + [1], dtype=np.uint16)
            take = min(len(arr), val_tokens - got_val)
            val_chunks.append(arr[:take]); got_val += take
            if got_val >= val_tokens:
                break
    val_ids = np.concatenate(val_chunks).astype(np.uint16)

    chunks, got = [], 0
    n_examples = 0
    dom_examples = {}
    order = rng.permutation(len(train_items))
    ptr = 0; cycle = 0
    while got < target_tokens:
        texts, doms = [], []
        for _ in range(batch_examples):
            if ptr >= len(order):
                ptr = 0; cycle += 1; order = rng.permutation(len(train_items))
            ex = train_items[int(order[ptr])]; ptr += 1
            # cycle prefix/answer style deterministically over cycles to cover all styles
            prefix = BATCH_PREFIXES[(cycle + int(rng.integers(0, len(BATCH_PREFIXES)))) % len(BATCH_PREFIXES)]
            style = (cycle + int(rng.integers(0, 4))) % 4
            texts.append(_wrap(ex, prefix, style)); doms.append(ex["domain"])
        encs = tok.encode_batch(texts, add_special_tokens=False)
        for enc, d in zip(encs, doms):
            arr = np.asarray(enc.ids + [1], dtype=np.uint16)
            take = min(len(arr), target_tokens - got)
            chunks.append(arr[:take]); got += take; n_examples += 1
            dom_examples[d] = dom_examples.get(d, 0) + 1
            if got >= target_tokens:
                break
        if (got // 5_000_000) != ((got - batch_examples * 20) // 5_000_000):
            print(f"  [freeze] {got/1e6:.1f}M tokens examples={n_examples:,} cycles={cycle} elapsed={time.time()-t0:.0f}s", flush=True)
        if max_seconds and time.time() - t0 > max_seconds:
            break
    ids = np.concatenate(chunks).astype(np.uint16)
    meta = {
        "source": "subagent-authored curated JSONL QA (data_src/*.jsonl), tokenized and cycled",
        "authored_items": len(items), "train_items": len(train_items), "heldout_facts": len(heldout),
        "heldout_items": heldout, "train_item_count": len(train_items),
        "target_tokens": int(target_tokens), "actual_tokens": int(len(ids)), "val_tokens": int(len(val_ids)),
        "examples_tokenized": int(n_examples), "cycles_over_authored_items": int(cycle),
        "domain_examples": dom_examples, "seed": seed, "elapsed_s": round(time.time() - t0, 1),
        "format": "<|user|>\\n[optional prefix + question]\\n<|assistant|>\\n[answer or Answer: answer]<|end|>",
        "wrappers": BATCH_PREFIXES, "answer_styles": ["raw", "Answer: ", "raw.", "The answer is "],
        "note": "Facts/questions were authored by subagents; Python only formats, cycles and tokenizes them. Held-out facts are excluded from training."
    }
    return ids, val_ids, meta
