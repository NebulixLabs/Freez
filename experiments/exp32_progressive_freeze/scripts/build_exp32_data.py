"""Exp32 data build: 50M-token Freeze knowledge corpus + 255M-token 9-source mixed LM corpus.

Result on Colab:
  /content/exp32/data/freeze_train.bin   uint16, exactly 50,000,000 tokens
  /content/exp32/data/val_freeze.bin     held-out templates / procedural examples
  /content/exp32/data/train.bin          uint16, 255,000,000 mixed LM tokens
  /content/exp32/data/val_<source>.bin   held-out per-source val bins
  /content/exp32/data/meta.json          provenance, offsets, SHA-256
  /content/exp32/data/freeze_meta.json   freeze corpus provenance / domain counts
"""
import argparse, hashlib, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from tokenizers import Tokenizer
from datasets import load_dataset
from synth_sources import (EXTERNAL, collect_source, gen_synth_tokens, EOS)
from freeze_builder import load_curated, generate_freeze_curated

SOURCE_ORDER = ["freeze", "fineweb", "finemath", "openwebmath", "python", "tinystories",
                "synth_arith", "synth_reason", "synth_code"]
# 255M mixed LM tokens: freeze 76M (29.8%), FineWeb-Edu 64M (25.1%), math 33M (12.9%),
# Python 26M (10.2%), TinyStories 20M (7.8%), synthetic 36M (14.1%).
TARGETS = {
    "freeze": (76_000_000, 80_000),
    "fineweb": (64_000_000, 150_000),
    "finemath": (20_000_000, 120_000),
    "openwebmath": (13_000_000, 120_000),
    "python": (26_000_000, 120_000),
    "tinystories": (20_000_000, 120_000),
    "synth_arith": (14_000_000, 100_000),
    "synth_reason": (12_000_000, 100_000),
    "synth_code": (10_000_000, 80_000),
}
FREEZE_TARGET = 50_000_000
SYNTH = {"synth_arith": (2026, "arith"), "synth_reason": (3026, "reason"), "synth_code": (4026, "code")}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/content/exp32/data")
    ap.add_argument("--tok", default="/content/exp32/data/tokenizer.json")
    ap.add_argument("--data-src", default="/content/exp32/data_src")
    ap.add_argument("--scale", type=float, default=1.0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    tok = Tokenizer.from_file(args.tok)
    # make sure the tokenizer sits inside the data dir for reproducibility
    dst_tok = os.path.join(args.out, "tokenizer.json")
    if os.path.abspath(args.tok) != os.path.abspath(dst_tok):
        import shutil
        shutil.copy(args.tok, dst_tok)

    items, bad_lines, src_files = load_curated(args.data_src)
    if len(items) < 100:
        raise RuntimeError(f"curated subagent data missing/too small: {len(items)} items from {src_files}")
    print(f"[exp32-data] curated_items={len(items)} bad_lines={bad_lines} files={src_files} freeze_target={int(FREEZE_TARGET*args.scale):,}", flush=True)
    ftgt = int(FREEZE_TARGET * args.scale)
    v_freeze_tgt = max(1000, int(TARGETS["freeze"][1] * args.scale))
    ftr, fva, fmeta = generate_freeze_curated(tok, items, ftgt, val_tokens=v_freeze_tgt, seed=5032)
    fmeta["source_files"] = src_files
    ftr.tofile(os.path.join(args.out, "freeze_train.bin"))
    fva.tofile(os.path.join(args.out, "val_freeze.bin"))
    fmeta["sha256_train"] = sha256(os.path.join(args.out, "freeze_train.bin"))
    fmeta["sha256_val"] = sha256(os.path.join(args.out, "val_freeze.bin"))
    json.dump(fmeta, open(os.path.join(args.out, "freeze_meta.json"), "w"), indent=1)
    # a readable preview + the complete curated fact table for auditability
    with open(os.path.join(args.out, "freeze_preview.txt"), "w", encoding="utf-8") as f:
        n = 0
        pos = 0
        while n < 40 and pos < len(ftr):
            chunk = ftr[pos:pos + 96].astype(np.int32).tolist()
            f.write(tok.decode(chunk, skip_special_tokens=False).replace("\n", "\\n")[:700] + "\n---\n")
            pos += 96; n += 1
    with open(os.path.join(args.out, "freeze_facts.tsv"), "w", encoding="utf-8") as f:
        for ex in items:
            f.write(f"{ex['domain']}\t{ex['question']}\t{ex['answer']}\t{ex['src']}\n")
    print(f"[freeze] DONE tokens={len(ftr):,} val={len(fva):,} authored_items={len(items)} domains={fmeta['domain_examples']} elapsed={time.time()-t0:.0f}s", flush=True)

    meta = {
        "tokenizer": args.tok, "vocab_size": 16384,
        "specials": {"<pad>": 0, "<eos>": 1, "<bos>": 2, "<|user|>": 3, "<|assistant|>": 4,
                     "<|system|>": 5, "<|end|>": 6, "<|code|>": 7, "<|/code|>": 8},
        "icl_tokens": {"MARK": 16384, "QUERY": 16385, "VAL0": 16386, "NVAL": 32, "TOTAL_VOCAB": 16418},
        "source_order": SOURCE_ORDER, "sources": {}, "dataset": "9-source mix: 50M Freeze knowledge + FineWeb-Edu + FineMath-3+ + OpenWebMath + codeparrot-clean + TinyStories + synthetic arith/reason/code",
        "freeze_train_tokens": int(len(ftr)), "freeze_meta": "freeze_meta.json",
    }
    combined = []
    offsets = {}
    cur = 0
    for name in SOURCE_ORDER:
        ttr0, tval0 = TARGETS[name]
        ttr, tval = int(ttr0 * args.scale), int(tval0 * args.scale)
        vpath = os.path.join(args.out, f"val_{name}.bin")
        if name == "freeze":
            tr = np.concatenate([ftr, ftr[:max(0, ttr - len(ftr))]]).astype(np.uint16)
            if len(tr) < ttr:
                raise RuntimeError("freeze corpus shorter than target sample")
            tr = tr[:ttr]
            va = fva[:tval]
            meta["sources"]["freeze"] = {"train_tokens": int(len(tr)), "val_tokens": int(len(va)),
                                        "path": "local generated Freeze knowledge corpus", "cfg": None}
        elif name in SYNTH:
            seed, kind = SYNTH[name]
            print(f"[src] {name}: train={ttr:,} val={tval:,}", flush=True)
            tr = gen_synth_tokens(tok, ttr, seed, kind)
            va = gen_synth_tokens(tok, tval, seed + 1, kind)
            meta["sources"][name] = {"train_tokens": int(len(tr)), "val_tokens": int(len(va)),
                                     "path": f"local generator synth_{kind}", "cfg": None}
        else:
            print(f"[src] {name}: train={ttr:,} val={tval:,}", flush=True)
            spec = EXTERNAL[name]
            ds = load_dataset(spec["path"], spec["cfg"], split="train", streaming=True)
            tr, va, docs = collect_source(iter(ds), tok, ttr, tval, spec["text"])
            if len(tr) < ttr:
                raise RuntimeError(f"{name}: only {len(tr)} train tokens")
            meta["sources"][name] = {"train_tokens": int(len(tr)), "val_tokens": int(len(va)),
                                     "docs": int(docs), "path": spec["path"], "cfg": spec["cfg"]}
        tr.astype(np.uint16).tofile(os.path.join(args.out, f"train_{name}.bin"))
        va.astype(np.uint16).tofile(vpath)
        offsets[name] = cur; cur += int(len(tr))
        combined.append(tr.astype(np.uint16))
        meta["sources"][name]["val_file"] = f"val_{name}.bin"
        print(f"  done {name}: train={len(tr):,} val={len(va):,} elapsed={time.time()-t0:.0f}s", flush=True)

    all_train = np.concatenate(combined).astype(np.uint16)
    all_train.tofile(os.path.join(args.out, "train.bin"))
    meta["train_tokens"] = int(len(all_train))
    meta["source_prefix_offsets"] = offsets
    meta["elapsed_s"] = round(time.time() - t0, 1)
    meta["sha256"] = {}
    for fn in ["tokenizer.json", "train.bin", "freeze_train.bin"] + [f"val_{s}.bin" for s in SOURCE_ORDER]:
        meta["sha256"][fn] = sha256(os.path.join(args.out, fn))
    json.dump(meta, open(os.path.join(args.out, "meta.json"), "w"), indent=1)
    print("[exp32-data] DONE", json.dumps({k: meta["sources"][k]["train_tokens"] for k in SOURCE_ORDER}), "total", len(all_train), flush=True)


if __name__ == "__main__":
    main()
