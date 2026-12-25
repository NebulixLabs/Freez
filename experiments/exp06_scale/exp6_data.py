"""Exp6 data pipeline: FineWeb streaming + byte-level BPE-16k + uint16 token store.

Profiles:
  full     1.50B tokens (train 990M, val 10M, freeze_fit 300M, calib_mem 30M,
           test_mem 60M, calib_gen 30M, test_gen 80M)
  cpu_lite 160M tokens (train 100M, val 2M, freeze_fit 30M, calib_mem 5M,
           test_mem 10M, calib_gen 5M, test_gen 8M)
  smoke    8M tokens (for pipeline tests)
  synthetic  small random/structured store for local code tests (no network)

Usage:
  python exp6_data.py --profile full --out /content/anthracite/exp6/data
  python exp6_data.py --profile smoke --out ./data_smoke
  python exp6_data.py --synthetic --out ./data_synth --tokens 2000000
"""
import argparse
import json
import os
import time

import numpy as np

VOCAB_SIZE = 16384
PAD_ID = 0
EOS_ID = 1

PROFILES = {
    "full": {
        "vocab_size": 16384,
        "total": 1_500_000_000,
        "splits": [
            ("train", 990_000_000),
            ("val", 10_000_000),
            ("freeze_fit", 300_000_000),
            ("calib_mem", 30_000_000),
            ("test_mem", 60_000_000),
            ("calib_gen", 30_000_000),
            ("test_gen", 80_000_000),
        ],
    },
    "cpu_lite": {
        "vocab_size": 4096,
        "total": 160_000_000,
        "splits": [
            ("train", 100_000_000),
            ("val", 2_000_000),
            ("freeze_fit", 30_000_000),
            ("calib_mem", 5_000_000),
            ("test_mem", 10_000_000),
            ("calib_gen", 5_000_000),
            ("test_gen", 8_000_000),
        ],
    },
    "cpu_micro": {
        "vocab_size": 2048,
        "total": 58_000_000,
        "splits": [
            ("train", 40_000_000),
            ("val", 2_000_000),
            ("freeze_fit", 8_000_000),
            ("calib_mem", 2_000_000),
            ("test_mem", 2_000_000),
            ("calib_gen", 2_000_000),
            ("test_gen", 2_000_000),
        ],
    },
    "smoke": {
        "vocab_size": 16384,
        "total": 8_000_000,
        "splits": [
            ("train", 4_000_000),
            ("val", 500_000),
            ("freeze_fit", 2_000_000),
            ("calib_mem", 400_000),
            ("test_mem", 500_000),
            ("calib_gen", 300_000),
            ("test_gen", 300_000),
        ],
    },
}


def ensure_dirs(path):
    os.makedirs(path, exist_ok=True)


def build_tokenizer(n_docs=50_000, vocab_size=VOCAB_SIZE, out_path=None, seed=0):
    from tokenizers import Tokenizer
    from tokenizers.decoders import ByteLevel as ByteLevelDecoder
    from tokenizers.models import BPE
    from tokenizers.pre_tokenizers import ByteLevel
    from tokenizers.trainers import BpeTrainer
    from datasets import load_dataset

    ds = load_dataset("HuggingFaceFW/fineweb", name="sample-10BT", split="train",
                      streaming=True)

    def texts():
        n = 0
        for ex in ds:
            if n >= n_docs:
                break
            t = ex.get("text", "")
            if t:
                n += 1
                yield t

    tok = Tokenizer(BPE())
    tok.pre_tokenizer = ByteLevel()
    tok.decoder = ByteLevelDecoder()
    trainer = BpeTrainer(vocab_size=vocab_size,
                         special_tokens=["[PAD]", "[EOS]"],
                         initial_alphabet=ByteLevel.alphabet(),
                         show_progress=True)
    t0 = time.time()
    tok.train_from_iterator(texts(), trainer=trainer)
    if out_path:
        tok.save(out_path)
    print(f"[tokenizer] trained vocab={tok.get_vocab_size()} docs={n_docs} "
          f"in {time.time() - t0:.1f}s -> {out_path}", flush=True)
    assert tok.token_to_id("[PAD]") == PAD_ID
    assert tok.token_to_id("[EOS]") == EOS_ID
    return tok


def write_splits(path, profile, total, splits, tokenizer_path, extra=None, vocab_size=VOCAB_SIZE):
    meta = {
        "profile": profile,
        "total_tokens": int(total),
        "vocab_size": int(vocab_size),
        "tokenizer": tokenizer_path,
        "splits": {},
    }
    off = 0
    for name, n in splits:
        meta["splits"][name] = {"start": int(off), "tokens": int(n)}
        off += n
    assert off == total, (off, total)
    if extra:
        meta.update(extra)
    with open(os.path.join(path, "splits.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    print(f"[data] splits.json written: total={total:,}", flush=True)
    return meta


def build_fineweb(profile, out_dir, tokenizer_path, n_docs=50_000):
    from tokenizers import Tokenizer
    from datasets import load_dataset

    spec = PROFILES[profile]
    total = spec["total"]
    splits = spec["splits"]
    vocab = spec.get("vocab_size", VOCAB_SIZE)
    ensure_dirs(out_dir)
    tok_path = os.path.join(out_dir, "tokenizer.json")
    if os.path.exists(tok_path):
        tok = Tokenizer.from_file(tok_path)
        print(f"[data] loaded tokenizer {tok_path} vocab={tok.get_vocab_size()}", flush=True)
        if tok.get_vocab_size() != vocab:
            raise RuntimeError(f"existing tokenizer vocab {tok.get_vocab_size()} != profile {vocab}")
    else:
        tok = build_tokenizer(n_docs=n_docs, vocab_size=vocab, out_path=tok_path)

    tok_file = os.path.join(out_dir, "tokenizer.json")
    tokens_path = os.path.join(out_dir, "tokens.bin")
    tmp_path = tokens_path + ".tmp"
    ds = load_dataset("HuggingFaceFW/fineweb", name="sample-10BT", split="train",
                      streaming=True)
    t0 = time.time()
    written = 0
    docs = 0
    chars = 0
    batch_texts = []
    batch_size = 256
    f = open(tmp_path, "wb")
    try:
        for ex in ds:
            t = ex.get("text", "")
            if not t:
                continue
            batch_texts.append(t)
            chars += len(t)
            docs += 1
            if len(batch_texts) < batch_size:
                continue
            encs = tok.encode_batch(batch_texts)
            ids = []
            for e in encs:
                ids.extend(e.ids)
                ids.append(EOS_ID)
            arr = np.asarray(ids, dtype=np.uint16)
            f.write(arr.tobytes())
            written += len(arr)
            batch_texts = []
            if written >= total:
                break
            if docs % (batch_size * 200) == 0:
                el = time.time() - t0
                print(f"[data] docs {docs:,} tokens {written:,}/{total:,} "
                      f"({100*written/total:.1f}%) {written/el:,.0f} tok/s "
                      f"chars/token {chars/max(1,written):.2f} elapsed {el:.0f}s",
                      flush=True)
        if batch_texts:
            encs = tok.encode_batch(batch_texts)
            ids = []
            for e in encs:
                ids.extend(e.ids)
                ids.append(EOS_ID)
            arr = np.asarray(ids, dtype=np.uint16)
            f.write(arr.tobytes())
            written += len(arr)
    finally:
        f.close()

    if written < total:
        raise RuntimeError(f"only {written} tokens written, wanted {total}")
    os.replace(tmp_path, tokens_path)
    meta = write_splits(out_dir, profile, total, splits, tok_file,
                        extra={"docs": docs, "chars": chars,
                               "chars_per_token": chars / max(1, written),
                               "stream_seconds": round(time.time() - t0, 1)},
                        vocab_size=vocab)
    print(f"[data] done tokens={written:,} docs={docs:,} "
          f"in {time.time() - t0:.1f}s -> {tokens_path}", flush=True)
    return meta


def build_synthetic(out_dir, total=2_000_000, seed=0, vocab_size=VOCAB_SIZE):
    """Structured synthetic tokens: a learnable bigram cycle over 256 symbols with
    20% random noise. Only for pipeline tests; not a language-modeling benchmark."""
    ensure_dirs(out_dir)
    rng = np.random.default_rng(seed)
    x = np.empty(total, dtype=np.uint16)
    x[0] = rng.integers(0, 256)
    for t in range(1, total):
        if rng.random() < 0.8:
            x[t] = (int(x[t - 1]) + 1) % 256
        else:
            x[t] = rng.integers(0, 256)
    tokens_path = os.path.join(out_dir, "tokens.bin")
    x.tofile(tokens_path)
    splits = [
        ("train", int(total * 0.60)),
        ("val", int(total * 0.05)),
        ("freeze_fit", int(total * 0.15)),
        ("calib_mem", int(total * 0.05)),
        ("test_mem", int(total * 0.05)),
        ("calib_gen", int(total * 0.05)),
        ("test_gen", int(total * 0.05)),
    ]
    # make sums exact
    used = sum(n for _, n in splits[:-1])
    splits[-1] = (splits[-1][0], total - used)
    meta = write_splits(out_dir, "synthetic", total, splits,
                        os.path.join(out_dir, "tokenizer.json"),
                        extra={"synthetic": True, "seed": seed}, vocab_size=vocab_size)
    print(f"[data] synthetic tokens written -> {tokens_path}", flush=True)
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="full", choices=list(PROFILES))
    ap.add_argument("--out", required=True)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--tokens", type=int, default=2_000_000)
    ap.add_argument("--docs", type=int, default=50_000)
    ap.add_argument("--vocab", type=int, default=VOCAB_SIZE)
    args = ap.parse_args()
    if args.synthetic:
        build_synthetic(args.out, total=args.tokens, vocab_size=args.vocab)
    else:
        build_fineweb(args.profile, args.out, None, n_docs=args.docs)


if __name__ == "__main__":
    main()
