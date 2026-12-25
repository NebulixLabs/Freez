"""Exp31 Frontier data build: 8-source BPE corpus (vocab 16,384), Colab T4.

Sources (in fixed order, so train.bin is source-block concatenation):
  fineweb, tinystories, python, finemath, openwebmath, synth_arith, synth_reason, synth_code
The first six are identical recipes to Exp28 (same tokenizer recipe, same streaming targets);
synth_reason and synth_code are new controlled synthetic corpora for multi-step reasoning and
short Python function synthesis.  Writes per-source train/val uint16 shards, tokenizer.json,
meta.json and SHA-256 hashes.
"""
import argparse, hashlib, json, os, random, re, time
import numpy as np
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
from datasets import load_dataset

SPECIALS = ["<pad>", "<eos>", "<bos>", "<|user|>", "<|assistant|>", "<|system|>",
            "<|end|>", "<|code|>", "<|/code|>"]
PAD, EOS, BOS, USER, ASSISTANT, SYSTEM, END, CODE, ENDCODE = range(9)

SOURCE_ORDER = ["fineweb", "tinystories", "python", "finemath", "openwebmath",
                "synth_arith", "synth_reason", "synth_code"]
EXTERNAL = {
    "fineweb":  dict(path="HuggingFaceFW/fineweb-edu", cfg="sample-10BT", text="text"),
    "tinystories": dict(path="roneneldan/TinyStories", cfg=None, text="text"),
    "python":   dict(path="codeparrot/codeparrot-clean", cfg=None, text="content"),
    "finemath": dict(path="HuggingFaceTB/finemath", cfg="finemath-3plus", text="text"),
    "openwebmath": dict(path="open-web-math/open-web-math", cfg=None, text="text"),
}


# ------------------------------------------------------------------ synthetic arithmetic (Exp28)
def synth_example(rng, kind=None):
    kinds = ["add", "sub", "mul", "div", "missing", "linear", "percent"]
    k = kind or kinds[int(rng.integers(0, len(kinds)))]
    if k == "add":
        a, b = int(rng.integers(10, 10000)), int(rng.integers(10, 10000))
        q = f"What is {a} + {b}?"; ans = a + b
        steps = [f"Add {a} and {b}.", f"{a} + {b} = {ans}."]
    elif k == "sub":
        a = int(rng.integers(100, 10000)); b = int(rng.integers(10, a))
        q = f"What is {a} - {b}?"; ans = a - b
        steps = [f"Subtract {b} from {a}.", f"{a} - {b} = {ans}."]
    elif k == "mul":
        a, b = int(rng.integers(2, 1000)), int(rng.integers(2, 100))
        q = f"What is {a} * {b}?"; ans = a * b
        steps = [f"Multiply {a} by {b}.", f"{a} * {b} = {ans}."]
    elif k == "div":
        b = int(rng.integers(2, 50)); ans = int(rng.integers(2, 500)); a = b * ans
        q = f"What is {a} / {b}?"; steps = [f"Divide {a} by {b}.", f"{a} / {b} = {ans}."]
    elif k == "missing":
        ans = int(rng.integers(10, 5000)); b = int(rng.integers(10, 5000)); a = ans + b
        q = f"What number plus {b} equals {a}?"; steps = [f"Subtract {b} from {a}.", f"{a} - {b} = {ans}."]
    elif k == "linear":
        x = int(rng.integers(1, 30)); a = int(rng.integers(2, 12)); b = int(rng.integers(1, 50)); c = a * x + b
        q = f"Solve for x: {a}x + {b} = {c}."; ans = x
        steps = [f"Subtract {b} from both sides: {a}x = {c - b}.", f"Divide by {a}: x = {ans}."]
    else:
        pct = int(rng.choice([5, 10, 15, 20, 25, 50, 75])); base = int(rng.integers(2, 200)) * 4
        ans = base * pct // 100
        q = f"What is {pct}% of {base}?"; steps = [f"{pct}% means {pct}/100.", f"{pct}/100 * {base} = {ans}."]
    ans = int(ans)
    text = f"<|user|>\n{q}\n<|assistant|>\n" + " ".join(steps) + f" Answer: {ans}<|end|>"
    return {"kind": k, "question": q, "answer": ans, "steps": steps, "text": text}


# ------------------------------------------------------------------ synthetic multi-step reasoning
REASON_KINDS = ["shop", "boxes", "minutes", "average", "discount", "sequence", "compare_products", "linear2"]


def synth_reason_example(rng, kind=None):
    k = kind or REASON_KINDS[int(rng.integers(0, len(REASON_KINDS)))]
    if k == "shop":
        a = int(rng.integers(20, 300)); b = int(rng.integers(5, 100)); c = int(rng.integers(5, a + b - 1))
        q = f"A shop has {a} apples. It gets {b} more and then sells {c}. How many apples are left?"
        steps = [f"Start with {a} apples.", f"{a} + {b} = {a + b}.", f"{a + b} - {c} = {a + b - c}."]
        ans = a + b - c
    elif k == "boxes":
        m = int(rng.integers(3, 20)); n = int(rng.integers(4, 30)); extra = int(rng.integers(1, 25))
        q = f"Each box holds {m} pencils. There are {n} boxes and {extra} loose pencils. How many pencils are there in total?"
        steps = [f"Boxes hold {m} * {n} = {m * n} pencils.", f"{m * n} + {extra} = {m * n + extra}."]
        ans = m * n + extra
    elif k == "minutes":
        h = int(rng.integers(1, 12)); m = int(rng.integers(1, 59))
        q = f"How many minutes are there in {h} hours and {m} minutes?"
        steps = [f"Each hour has 60 minutes.", f"{h} * 60 = {h * 60}.", f"{h * 60} + {m} = {h * 60 + m}."]
        ans = h * 60 + m
    elif k == "average":
        a = int(rng.integers(1, 40)); b = int(rng.integers(1, 40)); c = int(rng.integers(1, 40))
        # make the mean integral
        rem = (a + b + c) % 3
        if rem:
            c += 3 - rem
        q = f"What is the average of {a}, {b}, and {c}?"
        steps = [f"Add the numbers: {a} + {b} + {c} = {a + b + c}.", f"Divide by 3: {a + b + c} / 3 = {(a + b + c) // 3}."]
        ans = (a + b + c) // 3
    elif k == "discount":
        d = int(rng.choice([10, 20, 25, 40, 50])); base = int(rng.integers(2, 40)) * 20
        p = base
        save = p * d // 100; ans = p - save
        q = f"A shirt costs {p} dollars. It is on sale for {d}% off. What is the sale price in dollars?"
        steps = [f"{d}% of {p} is {p} * {d} / 100 = {save}.", f"{p} - {save} = {ans}."]
    elif k == "sequence":
        a = int(rng.integers(1, 20)); d = int(rng.integers(2, 12))
        seq = [a + d * i for i in range(4)]; ans = a + 4 * d
        q = f"What is the next number in the sequence: {seq[0]}, {seq[1]}, {seq[2]}, {seq[3]}?"
        steps = [f"The difference is {d} each time.", f"{seq[3]} + {d} = {ans}."]
    elif k == "compare_products":
        a, b = int(rng.integers(3, 20)), int(rng.integers(3, 20)); c, d = int(rng.integers(3, 20)), int(rng.integers(3, 20))
        while a * b == c * d:
            d += 1
        ans = max(a * b, c * d)
        q = f"Which is larger, {a} * {b} or {c} * {d}? Give the larger product."
        steps = [f"{a} * {b} = {a * b}.", f"{c} * {d} = {c * d}.", f"The larger product is {ans}."]
    else:  # linear2
        x = int(rng.integers(3, 40)); a = int(rng.integers(3, 15)); b = int(rng.integers(5, 100)); c = a * x + b
        q = f"Solve for x: {a}x + {b} = {c}."
        steps = [f"Subtract {b} from both sides: {a}x = {c - b}.", f"Divide both sides by {a}: x = {x}."]
        ans = x
    ans = int(ans)
    text = f"<|user|>\n{q}\n<|assistant|>\n" + " ".join(steps) + f" Answer: {ans}<|end|>"
    return {"kind": k, "question": q, "answer": ans, "steps": steps, "text": text}


# ------------------------------------------------------------------ synthetic short Python functions
CODE_TEMPLATES = [
    ("add", "add(a, b)", "returns the sum of a and b", "return a + b"),
    ("sub", "sub(a, b)", "returns a minus b", "return a - b"),
    ("mul", "mul(a, b)", "returns a multiplied by b", "return a * b"),
    ("square", "square(n)", "returns n squared", "return n * n"),
    ("cube", "cube(n)", "returns n cubed", "return n * n * n"),
    ("max2", "max2(a, b)", "returns the larger of a and b", "return a if a > b else b"),
    ("min2", "min2(a, b)", "returns the smaller of a and b", "return a if a < b else b"),
    ("absval", "absval(n)", "returns the absolute value of n", "return -n if n < 0 else n"),
    ("is_even", "is_even(n)", "returns True if n is even", "return n % 2 == 0"),
    ("is_positive", "is_positive(n)", "returns True if n is greater than zero", "return n > 0"),
    ("sign", "sign(n)", "returns -1, 0, or 1 for the sign of n", "return (n > 0) - (n < 0)"),
    ("avg2", "avg2(a, b)", "returns the average of a and b", "return (a + b) / 2"),
    ("clamp", "clamp(x, lo, hi)", "clamps x into the range lo to hi", "return max(lo, min(x, hi))"),
    ("power", "power(base, exp)", "returns base raised to exp for exp >= 0", "r = 1\n    for _ in range(exp):\n        r *= base\n    return r"),
    ("factorial", "factorial(n)", "returns n! for n >= 0", "r = 1\n    for i in range(2, n + 1):\n        r *= i\n    return r"),
    ("sum_list", "sum_list(xs)", "returns the sum of a list of numbers", "s = 0\n    for x in xs:\n        s += x\n    return s"),
    ("reverse_str", "reverse_str(s)", "returns the string reversed", "return s[::-1]"),
    ("first_char", "first_char(s)", "returns the first character of s", "return s[0] if s else ''"),
    ("last_char", "last_char(s)", "returns the last character of s", "return s[-1] if s else ''"),
    ("count_char", "count_char(s, ch)", "returns how many times ch appears in s", "return s.count(ch)"),
    ("count_vowels", "count_vowels(s)", "returns the number of vowels in s", "return sum(1 for c in s.lower() if c in 'aeiou')"),
    ("repeat_str", "repeat_str(s, n)", "returns s repeated n times", "return s * n"),
    ("rect_area", "rect_area(w, h)", "returns the area of a rectangle", "return w * h"),
    ("c_to_f", "c_to_f(c)", "converts Celsius to Fahrenheit", "return c * 9 / 5 + 32"),
    ("divisible", "divisible(a, b)", "returns True if a is divisible by b", "return a % b == 0"),
    ("sum_to_n", "sum_to_n(n)", "returns 1 + 2 + ... + n", "return n * (n + 1) // 2"),
    ("triple_sum", "triple_sum(a, b, c)", "returns a + b + c", "return a + b + c"),
]


def synth_code_example(rng):
    name, sig, desc, body = CODE_TEMPLATES[int(rng.integers(0, len(CODE_TEMPLATES)))]
    variants = [
        f"Write a Python function {name} that {desc}.",
        f"Write a Python function {sig} that {desc}.",
        f"Give a short Python implementation of {name} that {desc}.",
    ]
    prompt = f"<|user|>\n{variants[int(rng.integers(0, len(variants)))]}\n<|assistant|>\n"
    code = f"<|code|>\ndef {name}:\n    {body}\n<|/code|>"
    return {"name": name, "prompt": prompt, "text": prompt + code + "<|end|>"}


def gen_synth_texts(n, seed, kind="arith"):
    rng = np.random.default_rng(seed)
    if kind == "arith":
        return [synth_example(rng)["text"] for _ in range(n)]
    if kind == "reason":
        return [synth_reason_example(rng)["text"] for _ in range(n)]
    return [synth_code_example(rng)["text"] for _ in range(n)]


# ------------------------------------------------------------------ tokenizer / streaming helpers
def clean_text(t):
    if not isinstance(t, str):
        return ""
    return t[:24000]


def collect_source(it, tok, train_target, val_target, text_key, batch_docs=64, max_tokens_per_doc=4096):
    need_train, need_val = train_target, val_target
    train_chunks, val_chunks = [], []
    got_train = got_val = 0
    docs = 0
    t0 = time.time()
    def flush(batch):
        nonlocal got_train, got_val, docs
        if not batch:
            return
        encs = tok.encode_batch(batch, add_special_tokens=False)
        for enc in encs:
            ids = list(enc.ids[:max_tokens_per_doc]) + [EOS]
            n = len(ids)
            if got_train < need_train:
                take = min(n, need_train - got_train)
                train_chunks.append(np.asarray(ids[:take], dtype=np.uint16))
                got_train += take; docs += 1
                if take < n and got_val < need_val:
                    rest = ids[take:]
                    vtake = min(len(rest), need_val - got_val)
                    val_chunks.append(np.asarray(rest[:vtake], dtype=np.uint16)); got_val += vtake
            elif got_val < need_val:
                take = min(n, need_val - got_val)
                val_chunks.append(np.asarray(ids[:take], dtype=np.uint16)); got_val += take
    while got_train < need_train or got_val < need_val:
        batch = []
        while len(batch) < batch_docs:
            try:
                ex = next(it)
            except StopIteration:
                break
            txt = clean_text(ex.get(text_key, ""))
            if len(txt) >= 80:
                batch.append(txt)
        if not batch:
            break
        flush(batch)
        if docs and docs % 4000 < batch_docs:
            print(f"    docs={docs} train={got_train:,}/{need_train:,} val={got_val:,}/{need_val:,} {time.time()-t0:.0f}s", flush=True)
    if not train_chunks:
        raise RuntimeError("no tokens collected")
    return np.concatenate(train_chunks), (np.concatenate(val_chunks) if val_chunks else np.zeros(0, np.uint16)), docs


def train_tokenizer(out_path, vocab_size=16384):
    docs = []
    for s in ["alpaca", "dolly"]:
        try:
            if s == "alpaca":
                ds = load_dataset("tatsu-lab/alpaca", split="train", streaming=True)
                for i, ex in enumerate(ds):
                    if i >= 1200: break
                    docs.append(f"<|user|>\n{ex['instruction']}\n{ex.get('input','')}\n<|assistant|>\n{ex['output']}<|end|>")
            else:
                ds = load_dataset("databricks/databricks-dolly-15k", split="train", streaming=True)
                for i, ex in enumerate(ds):
                    if i >= 800: break
                    docs.append(f"<|user|>\n{ex['instruction']}\n{ex.get('context','')}\n<|assistant|>\n{ex['response']}<|end|>")
        except Exception as e:
            print("  tok warmup source failed", s, e, flush=True)
    try:
        ds = load_dataset("openai/gsm8k", "main", split="train", streaming=True)
        for i, ex in enumerate(ds):
            if i >= 1200: break
            docs.append(f"<|user|>\nSolve step by step and give the final number after 'Answer:'.\n{ex['question']}\n<|assistant|>\n{ex['answer'].replace('####', 'Answer:')}<|end|>")
    except Exception as e:
        print("  gsm8k warmup failed", e, flush=True)
    docs.extend(gen_synth_texts(3000, seed=7, kind="arith"))
    docs.extend(gen_synth_texts(2500, seed=8, kind="reason"))
    docs.extend(gen_synth_texts(1500, seed=9, kind="code"))
    for name, spec in EXTERNAL.items():
        want = {"fineweb": 500, "tinystories": 4000, "python": 500, "finemath": 300, "openwebmath": 100}[name]
        try:
            ds = load_dataset(spec["path"], spec["cfg"], split="train", streaming=True)
            got = 0
            for ex in ds:
                txt = clean_text(ex.get(spec["text"], ""))
                if len(txt) >= 120:
                    docs.append(txt); got += 1
                if got >= want: break
            print(f"  tok docs {name}: {got}", flush=True)
        except Exception as e:
            print("  tok source failed", name, e, flush=True)
    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, min_frequency=2, special_tokens=SPECIALS,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tok.train_from_iterator(docs, trainer=trainer)
    for i, s in enumerate(SPECIALS):
        assert tok.token_to_id(s) == i, (s, tok.token_to_id(s))
    tok.save(out_path)
    print(f"[tok] vocab={tok.get_vocab_size()} docs={len(docs)} chars={sum(len(d) for d in docs):,}", flush=True)
    return tok


def gen_synth_tokens(tok, target, seed, kind, batch=512):
    r = np.random.default_rng(seed)
    chunks, got = [], 0
    while got < target:
        if kind == "arith":
            texts = [synth_example(r)["text"] for _ in range(batch)]
        elif kind == "reason":
            texts = [synth_reason_example(r)["text"] for _ in range(batch)]
        else:
            texts = [synth_code_example(r)["text"] for _ in range(batch)]
        encs = tok.encode_batch(texts, add_special_tokens=False)
        for enc in encs:
            arr = np.asarray(list(enc.ids) + [EOS], dtype=np.uint16)
            take = min(len(arr), target - got)
            chunks.append(arr[:take]); got += take
            if got >= target: break
    return np.concatenate(chunks)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/content/exp31/data")
    ap.add_argument("--scale", type=float, default=1.0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    tok = train_tokenizer(os.path.join(args.out, "tokenizer.json"))

    # External streaming sources (tokens)
    targets = {
        "fineweb": (30_000_000, 300_000),
        "tinystories": (10_000_000, 200_000),
        "python": (15_000_000, 200_000),
        "finemath": (10_000_000, 200_000),
        "openwebmath": (5_000_000, 200_000),
    }
    synth_targets = {
        "synth_arith": (8_000_000, 250_000, 2026, "arith"),
        "synth_reason": (5_000_000, 200_000, 3026, "reason"),
        "synth_code": (3_000_000, 150_000, 4026, "code"),
    }
    meta = {"vocab_size": 16384, "special_ids": {s: i for i, s in enumerate(SPECIALS)},
            "icl_tokens": {"MARK": 16384, "QUERY": 16385, "VAL0": 16386, "NVAL": 32, "TOTAL_VOCAB": 16418},
            "source_order": SOURCE_ORDER, "sources": {},
            "dataset": "8-source: FineWeb-Edu + TinyStories + codeparrot-clean + FineMath-3+ + OpenWebMath + synth_arith + synth_reason + synth_code"}
    combined = []
    for name, (ttr0, tval0) in targets.items():
        ttr, tval = int(ttr0 * args.scale), int(tval0 * args.scale)
        print(f"[src] {name}: train={ttr:,} val={tval:,}", flush=True)
        spec = EXTERNAL[name]
        ds = load_dataset(spec["path"], spec["cfg"], split="train", streaming=True)
        tr, va, docs = collect_source(iter(ds), tok, ttr, tval, spec["text"])
        if len(tr) < ttr:
            raise RuntimeError(f"{name}: only {len(tr)} train tokens")
        tr.astype(np.uint16).tofile(os.path.join(args.out, f"train_{name}.bin"))
        va.astype(np.uint16).tofile(os.path.join(args.out, f"val_{name}.bin"))
        combined.append(tr)
        meta["sources"][name] = {"train_tokens": int(len(tr)), "val_tokens": int(len(va)), "docs": int(docs),
                                 "path": spec["path"], "cfg": spec["cfg"], "val_file": f"val_{name}.bin"}
        print(f"  done {name}: train={len(tr):,} val={len(va):,} docs={docs} elapsed={time.time()-t0:.0f}s", flush=True)

    for name, (ttr0, tval0, seed, kind) in synth_targets.items():
        ttr, tval = int(ttr0 * args.scale), int(tval0 * args.scale)
        print(f"[src] {name}: train={ttr:,} val={tval:,}", flush=True)
        tr = gen_synth_tokens(tok, ttr, seed, kind)
        va = gen_synth_tokens(tok, tval, seed + 1, kind)
        tr.tofile(os.path.join(args.out, f"train_{name}.bin"))
        va.tofile(os.path.join(args.out, f"val_{name}.bin"))
        combined.append(tr)
        meta["sources"][name] = {"train_tokens": int(len(tr)), "val_tokens": int(len(va)), "docs": -1,
                                 "path": f"local generator synth_{kind}", "cfg": None, "val_file": f"val_{name}.bin"}
        print(f"  done {name}: train={len(tr):,} val={len(va):,} elapsed={time.time()-t0:.0f}s", flush=True)

    all_train = np.concatenate(combined).astype(np.uint16)
    all_train.tofile(os.path.join(args.out, "train.bin"))
    meta["train_tokens"] = int(len(all_train))
    meta["source_order"] = SOURCE_ORDER
    meta["elapsed_s"] = round(time.time() - t0, 1)
    meta["source_prefix_offsets"] = {}
    cur = 0
    for s in SOURCE_ORDER:
        meta["source_prefix_offsets"][s] = cur
        cur += int(meta["sources"][s]["train_tokens"])
    meta["sha256"] = {}
    for fn in ["tokenizer.json", "train.bin"] + [f"val_{s}.bin" for s in SOURCE_ORDER]:
        meta["sha256"][fn] = sha256(os.path.join(args.out, fn))
    json.dump(meta, open(os.path.join(args.out, "meta.json"), "w"), indent=1)
    print("[data] DONE", json.dumps({k: meta["sources"][k]["train_tokens"] for k in SOURCE_ORDER}), flush=True)


if __name__ == "__main__":
    main()
