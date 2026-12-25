"""Exp31 evaluation suite: 8-source held-out NLL, controlled ICL, arithmetic,
reasoning word problems, format compliance, executable Python code, GSM8K.
"""
import argparse, json, os, re, signal, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from exp32_core import build_model, count_params, eval_icl, END, EOS, CODE, ENDCODE
from train_exp32 import DataMix, eval_val, icl_eval_brief, model_kwargs_from_cfg


@torch.no_grad()
def generate_prompts(model, prompts, tok, max_new_tokens=64, batch_size=32, greedy=True, return_ids=False):
    device = next(model.parameters()).device
    model.eval()
    enc = [tok.encode(p, add_special_tokens=False).ids for p in prompts]
    order = sorted(range(len(enc)), key=lambda i: len(enc[i]))
    results = [""] * len(prompts); ids_out = [[] for _ in prompts]
    i = 0
    while i < len(order):
        L = len(enc[order[i]]); j = i
        while j < len(order) and len(enc[order[j]]) == L:
            j += 1
        for s in range(i, j, batch_size):
            grp = order[s:min(s + batch_size, j)]
            ids = torch.tensor([enc[k] for k in grp], dtype=torch.long, device=device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
                logits = model(ids)[:, -1].float()
                done = torch.zeros(len(grp), dtype=torch.bool, device=device)
                outs = [[] for _ in grp]
                for _ in range(max_new_tokens):
                    if greedy:
                        nxt = logits.argmax(-1)
                    else:
                        nxt = torch.multinomial(F.softmax(logits / 0.7, -1), 1).squeeze(-1)
                    nxt = torch.where(done, torch.full_like(nxt, EOS), nxt)
                    ids = torch.cat([ids, nxt.unsqueeze(1)], dim=1)
                    nc = nxt.cpu().tolist()
                    for bi in range(len(grp)):
                        if not done[bi]:
                            outs[bi].append(int(nc[bi]))
                            if int(nc[bi]) in (END, EOS):
                                done[bi] = True
                    if bool(done.all()):
                        break
                    with torch.autocast(device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
                        logits = model(ids)[:, -1].float()
            for k, g in zip(grp, outs):
                ids_out[k] = g
                results[k] = tok.decode(g, skip_special_tokens=True)
        i = j
    model.train()
    return (results, ids_out) if return_ids else results


def extract_answer(text):
    # priority: explicit Answer:, then ####, then last number
    for pat in (r"Answer:\s*(-?\d+)", r"####\s*(-?\d+)"):
        m = re.findall(pat, text)
        if m:
            return int(m[-1])
    m = re.findall(r"-?\d+", text.replace(",", ""))
    return int(m[-1]) if m else None


def eval_arithmetic(model, tok, device, n_per_kind=25, max_new_tokens=48, seed=9999):
    from synth_sources import synth_example
    KINDS = ["add", "sub", "mul", "div", "missing", "linear", "percent"]
    rng = np.random.default_rng(seed)
    prompts, answers, kinds = [], [], []
    for kind in KINDS:
        for _ in range(n_per_kind):
            ex = synth_example(rng, kind=kind)
            prompts.append(f"<|user|>\n{ex['question']}\n<|assistant|>\n")
            answers.append(ex["answer"]); kinds.append(kind)
    outs = generate_prompts(model, prompts, tok, max_new_tokens=max_new_tokens, batch_size=32)
    per_kind = {k: [0, 0] for k in KINDS}; correct = 0; examples = []
    for p, a, k, out in zip(prompts, answers, kinds, outs):
        pred = extract_answer(out); ok = (pred == a); correct += int(ok)
        per_kind[k][0] += int(ok); per_kind[k][1] += 1
        if len(examples) < 14:
            examples.append({"kind": k, "answer": a, "pred": pred, "ok": ok, "out": out[:160]})
    return {"n": len(prompts), "acc": round(correct / len(prompts), 4),
            "by_kind": {k: round(v[0] / max(1, v[1]), 4) for k, v in per_kind.items()},
            "examples": examples}


def eval_reasoning(model, tok, device, n=100, max_new_tokens=64, seed=8888):
    from synth_sources import synth_reason_example
    rng = np.random.default_rng(seed)
    exs = [synth_reason_example(rng) for _ in range(n)]
    prompts = [f"<|user|>\n{e['question']}\n<|assistant|>\n" for e in exs]
    outs = generate_prompts(model, prompts, tok, max_new_tokens=max_new_tokens, batch_size=32)
    correct = 0; by_kind = {}; examples = []
    for e, out in zip(exs, outs):
        pred = extract_answer(out); ok = (pred == e["answer"]); correct += int(ok)
        k = e["kind"]; by_kind.setdefault(k, [0, 0]); by_kind[k][0] += int(ok); by_kind[k][1] += 1
        if len(examples) < 10:
            examples.append({"kind": k, "answer": e["answer"], "pred": pred, "ok": ok, "out": out[:180]})
    return {"n": n, "acc": round(correct / n, 4),
            "by_kind": {k: round(v[0] / max(1, v[1]), 4) for k, v in by_kind.items()}, "examples": examples}


def eval_format_compliance(model, tok, device, n=32, max_new_tokens=48):
    prompts = [f"<|user|>\nName three things that are round.\n<|assistant|>\n" if i == 0 else
               f"<|user|>\nSay hello in a friendly way (variant {i}).\n<|assistant|>\n" for i in range(n)]
    outs, ids = generate_prompts(model, prompts, tok, max_new_tokens=max_new_tokens, batch_size=32, return_ids=True)
    ended = sum(1 for g in ids if len(g) > 0 and g[-1] == END)
    nonempty = sum(1 for s in outs if len(s.strip()) >= 3)
    corrupted = sum(1 for s in outs if "<|" in s or "user" in s.lower()[:10])
    return {"n": n, "end_token_rate": round(ended / n, 4), "nonempty_rate": round(nonempty / n, 4),
            "corrupted_rate": round(corrupted / n, 4), "examples": outs[:6]}


def eval_gsm8k(model, tok, device, n=100, max_new_tokens=96):
    try:
        from datasets import load_dataset
        ds = load_dataset("openai/gsm8k", "main", split="test", streaming=True)
        items = []
        for i, ex in enumerate(ds):
            if i >= n: break
            gt = ex["answer"].split("####")[-1].strip().replace(",", "")
            try: gt = int(gt)
            except Exception: continue
            items.append((ex["question"], gt))
    except Exception as e:
        return {"error": repr(e)}
    prompts = [f"<|user|>\nSolve step by step and give the final number after 'Answer:'.\n{q}\n<|assistant|>\n" for q, _ in items]
    outs = generate_prompts(model, prompts, tok, max_new_tokens=max_new_tokens, batch_size=16)
    preds = [extract_answer(o) for o in outs]
    correct = sum(1 for p, (_, g) in zip(preds, items) if p == g)
    has_answer = sum(1 for o in outs if "answer:" in o.lower())
    return {"n": len(items), "acc": round(correct / max(1, len(items)), 4),
            "answer_phrase_rate": round(has_answer / max(1, len(items)), 4),
            "examples": [{"q": q[:100], "gt": g, "pred": p, "out": o[:160]}
                         for (q, g), p, o in list(zip(items, preds, outs))[:8]]}


CODE_TASKS = [
    ("add", "Write a Python function add(a, b) that returns the sum of a and b.", "def add(a, b):\n    return a + b", ["add(2, 3) == 5", "add(-4, 4) == 0"]),
    ("sub", "Write a Python function sub(a, b) that returns a minus b.", "def sub(a, b):\n    return a - b", ["sub(10, 3) == 7", "sub(0, 5) == -5"]),
    ("mul", "Write a Python function mul(a, b) that returns a multiplied by b.", "def mul(a, b):\n    return a * b", ["mul(6, 7) == 42", "mul(0, 9) == 0"]),
    ("square", "Write a Python function square(n) that returns n squared.", "def square(n):\n    return n * n", ["square(5) == 25", "square(-3) == 9"]),
    ("max2", "Write a Python function max2(a, b) that returns the larger of a and b.", "def max2(a, b):\n    return a if a > b else b", ["max2(3, 9) == 9", "max2(7, 2) == 7"]),
    ("absval", "Write a Python function absval(n) that returns the absolute value of n.", "def absval(n):\n    return -n if n < 0 else n", ["absval(-8) == 8", "absval(4) == 4"]),
    ("is_even", "Write a Python function is_even(n) that returns True if n is even.", "def is_even(n):\n    return n % 2 == 0", ["is_even(4) == True", "is_even(7) == False"]),
    ("factorial", "Write a Python function factorial(n) that returns n! for n >= 0.", "def factorial(n):\n    r = 1\n    for i in range(2, n + 1):\n        r *= i\n    return r", ["factorial(5) == 120", "factorial(0) == 1"]),
    ("sum_list", "Write a Python function sum_list(xs) that returns the sum of a list of numbers.", "def sum_list(xs):\n    s = 0\n    for x in xs:\n        s += x\n    return s", ["sum_list([1, 2, 3]) == 6", "sum_list([]) == 0"]),
    ("reverse_str", "Write a Python function reverse_str(s) that returns the string reversed.", "def reverse_str(s):\n    return s[::-1]", ["reverse_str('abc') == 'cba'", "reverse_str('') == ''"]),
]


def _run_code_test(code, tests):
    ns = {}
    try:
        def handler(signum, frame): raise TimeoutError("timeout")
        old = signal.signal(signal.SIGALRM, handler); signal.alarm(2)
        exec(code, ns)
        ok = all(bool(eval(t, ns)) for t in tests)
        signal.alarm(0); signal.signal(signal.SIGALRM, old)
        return ok
    except Exception:
        try:
            signal.alarm(0); signal.signal(signal.SIGALRM, signal.SIG_DFL)
        except Exception:
            pass
        return False


def eval_code(model, tok, device, max_new_tokens=96):
    prompts = [f"<|user|>\n{task}\n<|assistant|>\n" for _, task, _, _ in CODE_TASKS]
    outs, ids = generate_prompts(model, prompts, tok, max_new_tokens=max_new_tokens, batch_size=16, return_ids=True)
    results = []
    for (name, task, _, tests), g, s in zip(CODE_TASKS, ids, outs):
        code = s
        if CODE in g and ENDCODE in g:
            a = g.index(CODE) + 1; b = g.index(ENDCODE)
            if b > a:
                code = tok.decode(g[a:b], skip_special_tokens=True)
        results.append({"name": name, "passed": bool(_run_code_test(code, tests)), "code": code[:200]})
    return {"n": len(CODE_TASKS), "pass_rate": round(sum(r["passed"] for r in results) / len(CODE_TASKS), 4),
            "results": results}


def _norm(s):
    return " ".join(re.sub(r"[^a-z0-9]+", " ", str(s).lower()).split())


@torch.no_grad()
def eval_curated_facts(model, tok, device, meta_path, n_seen=200, max_new_tokens=40, seed=777):
    """Factual recall on subagent-authored QA: seen facts (unseen wording) + truly held-out facts."""
    meta = json.load(open(meta_path))
    import csv
    seen = []
    tsv = os.path.join(os.path.dirname(meta_path), "freeze_facts.tsv")
    with open(tsv, encoding="utf-8") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 3:
                seen.append({"domain": p[0], "question": p[1], "answer": p[2]})
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(seen), size=min(n_seen, len(seen)), replace=False)
    seen_s = [seen[int(i)] for i in idx]
    held = meta.get("heldout_items", [])
    def run(items, prefix):
        if not items:
            return {"n": 0, "acc": None}
        prompts = [f"<|user|>\n{prefix}{ex['question']}\n<|assistant|>\n" for ex in items]
        outs = generate_prompts(model, prompts, tok, max_new_tokens=max_new_tokens, batch_size=16)
        ok, by = 0, {}
        exs = []
        for ex, out in zip(items, outs):
            good = _norm(ex["answer"]) in _norm(out)
            ok += int(good); by[ex["domain"]] = by.get(ex["domain"], 0) + int(good)
            if len(exs) < 12:
                exs.append({"domain": ex["domain"], "q": ex["question"], "gold": ex["answer"], "out": out[:160], "ok": good})
        for k in list(by):
            by[k] = round(by[k] / max(1, sum(1 for x in items if x["domain"] == k)), 4)
        return {"n": len(items), "acc": round(ok / len(items), 4), "by_domain": by, "examples": exs}
    return {"seen_facts_unseen_prefix": run(seen_s, "Recall from memory. "),
            "heldout_facts": run(held, "Recall from memory. ")}


def run_suite(model, tok, data, device, out_path=None, n_arith=25, n_reason=100, n_gsm8k=100, seq_len=128, n_loops=None):
    t0 = time.time(); res = {}
    res["nll"] = eval_val(model, data, device, n_windows=64)
    res["icl"] = eval_icl(model, device, seq_len=seq_len, n=200, n_loops=n_loops)
    res["arithmetic"] = eval_arithmetic(model, tok, device, n_per_kind=n_arith)
    res["reasoning"] = eval_reasoning(model, tok, device, n=n_reason)
    res["format"] = eval_format_compliance(model, tok, device)
    res["code"] = eval_code(model, tok, device)
    res["gsm8k"] = eval_gsm8k(model, tok, device, n=n_gsm8k)
    meta_path = os.path.join(getattr(data, "data_dir", "/content/exp32/data"), "freeze_meta.json")
    if os.path.exists(meta_path):
        res["curated_facts"] = eval_curated_facts(model, tok, device, meta_path)
    res["elapsed_s"] = round(time.time() - t0, 1)
    if out_path:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(res, f, indent=1)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", default="/content/exp32/data/tokenizer.json")
    ap.add_argument("--data", default="/content/exp32/data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--n-arith", type=int, default=25)
    ap.add_argument("--n-reason", type=int, default=100)
    ap.add_argument("--n-gsm8k", type=int, default=100)
    ap.add_argument("--loops", type=int, default=None)
    ap.add_argument("--all-active", action="store_true", help="force all Freeze slices active (for final/SFT ckpts)")
    args = ap.parse_args()
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    kwargs = model_kwargs_from_cfg(cfg)
    vocab = cfg["vocab_size"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(kwargs, vocab=vocab, seq_len=max(args.seq, 128)).to(device)
    model.load_state_dict(ck["state_dict"])
    if hasattr(model, "set_active_slices"):
        act = list(range(model.freeze.n_slices)) if (args.all_active or "freeze_active" not in ck) else ck["freeze_active"]
        model.set_active_slices(act)
        print(f"[eval] active_slices={act} active_params={model.active_param_count():,}/{count_params(model):,}", flush=True)
    tok = Tokenizer.from_file(args.tokenizer)
    data = DataMix(args.data, args.seq)
    res = run_suite(model, tok, data, device, out_path=args.out, n_arith=args.n_arith,
                    n_reason=args.n_reason, n_gsm8k=args.n_gsm8k, seq_len=args.seq, n_loops=args.loops)
    brief = {"nll": res["nll"], "icl_k8": res["icl"].get("k8", {}).get("acc"),
             "arith": res["arithmetic"]["acc"], "reason": res["reasoning"]["acc"],
             "format_end": res["format"]["end_token_rate"], "code": res["code"]["pass_rate"],
             "gsm8k": res["gsm8k"].get("acc"), "elapsed_s": res["elapsed_s"]}
    print("[EVAL]", json.dumps(brief), flush=True)
    print("[DONE]", args.out, flush=True)


if __name__ == "__main__":
    main()

