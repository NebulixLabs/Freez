"""Exp6 downstream benchmark evaluator (manual, transparent protocols).

Tasks:
  wikitext   WikiText-103 test, bits-per-byte (full test split)
  lambada    LAMBADA OpenAI: NLL + strict teacher-forced greedy exact-match
  piqa, hellaswag, arceasy, winogrande, openbookqa:
             zero-shot multiple choice, length-normalized log-likelihood of the
             continuation given the prompt (standard protocol; see notes in JSON).

No lm-eval dependency. All numbers are for the tiny Exp6 models and are not
comparable to frontier models with different tokenizers/training.

Usage:
  python exp6_bench.py --data ./data_cpu --ckpt ./runs/nano/final.pt \
      --out ./results/bench_nano --limit 300 --tasks wikitext,lambada,piqa,hellaswag,arceasy,winogrande,openbookqa
"""
import argparse
import ast
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from exp6_freeze import load_model

EOS_ID = 1


def get_tok(data_dir):
    from tokenizers import Tokenizer
    p = os.path.join(data_dir, "tokenizer.json")
    return Tokenizer.from_file(p)


def encode(tok, text):
    return tok.encode(text).ids


@torch.no_grad()
def score_cont(model, ctx_ids, cont_ids, device, max_seq):
    """Sum log-prob and token count of cont given ctx; left-truncate ctx if needed."""
    if not cont_ids:
        return 0.0, 0
    ids = list(ctx_ids) + list(cont_ids)
    if len(ids) > max_seq:
        if len(cont_ids) >= max_seq:
            ids = list(cont_ids[-max_seq:])
            ctx_len = 0
        else:
            ctx_keep = max_seq - len(cont_ids)
            ids = list(ctx_ids[-ctx_keep:]) + list(cont_ids)
            ctx_len = len(ctx_ids[-ctx_keep:])
    else:
        ctx_len = len(ctx_ids)
    x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
    y = torch.tensor([ids[1:]], dtype=torch.long, device=device)
    logits = model(x).float()
    logp = F.log_softmax(logits, dim=-1).gather(-1, y.unsqueeze(-1)).squeeze(-1)[0]
    start = max(0, ctx_len - 1)
    lp = logp[start:]
    return float(lp.sum().item()), int(lp.numel())


@torch.no_grad()
def greedy_teacher_acc(model, ctx_ids, cont_ids, device, max_seq):
    """Teacher-forced greedy: argmax at every continuation position must match gold."""
    if not cont_ids:
        return False, False
    ids = list(ctx_ids) + list(cont_ids)
    if len(ids) > max_seq:
        if len(cont_ids) >= max_seq:
            ids = list(cont_ids[-max_seq:])
            ctx_len = 0
        else:
            ctx_keep = max_seq - len(cont_ids)
            ids = list(ctx_ids[-ctx_keep:]) + list(cont_ids)
            ctx_len = len(ctx_ids[-ctx_keep:])
    else:
        ctx_len = len(ctx_ids)
    x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
    pred = model(x).argmax(dim=-1)[0]
    y = torch.tensor(ids[1:], dtype=torch.long, device=device)
    start = max(0, ctx_len - 1)
    match = (pred[start:] == y[start:]).flatten()
    full = bool(match.all().item())
    first = bool(match[0].item()) if match.numel() else False
    return full, first


def mchoice_eval(model, tok, ds, build_example, limit, device, max_seq):
    n = min(limit, len(ds)) if limit else len(ds)
    corr = 0
    nlls = []
    n_choices = 0
    for i in range(n):
        ex = ds[i]
        prompt, choices, label = build_example(ex)
        ctx_ids = encode(tok, prompt)
        scores = []
        for ch in choices:
            cid = encode(tok, " " + ch)
            lp, cnt = score_cont(model, ctx_ids, cid, device, max_seq)
            scores.append(lp / max(1, cnt))
        pred = int(np.argmax(scores))
        corr += int(pred == label)
        nlls.append(-scores[label])
        n_choices = len(choices)
    acc = corr / max(1, n)
    se = math.sqrt(max(acc * (1 - acc), 1e-9) / max(1, n))
    return {"task_type": "multiple_choice", "n": n, "n_choices": n_choices,
            "acc": acc, "se": se, "mean_gold_nll_per_tok": float(np.mean(nlls))}


def run_wikitext(model, tok, device, max_seq, batch=8, max_tokens=0):
    from datasets import load_dataset
    # datasets>=5 requires a namespace/name repo id; Salesforce/wikitext is the
    # canonical wikitext-103 raw repository.
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
    lines = [t for t in ds["text"] if t.strip()]
    text = "\n".join(lines)
    n_bytes = len(text.encode("utf-8"))
    ids = []
    for enc in tok.encode_batch(lines):
        ids.extend(enc.ids)
        ids.append(EOS_ID)
    ids = np.asarray(ids, dtype=np.int64)
    if max_tokens:
        ids = ids[:max_tokens]
        text_used = tok.decode(ids.tolist())
        n_bytes = len(text_used.encode("utf-8"))
    stride = max_seq - 1
    starts = np.arange(0, len(ids) - 1, stride)
    total_nll, total_tok = 0.0, 0
    for b0 in range(0, len(starts), batch):
        st = starts[b0:b0 + batch]
        xs, ys = [], []
        for s in st:
            ch = ids[s:s + max_seq]
            if len(ch) < 2:
                continue
            xs.append(ch[:-1])
            ys.append(ch[1:])
        L = min(len(x) for x in xs)
        x = torch.tensor(np.stack([x[:L] for x in xs]), dtype=torch.long, device=device)
        y = torch.tensor(np.stack([v[:L] for v in ys]), dtype=torch.long, device=device)
        logits = model(x).float()
        nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum")
        total_nll += float(nll.item())
        total_tok += y.numel()
    bpb = total_nll / math.log(2.0) / max(1, n_bytes)
    return {"task_type": "bits_per_byte", "n_tokens": int(total_tok), "n_bytes": int(n_bytes),
            "nll_per_token": total_nll / max(1, total_tok), "ppl": math.exp(min(20.0, total_nll / max(1, total_tok))),
            "bits_per_byte": bpb}


def run_lambada(model, tok, device, max_seq, limit):
    from datasets import load_dataset
    # EleutherAI/lambada_openai is the OpenAI LAMBADA test split (5153 passages).
    # It stores one 'text' field per passage; the standard protocol takes the last
    # whitespace-delimited word as the target continuation.
    ds = load_dataset("EleutherAI/lambada_openai", split="test")
    n = min(limit, len(ds)) if limit else len(ds)
    full = 0
    first = 0
    nlls = []
    for i in range(n):
        ex = ds[i]
        if "context" in ex and "completion" in ex:
            ctx_text, cont_text = ex["context"], ex["completion"]
        else:
            text = ex["text"].rstrip()
            cut = text.rfind(" ")
            if cut <= 0:
                continue
            ctx_text, cont_text = text[:cut], text[cut + 1:]
        ctx = encode(tok, ctx_text)
        cont = encode(tok, cont_text)
        if not cont:
            continue
        f, fi = greedy_teacher_acc(model, ctx, cont, device, max_seq)
        full += int(f)
        first += int(fi)
        lp, cnt = score_cont(model, ctx, cont, device, max_seq)
        nlls.append(-lp / max(1, cnt))
    return {"task_type": "last_word", "n": n,
            "acc_exact_teacher_greedy": full / max(1, n),
            "acc_first_token": first / max(1, n),
            "se_exact": math.sqrt(max((full / max(1, n)) * (1 - full / max(1, n)), 1e-9) / max(1, n)),
            "mean_gold_nll_per_tok": float(np.mean(nlls))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--tasks", default="wikitext,lambada,piqa,hellaswag,arceasy,winogrande,openbookqa")
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--limit-wikitext", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, ck = load_model(args.ckpt, device)
    tok = get_tok(args.data)
    max_seq = cfg["seq_len"]
    results = {"checkpoint": args.ckpt, "model_name": args.name or os.path.basename(os.path.dirname(os.path.abspath(args.ckpt))),
               "params": int(model.num_params()), "config": cfg, "limit": args.limit,
               "wikitext_limit": args.limit_wikitext,
               "max_seq": max_seq, "tasks": {}, "notes": {
                   "wikitext": "bits per byte on WikiText-103 raw test; EOS between non-empty lines; tokenizer-specific",
                   "lambada": "strict teacher-forced greedy exact match of all continuation tokens + first-token match",
                   "multiple_choice": "length-normalized log-likelihood of ' '+choice given prompt",
               }}
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    for task in tasks:
        t0 = time.time()
        try:
            if task == "wikitext":
                r = run_wikitext(model, tok, device, max_seq, max_tokens=args.limit_wikitext)
            elif task == "lambada":
                r = run_lambada(model, tok, device, max_seq, args.limit)
            elif task == "piqa":
                from datasets import load_dataset
                ds = load_dataset("lighteval/piqa", split="validation")
                r = mchoice_eval(model, tok, ds, lambda ex: (
                    f"Question: {ex['goal']}\nAnswer:", [ex["sol1"], ex["sol2"]], int(ex["label"])),
                    args.limit, device, max_seq)
            elif task == "hellaswag":
                from datasets import load_dataset
                ds = load_dataset("Rowan/hellaswag", split="validation")
                def be_hs(ex):
                    ends = ex["endings"]
                    if isinstance(ends, str):
                        ends = ast.literal_eval(ends)
                    return (ex["ctx"], list(ends), int(ex["label"]))
                r = mchoice_eval(model, tok, ds, be_hs, args.limit, device, max_seq)
            elif task == "arceasy":
                from datasets import load_dataset
                ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
                def be(ex):
                    labels = list(ex["choices"]["label"])
                    return (f"Question: {ex['question']}\nAnswer:", list(ex["choices"]["text"]),
                            labels.index(ex["answerKey"]))
                r = mchoice_eval(model, tok, ds, be, args.limit, device, max_seq)
            elif task == "winogrande":
                from datasets import load_dataset
                ds = load_dataset("allenai/winogrande", "winogrande_xl", split="validation")
                def be(ex):
                    prefix, suffix = ex["sentence"].split("_", 1)
                    return (prefix, [ex["option1"] + suffix, ex["option2"] + suffix],
                            int(ex["answer"]) - 1)
                r = mchoice_eval(model, tok, ds, be, args.limit, device, max_seq)
            elif task == "openbookqa":
                from datasets import load_dataset
                ds = load_dataset("allenai/openbookqa", "main", split="test")
                def be(ex):
                    labels = list(ex["choices"]["label"])
                    return (f"Question: {ex['question_stem']}\nAnswer:", list(ex["choices"]["text"]),
                            labels.index(ex["answerKey"]))
                r = mchoice_eval(model, tok, ds, be, args.limit, device, max_seq)
            else:
                r = {"error": f"unknown task {task}"}
        except Exception as e:
            import traceback
            r = {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1500:]}
        r["elapsed_s"] = round(time.time() - t0, 1)
        results["tasks"][task] = r
        print(f"[bench] {task}: {json.dumps(r)[:400]}", flush=True)
        with open(os.path.join(args.out, "bench_results.json"), "w", encoding="utf-8") as f:
            json.dump(results, f, indent=1)
    print(f"[bench] done -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
