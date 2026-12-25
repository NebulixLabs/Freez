"""Exp32 acceptance test: 20 world-knowledge prompts on GPU (maths, science, physics,
psychology, history, geography, plus reasoning/code), saved as JSON + readable text."""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from tokenizers import Tokenizer
from exp32_core import build_model, count_params
from train_exp32 import model_kwargs_from_cfg
from eval_exp32 import generate_prompts

PROMPTS = [
    ("mathematics", "What is the square root of 144?"),
    ("mathematics", "Solve for x: 3x + 7 = 28."),
    ("mathematics", "What is 15% of 240?"),
    ("physics", "What is the SI unit of force?"),
    ("physics", "State Newton's second law of motion."),
    ("physics", "A 5 kg object accelerates at 4 m/s^2. What is the net force in newtons?"),
    ("chemistry", "What is the chemical formula of water?"),
    ("biology", "What is the basic structural and functional unit of life?"),
    ("astronomy", "How many planets are in the Solar System?"),
    ("psychology", "Who founded the first experimental psychology laboratory in 1879?"),
    ("psychology", "What is classical conditioning?"),
    ("psychology", "What is the average IQ score?"),
    ("history", "In what year did World War II end?"),
    ("history", "Who was the first President of the United States?"),
    ("history", "In what year did the Berlin Wall fall?"),
    ("geography", "What is the capital of Japan?"),
    ("geography", "What is the longest river in Africa?"),
    ("geography", "Which is the largest ocean on Earth?"),
    ("general", "A shop has 35 apples. It gets 18 more and then sells 22. How many apples are left?"),
    ("code", "Write a Python function add(a, b) that returns the sum of a and b."),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/content/exp32/ckpts/pf11m_300m_final.pt")
    ap.add_argument("--tokenizer", default="/content/exp32/data/tokenizer.json")
    ap.add_argument("--out", default="/content/exp32/results/test20_outputs.json")
    ap.add_argument("--max-new", type=int, default=64)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    tok = Tokenizer.from_file(args.tokenizer)
    model = build_model(model_kwargs_from_cfg(cfg), vocab=cfg["vocab_size"], seq_len=max(128, cfg["seq_len"])).to(device)
    model.load_state_dict(ck["state_dict"])
    act = list(range(model.freeze.n_slices))
    if hasattr(model, "set_active_slices"):
        model.set_active_slices(act)
    total = count_params(model); active = model.active_param_count() if hasattr(model, "active_param_count") else total
    print(f"[test20] ckpt={args.ckpt} step={ck.get('step')} tokens={ck.get('tokens')} total={total:,} active={active:,} active_slices={act} device={device}", flush=True)
    inp = [f"<|user|>\n{q}\n<|assistant|>\n" for _, q in PROMPTS]
    t0 = time.time()
    outs = generate_prompts(model, inp, tok, max_new_tokens=args.max_new, batch_size=10)
    rows = []
    for (dom, q), out in zip(PROMPTS, outs):
        rows.append({"domain": dom, "prompt": q, "output": out.strip()})
        print(f"[{dom}] Q: {q}\n  A: {out.strip()[:200]}", flush=True)
    doc = {"ckpt": args.ckpt, "step": ck.get("step"), "tokens": ck.get("tokens"), "total_params": total,
           "active_params": active, "active_slices": act, "device": str(device),
           "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           "max_new_tokens": args.max_new, "elapsed_s": round(time.time() - t0, 1), "results": rows}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(doc, open(args.out, "w"), indent=1)
    with open(args.out + ".txt", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(f"[{r['domain']}] {r['prompt']}\n-> {r['output']}\n\n")
    print(f"[test20] saved {args.out} elapsed={doc['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
