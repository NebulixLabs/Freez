"""Ask the Exp35 KB model a batch of Hinglish/Hindi questions.
Run from: experiments/exp35_freeze_kb/  (python3 scripts/ask_kb.py)
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # so freeze_kb.py finds exp32_core.py in the same folder

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from freeze_kb import load_base_model  # noqa: E402


def greedy_generate(model, tok, prompt, max_new=40, stop_id=6):
    ids = tok.encode(prompt, add_special_tokens=False).ids
    if not ids:
        ids = [1]  # EOS
    x = torch.tensor([ids], dtype=torch.long)
    model.eval()
    with torch.no_grad():
        for _ in range(max_new):
            logits = model(x)
            nxt = int(torch.argmax(logits[0, -1, :]).item())
            x = torch.cat([x, torch.tensor([[nxt]], dtype=torch.long)], dim=1)
            if nxt == stop_id:
                break
    return tok.decode(x[0].tolist())


def ask(model, tok, question, label="", max_new=40):
    prompt = f"<|user|>\n{question}\n<|assistant|>\n"
    out = greedy_generate(model, tok, prompt, max_new=max_new)
    # strip the prompt echo if present
    answer = out
    marker = "<|assistant|>\n"
    if marker in out:
        answer = out.split(marker, 1)[1]
    # cut at <|end|>
    if "<|end|>" in answer:
        answer = answer.split("<|end|>", 1)[0]
    answer = answer.strip()
    print(f"[{label}] Q: {question}")
    print(f"     A: {answer}")
    print()
    return answer


def main():
    ckpt = os.path.join(HERE, "..", "ckpts", "kb_cpu_pilot_final.pt")
    tok_path = os.path.join(HERE, "..", "data", "tokenizer.json")
    model, cfg, ck, info = load_base_model(ckpt)
    tok = Tokenizer.from_file(tok_path)
    print(f"Loaded KB model: base={info['base_params']} kb={info['kb_params']} total={info['total_params']}")
    print(f"kb_trained={ck.get('kb_trained')} kb_active={ck.get('kb_active')}")
    print("=" * 60)

    questions = [
        ("name", "what is your name?"),
        ("name_hi", "tumhara naam kya hai?"),
        ("pm", "who is pm of india?"),
        ("garlic", "garlic kis colour ka hota hai?"),
        ("tomato", "tomato kis colour ka hota hai?"),
        ("toilet_acid", "toilet clean karne ke liye konsa acid use karte hai aur usska symbol kya hai?"),
        ("maharana_city", "maharana pratap konse sheher se th?"),
        ("maharana_caste", "maharana pratap konse jati ke the?"),
    ]
    for label, q in questions:
        ask(model, tok, q, label=label)

    print("=" * 60)
    print("Done.")


if __name__ == "__main__":
    main()
