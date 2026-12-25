"""CPU-optimized fine-tuning with Freeze for Anthracite.

Streamlined version for CPU training with proper gradient flow.
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from anthracite import load_model, generate_chat
from anthracite.model import build_model, count_params
from freeze_core import FreezeMemory, FreezeModel


class FinetuneData:
    def __init__(self, data_prefix: str):
        self.train_ids = np.fromfile(f"{data_prefix}_train_ids.bin", dtype=np.uint16)
        self.train_mask = np.fromfile(f"{data_prefix}_train_mask.bin", dtype=np.uint8)
        self.val_ids = np.fromfile(f"{data_prefix}_val_ids.bin", dtype=np.uint16)
        self.val_mask = np.fromfile(f"{data_prefix}_val_mask.bin", dtype=np.uint8)
        
        with open(f"{data_prefix}_meta.json", 'r') as f:
            self.meta = json.load(f)
        
        # Find example boundaries
        self.train_starts, self.train_ends = self._find_examples(self.train_mask)
        self.val_starts, self.val_ends = self._find_examples(self.val_mask)
        print(f"Loaded: {len(self.train_starts)} train, {len(self.val_starts)} val examples")
    
    def _find_examples(self, mask):
        if len(mask) == 0:
            return np.zeros(0, np.int64), np.zeros(0, np.int64)
        trans = np.where((mask[1:] == 1) & (mask[:-1] == 0))[0] + 1
        starts = np.concatenate([[0], trans]).astype(np.int64)
        ends = np.concatenate([trans, [len(mask)]]).astype(np.int64)
        return starts, ends
    
    def get_batch(self, batch_size: int, seq_len: int, split: str = "train", device: str = "cpu"):
        if split == "train":
            starts, ends = self.train_starts, self.train_ends
            ids_arr, mask_arr = self.train_ids, self.train_mask
        else:
            starts, ends = self.val_starts, self.val_ends
            ids_arr, mask_arr = self.val_ids, self.val_mask
        
        n_ex = len(starts)
        if n_ex == 0:
            return None, None, None
        
        x = np.zeros((batch_size, seq_len), dtype=np.int64)
        y = np.zeros((batch_size, seq_len), dtype=np.int64)
        w = np.zeros((batch_size, seq_len), dtype=np.float32)
        
        for b in range(batch_size):
            ex_idx = random.randint(0, n_ex - 1)
            s, e = int(starts[ex_idx]), int(ends[ex_idx])
            L = min(e - s, seq_len)
            x[b, :L] = ids_arr[s:s+L]
            y[b, :L-1] = ids_arr[s+1:s+L]
            w[b, :L-1] = mask_arr[s+1:s+L].astype(np.float32)
        
        return (torch.from_numpy(x).to(device),
                torch.from_numpy(y).to(device),
                torch.from_numpy(w).to(device))


def evaluate(model, tokenizer, device, prompts, max_new_tokens=48):
    """Quick evaluation."""
    model.eval()
    results = []
    for p in prompts:
        try:
            resp = generate_chat(model, tokenizer, p, max_new_tokens=max_new_tokens, 
                               greedy=True, temperature=0.8, top_k=40, device=device)
            results.append({"prompt": p, "response": resp})
        except Exception as e:
            results.append({"prompt": p, "response": f"ERROR: {e}"})
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default=r"C:\Users\I\OpenAnthracite\release\anthracite-15m-base")
    ap.add_argument("--freeze-data", default=r"C:\Users\I\OpenAnthracite\freeze_data.json")
    ap.add_argument("--finetune-data", default=r"C:\Users\I\OpenAnthracite\finetune_data")
    ap.add_argument("--out-dir", default=r"C:\Users\I\OpenAnthracite\release\anthracite-15m-freeze-cpu")
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--save-every", type=int, default=200)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    
    device = torch.device(args.device)
    
    # Load tokenizer
    tokenizer = Tokenizer.from_file(os.path.join(args.base_model, "tokenizer.json"))
    
    # Load base model
    print("Loading base model...")
    base_model, _ = load_model(args.base_model, device=args.device)
    print(f"Base model params: {count_params(base_model):,}")
    
    # Create Freeze memory
    print("Creating Freeze memory...")
    freeze = FreezeMemory(
        d_model=base_model.cfg["d_model"],
        num_slices=8,
        rank=16
    )
    freeze.load_fact_data(args.freeze_data)
    print(f"Freeze frozen params: {freeze.total_frozen_params():,}")
    
    # Create Freeze-integrated model
    model = FreezeModel(base_model, freeze).to(device)
    print(f"FreezeModel total params: {count_params(model):,}")
    
    # UNFREEZE base model for fine-tuning
    for p in model.base_model.parameters():
        p.requires_grad_(True)
    
    # Freeze adapters stay frozen during fine-tuning
    for slice in freeze.slices:
        slice.freeze()
    
    # Load fine-tune data
    ft_data = FinetuneData(args.finetune_data)
    
    # Optimizer
    opt = torch.optim.AdamW(model.base_model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
    
    def get_lr(step):
        if step < args.warmup:
            return args.lr * step / args.warmup
        progress = (step - args.warmup) / max(1, args.steps - args.warmup)
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * progress)))
    
    # Test prompts
    test_prompts = [
        "What is the capital of France?",
        "What is the capital of Japan?",
        "What is the speed of light?",
        "Who wrote Romeo and Juliet?",
        "What is 2 plus 3?",
        "What is 6 times 7?",
        "Value of pi?",
        "Largest planet?",
        "First man on moon?",
        "Who invented Python?",
    ]
    expected = {
        "What is the capital of France?": ["paris"],
        "What is the capital of Japan?": ["tokyo"],
        "What is the speed of light?": ["299792458", "300000000", "speed of light"],
        "Who wrote Romeo and Juliet?": ["shakespeare"],
        "What is 2 plus 3?": ["5", "five"],
        "What is 6 times 7?": ["42"],
        "Value of pi?": ["3.14", "pi"],
        "Largest planet?": ["jupiter"],
        "First man on moon?": ["neil armstrong", "armstrong"],
        "Who invented Python?": ["guido", "van rossum"],
    }
    
    def check_correct(resp, keywords):
        r = resp.lower()
        return any(k.lower() in r for k in keywords)
    
    os.makedirs(args.out_dir, exist_ok=True)
    
    # Initial eval
    print("\n=== INITIAL EVAL ===")
    init_results = evaluate(model, tokenizer, device, test_prompts)
    for r in init_results:
        corr = check_correct(r["response"], expected.get(r["prompt"], []))
        print(f"Q: {r['prompt']} | A: {r['response'][:60]} | Correct: {corr}")
    
    # Training loop
    print(f"\n=== TRAINING {args.steps} steps ===")
    model.train()
    best_val = float('inf')
    t0 = time.time()
    
    for step in range(1, args.steps + 1):
        # LR schedule
        lr = get_lr(step)
        for g in opt.param_groups:
            g["lr"] = lr
        
        # Get batch
        x, y, w = ft_data.get_batch(args.batch, args.seq, "train", str(device))
        if x is None:
            break
        
        opt.zero_grad(set_to_none=True)
        
        logits = model(x, use_freeze=False)  # No Freeze during fine-tuning
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), reduction="none")
        loss = (loss * w.view(-1)).sum() / w.sum().clamp_min(1.0)
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.base_model.parameters(), 1.0)
        opt.step()
        
        if step % 50 == 0:
            elapsed = time.time() - t0
            print(f"  Step {step}/{args.steps} | loss={loss.item():.4f} | lr={lr:.2e} | {elapsed:.1f}s")
        
        # Evaluation
        if step % args.eval_every == 0:
            model.eval()
            with torch.no_grad():
                vx, vy, vw = ft_data.get_batch(min(16, args.batch), args.seq, "val", str(device))
                if vx is not None:
                    vlogits = model(vx, use_freeze=False)
                    vloss = F.cross_entropy(vlogits.view(-1, vlogits.size(-1)), vy.view(-1), reduction="none")
                    vloss = (vloss * vw.view(-1)).sum() / vw.sum().clamp_min(1.0)
                    print(f"  Val loss: {vloss.item():.4f}")
                    if vloss.item() < best_val:
                        best_val = vloss.item()
                        torch.save({
                            "model_state_dict": model.base_model.state_dict(),
                            "freeze_state_dict": freeze.state_dict(),
                            "step": step,
                            "val_loss": best_val,
                            "args": vars(args)
                        }, os.path.join(args.out_dir, "best_model.pt"))
            
            # Quick test
            test_results = evaluate(model, tokenizer, device, test_prompts[:5])
            for r in test_results:
                corr = check_correct(r["response"], expected.get(r["prompt"], []))
                print(f"    {r['prompt']} -> {r['response'][:50]} | {corr}")
            model.train()
        
        # Save
        if step % args.save_every == 0:
            torch.save({
                "model_state_dict": model.base_model.state_dict(),
                "freeze_state_dict": freeze.state_dict(),
                "step": step,
                "args": vars(args)
            }, os.path.join(args.out_dir, f"ckpt_step{step}.pt"))
    
    # Final evaluation
    print("\n=== FINAL EVAL ===")
    final = evaluate(model, tokenizer, device, test_prompts)
    correct = 0
    for r in final:
        corr = check_correct(r["response"], expected.get(r["prompt"], []))
        correct += int(corr)
        print(f"Q: {r['prompt']}")
        print(f"  A: {r['response'][:80]}")
        print(f"  Correct: {corr}")
    
    print(f"\nAccuracy: {correct}/{len(test_prompts)}")
    
    # Save final
    torch.save({
        "model_state_dict": model.base_model.state_dict(),
        "freeze_state_dict": freeze.state_dict(),
        "step": args.steps,
        "args": vars(args)
    }, os.path.join(args.out_dir, "final_model.pt"))
    
    # Copy config/tokenizer
    import shutil
    shutil.copy(os.path.join(args.base_model, "config.json"), os.path.join(args.out_dir, "config.json"))
    shutil.copy(os.path.join(args.base_model, "tokenizer.json"), os.path.join(args.out_dir, "tokenizer.json"))
    
    # Update config
    with open(os.path.join(args.out_dir, "config.json"), 'r') as f:
        cfg = json.load(f)
    cfg["freeze"] = {"enabled": True, "num_slices": 8, "rank": 16, 
                     "total_frozen_params": freeze.total_frozen_params(),
                     "active_slices": list(freeze.active_slices)}
    with open(os.path.join(args.out_dir, "config.json"), 'w') as f:
        json.dump(cfg, f, indent=1)
    
    print(f"\nSaved to {args.out_dir}")
    print(f"Total time: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()