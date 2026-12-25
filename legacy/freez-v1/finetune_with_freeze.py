"""Fine-tune base Anthracite model with Freeze integration.

This script:
1. Loads base pretrained model
2. Attaches Freeze memory with fact-rich data
3. Fine-tunes on custom short Q/A dataset (answer-token loss only)
4. Supports on-demand Freeze slice training during evaluation
5. Evaluates on unseen questions before/after Freeze training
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
from freeze_core import (FreezeMemory, FreezeModel, train_freeze_slice, 
                         on_demand_freeze_train, FreezeSlice)


class FinetuneData:
    """Load fine-tuning data (ids + mask)."""
    
    def __init__(self, data_prefix: str):
        self.train_ids = np.fromfile(f"{data_prefix}_train_ids.bin", dtype=np.uint16)
        self.train_mask = np.fromfile(f"{data_prefix}_train_mask.bin", dtype=np.uint8)
        self.val_ids = np.fromfile(f"{data_prefix}_val_ids.bin", dtype=np.uint16)
        self.val_mask = np.fromfile(f"{data_prefix}_val_mask.bin", dtype=np.uint8)
        
        with open(f"{data_prefix}_meta.json", 'r') as f:
            self.meta = json.load(f)
        
        # Find example boundaries (where mask transitions 0->1)
        self.train_starts, self.train_ends = self._find_examples(self.train_mask)
        self.val_starts, self.val_ends = self._find_examples(self.val_mask)
        
        print(f"Loaded finetune data: {len(self.train_starts)} train examples, {len(self.val_starts)} val examples")
    
    def _find_examples(self, mask):
        """Find example boundaries from mask transitions."""
        if len(mask) == 0:
            return np.zeros(0, np.int64), np.zeros(0, np.int64)
        trans = np.where((mask[1:] == 1) & (mask[:-1] == 0))[0] + 1
        # Each example starts at the first prompt token (where mask=0 before answer)
        # Actually we need the start of each full example
        example_starts = np.concatenate([[0], trans]).astype(np.int64)
        # End is next example start or end of array
        example_ends = np.concatenate([trans, [len(mask)]]).astype(np.int64)
        return example_starts, example_ends
    
    def get_batch(self, batch_size: int, seq_len: int, split: str = "train", device: str = "cpu"):
        """Get a batch of packed examples."""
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
            L = e - s
            if L > seq_len:
                L = seq_len
                e = s + L
            x[b, :L] = ids_arr[s:e]
            # y is shifted by 1 for next-token prediction
            y[b, :L-1] = ids_arr[s+1:e]
            w[b, :L-1] = mask_arr[s+1:e].astype(np.float32)
        
        return (torch.from_numpy(x).to(device),
                torch.from_numpy(y).to(device),
                torch.from_numpy(w).to(device))


def evaluate_model(model, tokenizer, device, test_prompts, max_new_tokens=64, use_freeze=True):
    """Evaluate model on test prompts."""
    model.eval()
    results = []
    
    for prompt in test_prompts:
        try:
            resp = generate_chat(model, tokenizer, prompt, 
                               max_new_tokens=max_new_tokens, 
                               greedy=True, temperature=0.8, top_k=40,
                               device=device)
            results.append({"prompt": prompt, "response": resp, "success": True})
        except Exception as e:
            results.append({"prompt": prompt, "response": "", "success": False, "error": str(e)})
    
    return results


def check_answer_correct(response: str, expected_keywords: list) -> bool:
    """Check if response contains expected keywords."""
    resp_lower = response.lower()
    return any(kw.lower() in resp_lower for kw in expected_keywords)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default=r"C:\Users\I\OpenAnthracite\release\anthracite-15m-base")
    ap.add_argument("--freeze-data", default=r"C:\Users\I\OpenAnthracite\freeze_data.json")
    ap.add_argument("--finetune-data", default=r"C:\Users\I\OpenAnthracite\finetune_data")
    ap.add_argument("--out-dir", default=r"C:\Users\I\OpenAnthracite\release\anthracite-15m-freeze")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--freeze-lr", type=float, default=1e-3)
    ap.add_argument("--freeze-rank", type=int, default=16)
    ap.add_argument("--num-freeze-slices", type=int, default=8)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--save-every", type=int, default=500)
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
        num_slices=args.num_freeze_slices,
        rank=args.freeze_rank
    )
    freeze.load_fact_data(args.freeze_data)
    print(f"Freeze total frozen params: {freeze.total_frozen_params():,}")
    
    # Create Freeze-integrated model
    model = FreezeModel(base_model, freeze).to(device)
    print(f"FreezeModel params: {count_params(model):,}")
    
    # UNFREEZE base model for fine-tuning
    for p in model.base_model.parameters():
        p.requires_grad_(True)
    
    # Load fine-tune data
    print("Loading fine-tune data...")
    ft_data = FinetuneData(args.finetune_data)
    
    # Optimizer for fine-tuning
    opt = torch.optim.AdamW(model.base_model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
    
    # LR scheduler
    def get_lr(step):
        if step < args.warmup:
            return args.lr * step / args.warmup
        return args.lr * 0.1  # simple decay
    
    # Test prompts for evaluation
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
    
    expected_keywords = {
        "What is the capital of France?": ["paris"],
        "What is the capital of Japan?": ["tokyo"],
        "What is the speed of light?": ["299792458", "300000000", "speed of light"],
        "Who wrote Romeo and Juliet?": ["shakespeare", "william shakespeare"],
        "What is 2 plus 3?": ["5", "five"],
        "What is 6 times 7?": ["42", "forty two"],
        "Value of pi?": ["3.14", "pi"],
        "Largest planet?": ["jupiter"],
        "First man on moon?": ["neil armstrong", "armstrong"],
        "Who invented Python?": ["guido", "van rossum"],
    }
    
    # Create output directory
    os.makedirs(args.out_dir, exist_ok=True)
    
    # Initial evaluation (before fine-tuning)
    print("\n=== INITIAL EVALUATION (base model, no Freeze) ===")
    initial_results = evaluate_model(model, tokenizer, device, test_prompts, use_freeze=False)
    for r in initial_results:
        correct = check_answer_correct(r["response"], expected_keywords.get(r["prompt"], []))
        print(f"Q: {r['prompt']}")
        print(f"  A: {r['response'][:100]}")
        print(f"  Correct: {correct}")
    
    # Fine-tuning loop
    print(f"\n=== FINE-TUNING for {args.steps} steps ===")
    model.train()
    step = 0
    best_val_loss = float('inf')
    
    while step < args.steps:
        # Update LR
        lr = get_lr(step)
        for g in opt.param_groups:
            g["lr"] = lr
        
        # Get batch
        x, y, w = ft_data.get_batch(args.batch, args.seq, "train", str(device))
        if x is None:
            break
        
        opt.zero_grad(set_to_none=True)
        
        with torch.autocast(device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
            logits = model(x, use_freeze=False)  # Don't use Freeze during fine-tuning
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), reduction="none")
            loss = (loss * w.view(-1)).sum() / w.sum().clamp_min(1.0)
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.base_model.parameters(), 1.0)
        opt.step()
        
        step += 1
        
        if step % 100 == 0:
            print(f"  Step {step}/{args.steps}, loss={loss.item():.4f}, lr={lr:.2e}")
        
        # Evaluation
        if step % args.eval_every == 0:
            model.eval()
            with torch.no_grad():
                vx, vy, vw = ft_data.get_batch(min(32, args.batch), args.seq, "val", str(device))
                if vx is not None:
                    with torch.autocast(device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
                        vlogits = model(vx, use_freeze=False)
                        vloss = F.cross_entropy(vlogits.view(-1, vlogits.size(-1)), vy.view(-1), reduction="none")
                        vloss = (vloss * vw.view(-1)).sum() / vw.sum().clamp_min(1.0)
                    print(f"  Validation loss: {vloss.item():.4f}")
                    if vloss.item() < best_val_loss:
                        best_val_loss = vloss.item()
                        # Save best model
                        torch.save({
                            "model_state_dict": model.base_model.state_dict(),
                            "freeze_state_dict": freeze.state_dict(),
                            "step": step,
                            "val_loss": best_val_loss,
                            "args": vars(args)
                        }, os.path.join(args.out_dir, "best_model.pt"))
            
            # Test evaluation with Freeze on-demand
            print(f"\n  Test evaluation at step {step}:")
            test_results = evaluate_model(model, tokenizer, device, test_prompts[:5], use_freeze=True)
            for r in test_results:
                correct = check_answer_correct(r["response"], expected_keywords.get(r["prompt"], []))
                print(f"    Q: {r['prompt']}")
                print(f"      A: {r['response'][:80]}")
                print(f"      Correct: {correct}")
            
            model.train()
        
        # Save checkpoint
        if step % args.save_every == 0:
            torch.save({
                "model_state_dict": model.base_model.state_dict(),
                "freeze_state_dict": freeze.state_dict(),
                "step": step,
                "args": vars(args)
            }, os.path.join(args.out_dir, f"checkpoint_step{step}.pt"))
    
    # Final evaluation
    print("\n=== FINAL EVALUATION ===")
    
    # Without Freeze
    print("\n--- Without Freeze ---")
    final_no_freeze = evaluate_model(model, tokenizer, device, test_prompts, use_freeze=False)
    for r in final_no_freeze:
        correct = check_answer_correct(r["response"], expected_keywords.get(r["prompt"], []))
        print(f"Q: {r['prompt']}")
        print(f"  A: {r['response'][:100]}")
        print(f"  Correct: {correct}")
    
    # With Freeze (on-demand training)
    print("\n--- With Freeze (on-demand training) ---")
    final_with_freeze = []
    for prompt in test_prompts:
        # On-demand Freeze training
        od_result = on_demand_freeze_train(model, prompt, tokenizer, str(device))
        print(f"  Freeze routing: {od_result}")
        
        resp = generate_chat(model, tokenizer, prompt, max_new_tokens=64, greedy=True, device=device)
        correct = check_answer_correct(resp, expected_keywords.get(prompt, []))
        final_with_freeze.append({"prompt": prompt, "response": resp, "correct": correct})
        print(f"Q: {prompt}")
        print(f"  A: {resp[:100]}")
        print(f"  Correct: {correct}")
    
    # Summary
    print("\n=== SUMMARY ===")
    initial_correct = sum(1 for r in initial_results if check_answer_correct(r["response"], expected_keywords.get(r["prompt"], [])))
    final_nf_correct = sum(1 for r in final_no_freeze if check_answer_correct(r["response"], expected_keywords.get(r["prompt"], [])))
    final_wf_correct = sum(1 for r in final_with_freeze if r["correct"])
    
    print(f"Initial (base): {initial_correct}/{len(test_prompts)} correct")
    print(f"After fine-tune (no Freeze): {final_nf_correct}/{len(test_prompts)} correct")
    print(f"After fine-tune + Freeze: {final_wf_correct}/{len(test_prompts)} correct")
    print(f"Freeze active slices: {len(freeze.active_slices)}")
    print(f"Freeze active params: {freeze.active_params():,}")
    
    # Save final model package
    print(f"\nSaving final model to {args.out_dir}...")
    
    # Export base model state dict
    final_state = {
        "model_state_dict": model.base_model.state_dict(),
        "freeze_state_dict": freeze.state_dict(),
        "step": step,
        "args": vars(args)
    }
    torch.save(final_state, os.path.join(args.out_dir, "final_model.pt"))
    
    # Copy config and tokenizer
    import shutil
    shutil.copy(os.path.join(args.base_model, "config.json"), os.path.join(args.out_dir, "config.json"))
    shutil.copy(os.path.join(args.base_model, "tokenizer.json"), os.path.join(args.out_dir, "tokenizer.json"))
    
    # Update config with Freeze info
    with open(os.path.join(args.out_dir, "config.json"), 'r') as f:
        config = json.load(f)
    config["freeze"] = {
        "enabled": True,
        "num_slices": args.num_freeze_slices,
        "rank": args.freeze_rank,
        "total_frozen_params": freeze.total_frozen_params(),
        "active_slices": list(freeze.active_slices)
    }
    with open(os.path.join(args.out_dir, "config.json"), 'w') as f:
        json.dump(config, f, indent=1)
    
    print("Done!")


if __name__ == "__main__":
    main()
