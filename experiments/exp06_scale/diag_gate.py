"""Diagnostics for gate behaviour on cached hidden states (dev/smoke only)."""
import argparse, json, os, sys
import numpy as np
import torch
import torch.nn.functional as F
from exp6_freeze import load_model
from exp6_gate import (compute_info, load_freeze_bundle, GateMLP,
                       gate_weights, summarize_split, paired_boot)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--freeze", required=True)
    ap.add_argument("--out", required=True, help="gate eval dir containing gate.pt")
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--windows", type=int, default=16)
    args = ap.parse_args()
    device = torch.device("cpu")
    meta = json.load(open(os.path.join(args.data, "splits.json")))
    tokens = np.memmap(os.path.join(args.data, "tokens.bin"), dtype=np.uint16, mode="r")
    model, cfg, _ = load_model(args.ckpt, device)
    fr = load_freeze_bundle(args.freeze)
    E = model.tok_emb.weight.detach().float().cpu()
    st = torch.load(os.path.join(args.out, "gate.pt"), map_location="cpu", weights_only=False)
    mean, std = st["mean"], st["std"]
    for sp in ["calib_mem", "calib_gen", "test_mem", "test_gen"]:
        info = compute_info(model, tokens, meta["splits"][sp], args.seq, args.windows, fr, E, device, seed=0)
        nb = info["nll_base"].astype(np.float64)
        nc = info["nll_c"].astype(np.float64)
        gains = nb[:, None] - nc
        oracle_gain = np.maximum(0.0, gains.max(axis=1)).mean()
        best = gains.argmax(axis=1)
        no_gain = gains.max(axis=1) <= 0
        print(f"\n== {sp}: base {nb.mean():.4f} oracle_gain {oracle_gain:.5f} "
              f"frac_rows_cand_better {1-no_gain.mean():.3f}")
        for i in range(4):
            print(f"  cand{i}: mean_gain {gains[:,i].mean():+.5f} frac_better {(gains[:,i]>0).mean():.3f}")
        print(f"  best-index hist {np.bincount(best, minlength=4).tolist()} none_best {no_gain.mean():.3f}")
        # correlation of features with actual candidate gains
        Fm = info["feats"].astype(np.float64)
        names = ["ent", "p1", "margin", "logent", "sim0", "sim1", "sim2", "sim3",
                 "gap0", "gap1", "gap2", "hnorm"]
        for i in range(4):
            names += [f"c{i}_{s}" for s in ["dent", "dp1", "dmargin", "same", "kl", "cos"]]
        corr = []
        for j in range(Fm.shape[1]):
            a = Fm[:, j]
            if a.std() < 1e-9:
                corr.append(0.0); continue
            for i in range(4):
                pass
        # candidate-specific feature correlations
        for i in range(4):
            fi = [12 + i * 6 + q for q in range(6)]
            cs = []
            for j in fi:
                a = Fm[:, j]
                if a.std() < 1e-12:
                    cs.append(0.0)
                else:
                    cs.append(float(np.corrcoef(a, gains[:, i])[0, 1]))
            print(f"  cand{i} feat-gain corr (dent,dp1,dmargin,same,kl,cos): " +
                  " ".join(f"{v:+.3f}" for v in cs))
        print(f"  sim0 mean {Fm[:,4].mean():.3f} std {Fm[:,4].std():.3f}")

if __name__ == "__main__":
    main()
