"""Exp7: Freeze Intelligence Scaling Study.

Answers:
  1. How many tokens per Freeze-param are needed for meaningful oracle gain?
  2. Does more Freeze corpus make the model "smarter"?
  3. What's the tokens/param efficiency curve for Freeze?

Protocol:
  - Use best trained model (v4_nano or v3_nano at Chinchilla-optimal)
  - Build Freeze index at corpus sizes: 500k, 1M, 2M, 4M, 8M tokens
    (from freeze_fit split of data_cpu)
  - For each: measure oracle gain (nll_oracle - nll_base), cluster quality,
    and compute tokens/param-equivalent in Freeze
  - "Oracle" = best possible routing (uses correct cluster label)

Output: results/freeze_scale/freeze_scale_results.json
"""
import json, math, os, subprocess, sys, time
import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

RESULTS = os.path.join(ROOT, "results", "freeze_scale")
os.makedirs(RESULTS, exist_ok=True)
STATUS = os.path.join(RESULTS, "freeze_scale_status.txt")
env = dict(os.environ, OMP_NUM_THREADS="1", PYTHONUNBUFFERED="1")


def note(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(STATUS, "a") as f:
        f.write(line + "\n")


def run_freeze(ckpt_path, data_path, freeze_tokens, out_dir, seed=0):
    """Build a Freeze index with freeze_tokens from the freeze_fit split."""
    os.makedirs(out_dir, exist_ok=True)
    done = os.path.join(out_dir, "freeze_meta.json")
    if os.path.exists(done):
        note(f"freeze {freeze_tokens//1000}k: already done")
        return True
    # We build a custom splits.json pointing to this corpus size
    # Reuse the existing data but cap freeze_fit tokens
    import json
    base_meta = json.load(open(os.path.join(data_path, "splits.json")))
    custom_splits = dict(base_meta)
    custom_splits["splits"] = dict(base_meta["splits"])
    custom_splits["splits"]["freeze_fit"] = {
        "start": base_meta["splits"]["freeze_fit"]["start"],
        "tokens": freeze_tokens,
    }
    custom_meta_path = os.path.join(out_dir, "custom_splits.json")
    custom_splits["tokenizer"] = base_meta["tokenizer"]
    # Create a symlink-like data dir using the custom splits
    custom_data_dir = os.path.join(out_dir, "data_ref")
    os.makedirs(custom_data_dir, exist_ok=True)
    json.dump(custom_splits, open(os.path.join(custom_data_dir, "splits.json"), "w"), indent=1)
    # Symlink tokens.bin and tokenizer.json
    for fn in ["tokens.bin", "tokenizer.json"]:
        src = os.path.join(data_path, fn)
        dst = os.path.join(custom_data_dir, fn)
        if not os.path.exists(dst):
            try:
                os.symlink(src, dst)
            except Exception:
                import shutil
                shutil.copy2(src, dst)
    t0 = time.time()
    # Adjust k1/k2 based on corpus size for meaningful clusters
    # Need ~200+ samples per fine cluster
    # fine_clusters = k1*k2, samples ≈ freeze_tokens/seq_len
    seq_len = 512
    n_windows = freeze_tokens // seq_len
    target_fine_clusters = max(16, min(1024, n_windows // 10))
    k = max(4, int(target_fine_clusters ** 0.5))
    k = min(k, 32)
    cmd = ["python3", "-u",
           os.path.join(os.path.dirname(ROOT), "exp6_scale", "exp6_freeze.py"),
           "--data", custom_data_dir, "--ckpt", ckpt_path,
           "--out", out_dir, "--seq", "512",
           "--samples", str(min(65536, n_windows)),
           "--sample-prob", "1.0",
           "--k1", str(k), "--k2", str(k), "--kmeans-iters", "12",
           "--rank", "8", "--slice-steps", "80", "--slice-batch", "64",
           "--slice-lr", "0.01", "--slice-wd", "1e-4", "--slice-eval-every", "20",
           "--min-slice-samples", "50", "--max-slice-samples", "1500",
           "--batch-windows", "16", "--seed", str(seed)]
    logf = open(os.path.join(out_dir, "freeze.log"), "w")
    rc = subprocess.call(cmd, cwd=ROOT, stdout=logf, stderr=subprocess.STDOUT, env=env)
    elapsed = time.time() - t0
    note(f"freeze {freeze_tokens//1000}k: rc={rc} k={k} elapsed={elapsed:.0f}s")
    return rc == 0


@torch.no_grad()
def measure_oracle_gain(ckpt_path, freeze_dir, data_path, n_windows=256, seq=512, seed=0):
    """Measure oracle gain: best-cluster NLL vs base NLL on val split."""
    sys.path.insert(0, os.path.join(os.path.dirname(ROOT), "exp6_scale"))
    from exp6_freeze import load_model, load_freeze_bundle
    from exp7_core import build_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Load model
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    arch = cfg.get("arch", "v3")
    # Build model from cfg
    if arch == "v4_mole":
        from exp7_core import AnthraciteV4
        model = AnthraciteV4(**{k: v for k, v in cfg.items() if k != "arch"}).to(device)
    elif arch == "standard":
        from exp7_core import StandardTransformer
        model = StandardTransformer(**{k: v for k, v in cfg.items() if k != "arch"}).to(device)
    else:
        from exp7_core import GrowableAnthraciteV3
        model = GrowableAnthraciteV3(**{k: v for k, v in cfg.items() if k != "arch"}).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()

    # Load freeze bundle
    fr = load_freeze_bundle(freeze_dir)
    meta = json.load(open(os.path.join(data_path, "splits.json")))
    tokens = np.memmap(os.path.join(data_path, "tokens.bin"), dtype=np.uint16, mode="r")

    # Eval on val split
    val_split = meta["splits"]["val"]
    max_w = val_split["tokens"] // seq
    rng = np.random.default_rng(seed)
    idx = rng.choice(max_w, size=min(n_windows, max_w), replace=False)
    idx.sort()

    E = model.tok_emb.weight.detach().float().to(device)
    nll_base_all = []
    nll_oracle_all = []

    for wi in idx:
        pos = val_split["start"] + wi * seq
        ids = torch.from_numpy(np.array(tokens[pos:pos + seq], dtype=np.int64)).unsqueeze(0).to(device)
        x, y = ids[:, :-1], ids[:, 1:]
        h = model.forward_hidden(x)
        logits_base = h @ E.T
        nll_b = float(F.cross_entropy(logits_base.view(-1, E.size(0)), y.view(-1)))
        nll_base_all.append(nll_b)

        # Oracle: try all clusters, pick best
        # Use the centroids to find nearest cluster
        # Stage 1: find best k1 centroid
        h_last = h.mean(dim=1).float()  # (1, d)
        h_norm = F.normalize(h_last, dim=-1)
        c1 = F.normalize(fr["c1"].float().to(device), dim=-1)  # (k1, d)
        sim1 = (h_norm @ c1.T)  # (1, k1)
        # Stage 2: find best k2 centroid within best k1
        best_k1 = sim1.argmax().item()
        c2 = F.normalize(fr["c2"][best_k1].float().to(device), dim=-1)  # (k2, d)
        sim2 = (h_norm @ c2.T)
        best_k2 = sim2.argmax().item()
        slice_idx = best_k1 * fr["c2"].size(1) + best_k2

        # Apply oracle slice
        if slice_idx < fr["W_in"].size(0):
            w_in = fr["W_in"][slice_idx].to(device).float()   # (rank, d)
            w_out = fr["W_out"][slice_idx].to(device).float()  # (d, rank)
            gate_in = fr.get("gwin", fr["W_in"])[slice_idx].to(device).float()
            gate_out = fr.get("gwout", fr["W_out"])[slice_idx].to(device).float()
            h_flat = h.view(-1, h.size(-1)).float()
            mid = h_flat @ w_in.T
            g = torch.sigmoid(h_flat @ gate_in.T)
            h_adapted = h_flat + (g * mid) @ w_out.T
            logits_oracle = h_adapted.view_as(h) @ E.T
            nll_o = float(F.cross_entropy(logits_oracle.view(-1, E.size(0)), y.view(-1)))
        else:
            nll_o = nll_b
        nll_oracle_all.append(nll_o)

    base_mean = float(np.mean(nll_base_all))
    oracle_mean = float(np.mean(nll_oracle_all))
    oracle_gain_pct = 100.0 * (base_mean - oracle_mean) / base_mean

    # Count freeze index sizes
    fm = json.load(open(os.path.join(freeze_dir, "freeze_meta.json")))
    corpus_tokens = fm.get("corpus_tokens", fm.get("n_tokens", 0))
    freeze_bytes = sum(
        os.path.getsize(os.path.join(freeze_dir, fn))
        for fn in ["centroids.pt", "experts.pt", "codes1.npy", "codes2.npy", "freeze_meta.json"]
        if os.path.exists(os.path.join(freeze_dir, fn))
    ) + (os.path.getsize(ckpt_path) * 0 if True else 0)
    freeze_param_equiv = freeze_bytes / 4

    return {
        "corpus_tokens": corpus_tokens,
        "nll_base": round(base_mean, 5),
        "nll_oracle": round(oracle_mean, 5),
        "oracle_gain_pct": round(oracle_gain_pct, 3),
        "oracle_gain_nll": round(base_mean - oracle_mean, 5),
        "n_windows": len(nll_base_all),
        "freeze_bytes": freeze_bytes,
        "freeze_param_equiv": int(freeze_param_equiv),
        "corpus_tokens_per_freeze_param": round(
            corpus_tokens / max(1, freeze_param_equiv), 3),
        "k1": fm.get("k1"), "k2": fm.get("k2"),
        "slices_trained": fm.get("slices_trained", 0),
        "slices_total": fm.get("slices_total", 0),
    }


def main():
    # Find best checkpoint (Chinchilla-optimal v3_nano or v4_nano)
    candidate_ckpts = [
        ("v3_nano_10M", os.path.join(ROOT, "results", "ratio_runs", "v3_nano_10M", "final.pt")),
        ("v3_nano_20M", os.path.join(ROOT, "results", "ratio_runs", "v3_nano_20M", "final.pt")),
        ("v4_nano_10M", os.path.join(ROOT, "results", "ratio_runs", "v4_nano_10M", "final.pt")),
    ]
    ckpt_path = None
    ckpt_name = None
    for name, p in candidate_ckpts:
        if os.path.exists(p):
            ckpt_path, ckpt_name = p, name
            break
    if ckpt_path is None:
        note("No checkpoint found; waiting...")
        t0 = time.time()
        while ckpt_path is None and time.time() - t0 < 3600:
            for name, p in candidate_ckpts:
                if os.path.exists(p):
                    ckpt_path, ckpt_name = p, name
                    break
            if ckpt_path is None:
                time.sleep(30)
    if ckpt_path is None:
        note("ERROR: no checkpoint found after timeout")
        return

    note(f"Using checkpoint: {ckpt_name} -> {ckpt_path}")
    DATA = "/content/anthracite/exp7/data_cpu"

    # Freeze corpus sizes to test
    sizes = [500_000, 1_000_000, 2_000_000, 4_000_000, 8_000_000]
    all_results = {}

    for corpus_tokens in sizes:
        tag = f"freeze_{corpus_tokens//1000}k"
        out_dir = os.path.join(RESULTS, tag)
        note(f"Building freeze index: {corpus_tokens:,} tokens -> {tag}")
        ok = run_freeze(ckpt_path, DATA, corpus_tokens, out_dir)
        if not ok:
            note(f"  SKIP: freeze failed for {tag}")
            continue
        note(f"  Measuring oracle gain...")
        try:
            metrics = measure_oracle_gain(ckpt_path, out_dir, DATA, n_windows=128, seed=0)
            metrics["tag"] = tag
            metrics["corpus_tokens"] = corpus_tokens
            all_results[tag] = metrics
            note(f"  {tag}: base_nll={metrics['nll_base']:.4f} oracle_nll={metrics['nll_oracle']:.4f} "
                 f"gain={metrics['oracle_gain_pct']:.2f}% "
                 f"tok/freeze_param={metrics['corpus_tokens_per_freeze_param']:.2f} "
                 f"slices={metrics['slices_trained']}/{metrics['slices_total']}")
        except Exception as e:
            note(f"  ERROR measuring oracle for {tag}: {e}")

    # Summary
    result = {
        "checkpoint": ckpt_name,
        "checkpoint_path": ckpt_path,
        "results": all_results,
    }
    out_path = os.path.join(RESULTS, "freeze_scale_results.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=1)
    note(f"Freeze scale results saved -> {out_path}")

    # Print table
    print("\n=== Freeze Intelligence Scaling ===")
    print(f"{'Corpus':>10}  {'tok/FreezePrm':>14}  {'Base NLL':>9}  "
          f"{'Oracle NLL':>11}  {'Oracle Gain%':>13}  {'Slices':>10}")
    for tag, m in sorted(all_results.items(), key=lambda x: x[1]["corpus_tokens"]):
        print(f"{m['corpus_tokens']:>10,}  {m['corpus_tokens_per_freeze_param']:>14.2f}  "
              f"{m['nll_base']:>9.4f}  {m['nll_oracle']:>11.4f}  "
              f"{m['oracle_gain_pct']:>13.2f}%  "
              f"{m['slices_trained']:>5}/{m['slices_total']:<5}")


if __name__ == "__main__":
    main()
