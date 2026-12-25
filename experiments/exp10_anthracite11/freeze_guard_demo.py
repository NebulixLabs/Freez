"""Quick FreezeGuard demo showing improved cluster quality."""
import argparse, json, math, os, sys, time
import numpy as np
import torch, torch.nn.functional as F

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--n_samples", type=int, default=4096)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from anthracite11_core import Anthracite11, HorizonLike
    from freeze_guard import BalancedKMeans, FreezeGuardGate
    import numpy as np

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    cfg2 = {k: v for k, v in cfg.items() if k not in ("arch",)}
    if "n_layers" in cfg2:
        m = HorizonLike(**cfg2)
    else:
        m = Anthracite11(**cfg2)
    m.load_state_dict(ck["state_dict"])
    m.to(device).eval()

    meta = json.load(open(os.path.join(args.data, "splits.json")))
    tokens = np.memmap(os.path.join(args.data, "tokens.bin"), dtype=np.uint16, mode="r")
    split = meta["splits"]["val"]
    seq = 128
    max_w = split["tokens"] // seq

    # Collect hidden states
    print(f"[FreezeGuard Demo] Collecting {args.n_samples} samples...")
    rng = np.random.default_rng(42)
    idx = np.sort(rng.choice(max_w, size=min(args.n_samples, max_w), replace=False))
    hidden_states, targets = [], []
    t0 = time.time()
    with torch.no_grad():
        for wi in idx[:args.n_samples]:
            pos = split["start"] + wi * seq
            ids = torch.from_numpy(np.array(tokens[pos:pos+seq], dtype=np.int64)).unsqueeze(0).to(device)
            x, y = ids[:, :-1], ids[:, 1:]
            h = m.forward_hidden(x)
            # Use mean-pooled hidden state as cluster key
            hidden_states.append(h.mean(dim=1).squeeze(0).cpu().float().numpy())
            targets.append(int(y[0, -1].item()))

    H = np.array(hidden_states)
    print(f"Collected {len(H)} samples in {time.time()-t0:.1f}s. Shape: {H.shape}")

    # Compare: standard K-means vs BalancedKMeans
    from sklearn.cluster import KMeans as SKKMeans
    results = {}
    for name, use_balanced in [("standard_kmeans", False), ("balanced_kmeans", True)]:
        t1 = time.time()
        if use_balanced:
            bkm = BalancedKMeans(k=args.k, min_size_ratio=0.5, seed=42)
            labels = bkm.fit(H)
        else:
            km = SKKMeans(n_clusters=args.k, random_state=42, n_init=1)
            labels = km.fit_predict(H)
        sizes = np.bincount(labels, minlength=args.k)
        empty = int(sum(1 for s in sizes if s == 0))
        tiny = int(sum(1 for s in sizes if 0 < s < 10))
        print(f"\n{name}:")
        print(f"  Cluster sizes: min={sizes.min()} max={sizes.max()} mean={sizes.mean():.1f}")
        print(f"  Empty clusters: {empty}  Tiny (<10): {tiny}")
        print(f"  Time: {time.time()-t1:.2f}s")
        results[name] = {"min_size": int(sizes.min()), "max_size": int(sizes.max()),
                          "mean_size": round(float(sizes.mean()), 1),
                          "empty_clusters": empty, "tiny_clusters": tiny}

    print(f"\n[FreezeGuard Demo] BalancedKMeans eliminates empty clusters: "
          f"{results['standard_kmeans']['empty_clusters']} → {results['balanced_kmeans']['empty_clusters']}")

    # Also test FreezeGuardGate feature extraction
    h_t = torch.from_numpy(H[:64]).float().to(device)
    E = m.tok_emb.weight.detach().float()
    logits_sample = h_t @ E.T
    feats = FreezeGuardGate.extract_features(h_t, logits_sample)
    print(f"\nFreezeGuardGate features: {feats.shape} (48 vs Exp6's 36)")

    output = {
        "k": args.k, "n_samples": len(H), "d_model": H.shape[1],
        "kmeans_comparison": results,
        "gate_features_dim": feats.shape[-1],
        "note": "BalancedKMeans ensures all clusters get enough samples for LoRA training",
    }
    json.dump(output, open(args.out, "w"), indent=1)
    print(f"\nFreezeGuard demo saved → {args.out}")


if __name__ == "__main__":
    main()
