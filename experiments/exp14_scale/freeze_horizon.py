"""Exp14 Part A: Freeze at Real Scale on Horizon-10M.

Pipeline:
1. Load Horizon-10M pretrained model
2. Stream FineWeb-Edu tokens, run forward passes, extract hidden states
3. Subsample hidden states for K-means clustering (K=256)
4. Assign all positions to clusters
5. Train per-cluster rank-8 LoRA adapters
6. Train gate MLP to route at inference
7. Evaluate: base vs Freeze vs dense RAG on FineWeb val + benchmarks

This is the FIRST real-scale Freeze test (10M params, 50M+ tokens).
"""
import argparse, json, math, os, sys, time, gc
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset


class LoRAAdapter(nn.Module):
    """Rank-r LoRA adapter: h -> h + B @ A @ h (residual)."""

    def __init__(self, d_model, rank=8):
        super().__init__()
        self.A = nn.Linear(d_model, rank, bias=False)
        self.B = nn.Linear(rank, d_model, bias=False)
        nn.init.normal_(self.A.weight, 0, 0.01)
        nn.init.zeros_(self.B.weight)

    def forward(self, h):
        return h + self.B(self.A(h))


class FreezeGate(nn.Module):
    """MLP gate: given hidden state features, predict which cluster's LoRA to apply."""

    def __init__(self, n_features, n_clusters, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, n_clusters + 1),  # +1 for "no adapter" class
        )

    def forward(self, features):
        return self.net(features)


def extract_features(h, logits=None):
    """Extract gate features from hidden states (per-position).
    h: (B, T, D), logits: (B, T, V) optional
    Returns: (B, T, n_features) tensor
    """
    feats = []
    # 1. Hidden state norm
    feats.append(h.float().norm(dim=-1, keepdim=True))
    # 2. Hidden state mean
    feats.append(h.float().mean(dim=-1, keepdim=True))
    # 3. Hidden state std
    feats.append(h.float().std(dim=-1, keepdim=True))
    # 4-7. Quartile norms of hidden dims (split d_model into 4 chunks)
    D = h.size(-1)
    q = D // 4
    for i in range(4):
        feats.append(h[..., i*q:(i+1)*q].float().norm(dim=-1, keepdim=True))
    if logits is not None:
        # 8. Logit entropy
        probs = F.softmax(logits.float(), dim=-1)
        entropy = -(probs * (probs + 1e-10).log()).sum(dim=-1, keepdim=True)
        feats.append(entropy)
        # 9. Max logit
        feats.append(logits.float().max(dim=-1, keepdim=True).values)
        # 10. Logit std
        feats.append(logits.float().std(dim=-1, keepdim=True))
    return torch.cat(feats, dim=-1)


@torch.no_grad()
def collect_hidden_states(model, tokenizer, n_tokens, seq_len, batch_size,
                          subsample_every=4, device="cuda", seed=0):
    """Stream FineWeb-Edu, run model forward, collect subsampled hidden states + targets."""
    print(f"[freeze] Collecting hidden states: {n_tokens:,} tokens, subsample every {subsample_every}", flush=True)
    ds = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True)
    
    all_h = []
    all_targets = []
    all_features = []
    tokens_seen = 0
    t0 = time.time()
    buffer = []

    # Hook-based hidden state extraction (works with any HF model)
    hidden_captured = []
    def capture_hook(module, inp, out):
        hidden_captured.append(out.detach())
    norm_layer = None
    for name, mod in model.named_modules():
        if name in ('norm_f', 'model.norm', 'transformer.ln_f', 'ln_f', 'model.final_layernorm'):
            norm_layer = mod
            break
    assert norm_layer is not None, f"Could not find final norm layer in {[n for n,_ in model.named_modules()][:30]}"
    print(f"  Hook on: {type(norm_layer).__name__}", flush=True)

    for doc in ds:
        text = doc.get("text", "")
        if not text.strip():
            continue
        ids = tokenizer.encode(text, add_special_tokens=False)
        buffer.extend(ids)
        
        while len(buffer) >= seq_len + 1:
            chunk = buffer[:seq_len + 1]
            buffer = buffer[seq_len:]  # slide by seq_len (no overlap)
            
            x = torch.tensor([chunk[:-1]], dtype=torch.long, device=device)
            y = torch.tensor([chunk[1:]], dtype=torch.long, device=device)
            
            hidden_captured.clear()
            hook = norm_layer.register_forward_hook(capture_hook)
            out = model(x)
            hook.remove()
            logits = out[0] if isinstance(out, tuple) else out.logits
            h = hidden_captured[0] if hidden_captured else None
            if h is None:
                tokens_seen += seq_len
                continue
            
            # Subsample positions
            positions = list(range(0, seq_len, subsample_every))
            h_sub = h[:, positions, :].cpu()
            y_sub = y[:, positions].cpu()
            feat_sub = extract_features(h[:, positions, :], logits[:, positions, :]).cpu()
            
            all_h.append(h_sub.squeeze(0))
            all_targets.append(y_sub.squeeze(0))
            all_features.append(feat_sub.squeeze(0))
            
            tokens_seen += seq_len
            if tokens_seen % (seq_len * 500) == 0:
                n_vecs = sum(x.size(0) for x in all_h)
                print(f"  tokens={tokens_seen:,}/{n_tokens:,} vecs={n_vecs:,} "
                      f"({time.time()-t0:.0f}s)", flush=True)
            
            if tokens_seen >= n_tokens:
                break
        if tokens_seen >= n_tokens:
            break
    
    H = torch.cat(all_h, dim=0)  # (N, D)
    Y = torch.cat(all_targets, dim=0)  # (N,)
    F_all = torch.cat(all_features, dim=0)  # (N, n_feat)
    print(f"[freeze] Collected {H.size(0):,} hidden vectors, D={H.size(1)}, "
          f"features={F_all.size(1)}, elapsed={time.time()-t0:.1f}s", flush=True)
    return H, Y, F_all


def cluster_hidden_states(H, K=256, max_iter=50, seed=0):
    """K-means clustering on hidden states."""
    print(f"[freeze] K-means: K={K}, N={H.size(0):,}, D={H.size(1)}", flush=True)
    t0 = time.time()
    N, D = H.shape
    rng = np.random.default_rng(seed)
    
    # Initialize with K-means++
    H_np = H.numpy().astype(np.float32)
    idx = [rng.integers(N)]
    for _ in range(1, K):
        dists = np.min(np.sum((H_np[None, :, :] - H_np[idx, None, :]) ** 2, axis=-1), axis=0)
        # Too slow for large N, use simpler init
        break
    # Fallback: random init
    idx = rng.choice(N, K, replace=False)
    centroids = torch.from_numpy(H_np[idx].copy())
    
    for it in range(max_iter):
        # Assign (batch to avoid OOM)
        assignments = torch.zeros(N, dtype=torch.long)
        batch = 50000
        for i in range(0, N, batch):
            h_batch = H[i:i+batch]
            dists = torch.cdist(h_batch.unsqueeze(0), centroids.unsqueeze(0)).squeeze(0)
            assignments[i:i+batch] = dists.argmin(dim=1)
        
        # Update centroids
        new_centroids = torch.zeros_like(centroids)
        counts = torch.zeros(K)
        for k in range(K):
            mask = assignments == k
            if mask.any():
                new_centroids[k] = H[mask].mean(dim=0)
                counts[k] = mask.sum()
            else:
                new_centroids[k] = centroids[k]
        
        shift = (new_centroids - centroids).norm(dim=1).mean()
        centroids = new_centroids
        empty = (counts == 0).sum()
        if (it + 1) % 10 == 0 or it == 0:
            print(f"  iter {it+1}: shift={shift:.6f}, empty={empty}, "
                  f"min/med/max count={int(counts.min())}/{int(counts.median())}/{int(counts.max())}", flush=True)
        if shift < 1e-5:
            break
    
    print(f"[freeze] K-means done in {time.time()-t0:.1f}s, {it+1} iters", flush=True)
    return centroids, assignments, counts


def train_lora_adapters(model, tokenizer, centroids, assignments, H, Y,
                        all_tokens_data, K, rank=8, epochs=3, lr=1e-3, device="cuda"):
    """Train per-cluster LoRA adapters to minimize NLL on cluster's data."""
    print(f"[freeze] Training {K} LoRA adapters, rank={rank}", flush=True)
    t0 = time.time()
    D = centroids.size(1)
    V = model.config.vocab_size
    
    # We need the LM head weights
    lm_head = None
    for name, p in model.named_parameters():
        if "lm_head" in name or (name.endswith(".weight") and p.shape[0] == V and p.shape[1] == D):
            lm_head = p.data.clone().to(device)
            break
    if lm_head is None:
        # Try tied embeddings
        for name, p in model.named_parameters():
            if "embed" in name and p.shape[0] == V:
                lm_head = p.data.clone().to(device)
                break
    assert lm_head is not None, "Could not find LM head"
    print(f"  LM head shape: {lm_head.shape}", flush=True)
    
    adapters = nn.ModuleList([LoRAAdapter(D, rank) for _ in range(K)]).to(device)
    
    # Train each adapter on its cluster's hidden states
    trained = 0
    total_loss_sum = 0.0
    for k in range(K):
        mask = assignments == k
        n_k = int(mask.sum())
        if n_k < 10:
            continue
        
        h_k = H[mask].to(device)  # (n_k, D)
        y_k = Y[mask].to(device)  # (n_k,)
        
        opt = torch.optim.AdamW(adapters[k].parameters(), lr=lr, weight_decay=0.01)
        adapters[k].train()
        
        batch_size = min(2048, n_k)
        for epoch in range(epochs):
            perm = torch.randperm(n_k, device=device)
            epoch_loss = 0.0
            steps = 0
            for i in range(0, n_k, batch_size):
                idx = perm[i:i+batch_size]
                h_batch = h_k[idx]
                y_batch = y_k[idx]
                
                h_adapted = adapters[k](h_batch)
                logits = h_adapted @ lm_head.T  # (batch, V)
                loss = F.cross_entropy(logits, y_batch)
                
                opt.zero_grad()
                loss.backward()
                opt.step()
                epoch_loss += loss.item()
                steps += 1
            epoch_loss /= max(1, steps)
        
        total_loss_sum += epoch_loss * n_k
        trained += 1
        
        if (k + 1) % 50 == 0:
            print(f"  trained {k+1}/{K} adapters ({trained} non-empty), "
                  f"({time.time()-t0:.0f}s)", flush=True)
    
    adapters.eval()
    avg_loss = total_loss_sum / max(1, int(assignments.numel()))
    print(f"[freeze] Trained {trained}/{K} adapters, avg cluster loss={avg_loss:.4f}, "
          f"elapsed={time.time()-t0:.1f}s", flush=True)
    return adapters, lm_head


def train_gate(features, assignments, K, n_feat, epochs=10, lr=1e-3, device="cuda"):
    """Train gate MLP to predict cluster assignment from features."""
    print(f"[freeze] Training gate: {features.size(0):,} examples, {n_feat} features, {K+1} classes", flush=True)
    t0 = time.time()
    gate = FreezeGate(n_feat, K, hidden=64).to(device)
    
    # Add "no adapter" label (class K) for ~10% of random samples as regularization
    N = features.size(0)
    labels = assignments.clone()
    
    opt = torch.optim.AdamW(gate.parameters(), lr=lr, weight_decay=0.01)
    batch_size = 4096
    
    for epoch in range(epochs):
        perm = torch.randperm(N)
        total_loss, total_correct, total = 0.0, 0, 0
        for i in range(0, N, batch_size):
            idx = perm[i:i+batch_size]
            f_batch = features[idx].to(device)
            l_batch = labels[idx].to(device)
            
            logits = gate(f_batch)
            loss = F.cross_entropy(logits, l_batch)
            
            opt.zero_grad()
            loss.backward()
            opt.step()
            
            total_loss += loss.item() * len(idx)
            total_correct += (logits.argmax(1) == l_batch).sum().item()
            total += len(idx)
        
        acc = total_correct / max(1, total)
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"  epoch {epoch+1}: loss={total_loss/total:.4f} acc={acc:.4f}", flush=True)
    
    gate.eval()
    print(f"[freeze] Gate trained: acc={acc:.4f}, elapsed={time.time()-t0:.1f}s", flush=True)
    return gate


@torch.no_grad()
def evaluate_freeze(model, adapters, gate, centroids, lm_head, tokenizer,
                    n_eval_tokens, seq_len, device="cuda", K=256):
    """Evaluate base vs Freeze on FineWeb-Edu validation text."""
    print(f"[freeze] Evaluating on {n_eval_tokens:,} tokens", flush=True)
    ds = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True)
    
    # Skip to validation region (after 100M tokens)
    skip_tokens = 100_000_000
    buffer = []
    skipped = 0
    base_loss_sum, freeze_loss_sum, oracle_loss_sum = 0.0, 0.0, 0.0
    n_tokens_scored = 0
    gate_usage = torch.zeros(K + 1, dtype=torch.long)
    t0 = time.time()
    
    # Hook for hidden states
    hidden_captured = []
    def capture_hook(module, inp, out):
        hidden_captured.append(out.detach())
    norm_layer = None
    for name, mod in model.named_modules():
        if name in ('norm_f', 'model.norm', 'transformer.ln_f', 'ln_f', 'model.final_layernorm'):
            norm_layer = mod
            break
    
    for doc in ds:
        text = doc.get("text", "")
        if not text.strip():
            continue
        ids = tokenizer.encode(text, add_special_tokens=False)
        
        if skipped < skip_tokens:
            skipped += len(ids)
            continue
        
        buffer.extend(ids)
        while len(buffer) >= seq_len + 1:
            chunk = buffer[:seq_len + 1]
            buffer = buffer[seq_len:]
            
            x = torch.tensor([chunk[:-1]], dtype=torch.long, device=device)
            y = torch.tensor([chunk[1:]], dtype=torch.long, device=device)
            
            hidden_captured.clear()
            hook = norm_layer.register_forward_hook(capture_hook)
            out = model(x)
            hook.remove()
            logits_base = out[0] if isinstance(out, tuple) else out.logits
            h = hidden_captured[0] if hidden_captured else None
            if h is None:
                n_tokens_scored += seq_len
                continue
            
            # Base loss
            base_loss = F.cross_entropy(logits_base.squeeze(0), y.squeeze(0), reduction="sum")
            base_loss_sum += base_loss.item()
            
            # Freeze: for each position, find nearest centroid, apply its LoRA
            h_flat = h.squeeze(0)  # (T, D)
            feats = extract_features(h.unsqueeze(0) if h.dim() == 2 else h,
                                     logits_base.unsqueeze(0) if logits_base.dim() == 2 else logits_base)
            feats_flat = feats.squeeze(0)  # (T, n_feat)
            
            # Gate prediction
            gate_logits = gate(feats_flat)  # (T, K+1)
            gate_pred = gate_logits.argmax(dim=1)  # (T,)
            
            # Apply per-position LoRA
            h_freeze = h_flat.clone()
            for t in range(seq_len):
                k = gate_pred[t].item()
                if k < K:  # not "no adapter"
                    h_freeze[t] = adapters[k](h_flat[t:t+1]).squeeze(0)
                    gate_usage[k] += 1
                else:
                    gate_usage[K] += 1
            
            logits_freeze = h_freeze @ lm_head.T
            freeze_loss = F.cross_entropy(logits_freeze, y.squeeze(0), reduction="sum")
            freeze_loss_sum += freeze_loss.item()
            
            # Oracle: use nearest centroid's adapter (best possible routing)
            dists = torch.cdist(h_flat.unsqueeze(0).float(),
                               centroids.unsqueeze(0).to(device).float()).squeeze(0)
            oracle_assign = dists.argmin(dim=1)
            h_oracle = h_flat.clone()
            for t in range(seq_len):
                k = oracle_assign[t].item()
                h_oracle[t] = adapters[k](h_flat[t:t+1]).squeeze(0)
            logits_oracle = h_oracle @ lm_head.T
            oracle_loss = F.cross_entropy(logits_oracle, y.squeeze(0), reduction="sum")
            oracle_loss_sum += oracle_loss.item()
            
            n_tokens_scored += seq_len
            if n_tokens_scored % (seq_len * 100) == 0:
                print(f"  scored {n_tokens_scored:,}/{n_eval_tokens:,} "
                      f"base={base_loss_sum/n_tokens_scored:.4f} "
                      f"freeze={freeze_loss_sum/n_tokens_scored:.4f} "
                      f"oracle={oracle_loss_sum/n_tokens_scored:.4f} "
                      f"({time.time()-t0:.0f}s)", flush=True)
            
            if n_tokens_scored >= n_eval_tokens:
                break
        if n_tokens_scored >= n_eval_tokens:
            break
    
    base_nll = base_loss_sum / max(1, n_tokens_scored)
    freeze_nll = freeze_loss_sum / max(1, n_tokens_scored)
    oracle_nll = oracle_loss_sum / max(1, n_tokens_scored)
    
    # Gate usage stats
    used_adapters = (gate_usage[:K] > 0).sum().item()
    no_adapter_frac = gate_usage[K].item() / max(1, gate_usage.sum().item())
    
    result = {
        "base_nll": round(base_nll, 4),
        "freeze_nll": round(freeze_nll, 4),
        "oracle_nll": round(oracle_nll, 4),
        "freeze_gain": round(base_nll - freeze_nll, 4),
        "oracle_gain": round(base_nll - oracle_nll, 4),
        "gate_vs_oracle_gap": round(freeze_nll - oracle_nll, 4),
        "n_tokens": n_tokens_scored,
        "adapters_used": used_adapters,
        "no_adapter_frac": round(no_adapter_frac, 4),
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"[freeze] RESULTS: {json.dumps(result, indent=1)}", flush=True)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Nebulixlabs/Horizon-10M-Base")
    ap.add_argument("--freeze-tokens", type=int, default=20_000_000)
    ap.add_argument("--eval-tokens", type=int, default=500_000)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--K", type=int, default=256)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--subsample", type=int, default=4)
    ap.add_argument("--lora-epochs", type=int, default=3)
    ap.add_argument("--gate-epochs", type=int, default=10)
    ap.add_argument("--out", default="/content/exp14/freeze")
    args = ap.parse_args()
    
    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda")
    
    # 1. Load model
    t0 = time.time()
    print(f"[freeze] Loading {args.model}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, trust_remote_code=True).float().to(device).eval()
    n_params = sum(p.numel() for p in model.parameters())
    d_model = getattr(model.config, 'hidden_size', None) or getattr(model.config, 'd_model', None) or getattr(model.config, 'n_embd', None)
    vocab = model.config.vocab_size
    print(f"  params={n_params:,} d_model={d_model} vocab={vocab} ({time.time()-t0:.1f}s)", flush=True)
    
    # 2. Collect hidden states
    H, Y, F_all = collect_hidden_states(
        model, tokenizer, args.freeze_tokens, args.seq, args.batch,
        subsample_every=args.subsample, device=device
    )
    n_feat = F_all.size(1)
    
    # 3. Cluster
    centroids, assignments, counts = cluster_hidden_states(H, K=args.K)
    
    # 4. Train LoRA adapters
    adapters, lm_head = train_lora_adapters(
        model, tokenizer, centroids, assignments, H, Y,
        None, args.K, rank=args.rank, epochs=args.lora_epochs, device=device
    )
    
    # 5. Train gate
    gate = train_gate(F_all, assignments, args.K, n_feat,
                      epochs=args.gate_epochs, device=device)
    
    # 6. Evaluate
    result = evaluate_freeze(
        model, adapters, gate, centroids, lm_head, tokenizer,
        args.eval_tokens, args.seq, device=device, K=args.K
    )
    
    # 7. Save everything
    result["config"] = vars(args)
    result["model_params"] = n_params
    result["d_model"] = d_model
    result["n_clusters"] = args.K
    result["n_hidden_vecs"] = int(H.size(0))
    result["cluster_counts"] = {
        "min": int(counts.min()), "median": int(counts.median()),
        "max": int(counts.max()), "empty": int((counts == 0).sum())
    }
    
    # Save artifacts
    torch.save({
        "centroids": centroids,
        "adapters": adapters.state_dict(),
        "gate": gate.state_dict(),
        "lm_head": lm_head.cpu(),
        "config": vars(args),
        "result": result,
    }, os.path.join(args.out, "freeze_checkpoint.pt"))
    
    json.dump(result, open(os.path.join(args.out, "freeze_result.json"), "w"), indent=1)
    print(f"[freeze] Saved to {args.out}", flush=True)
    print(f"[freeze] TOTAL elapsed: {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
