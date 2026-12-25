"""
Experiment 4 - Defreeze core (growable Anthracite, small-scale edition)
=======================================================================
Concept
-------
The model has two parameter groups:

  BASE (always active)  : embeddings + looped AnthraciteBlock + ln_f +
                          lm_head + query_proj. Trained on the 200-token set ONLY.
  POOL (frozen storage) : N_EXPERTS low-rank "expert slices", each a residual
                          MLP adapter on the final hidden state:
                              h' = h + W_out @ GELU(W_in @ h)
                          W_in: (r, d), W_out: (d, r)  ->  2*r*d params / slice.

The 1400-token Freeze set is NEVER trained into BASE. It is encoded to vectors
by the trained BASE model and stored in an indexed Freeze vector store:

    key   = normalize(query_proj(h_t))      (d_memory,)
    value = h_t                             (d_model,)
    owner = expert slice bound to this position (chunk of CHUNK tokens)
    token = next token at this position

At inference a router checks the BASE next-token entropy at the current
position. If entropy > tau the model "does not know" and asks Freeze:

    q = normalize(query_proj(h))  ->  nearest key  ->  owner slice c
    ->  if slice c is still frozen: DEFREEZE it (active params += 2*r*d)
    ->  logits = lm_head(h + W_out[c] @ GELU(W_in[c] @ h))

So active parameters grow at inference: base + (# distinct defrozen slices) *
slice_params.  No defreeze -> only BASE is active.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from anthracite_core import AnthraciteBlock


# ---------------------------------------------------------------------------
# Expert slice pool (frozen, non-gradient buffers)
# ---------------------------------------------------------------------------
class ExpertPool(nn.Module):
    def __init__(self, n_experts: int, d_model: int, rank: int):
        super().__init__()
        self.n_experts = n_experts
        self.d_model = d_model
        self.rank = rank
        self.register_buffer("W_in",  torch.zeros(n_experts, rank, d_model))
        self.register_buffer("W_out", torch.zeros(n_experts, d_model, rank))
        self.register_buffer("written", torch.zeros(n_experts, dtype=torch.bool))

    @property
    def slice_params(self) -> int:
        return 2 * self.rank * self.d_model

    def write(self, idx: int, w_in: torch.Tensor, w_out: torch.Tensor):
        with torch.no_grad():
            self.W_in[idx].copy_(w_in.detach())
            self.W_out[idx].copy_(w_out.detach())
            self.written[idx] = True

    def apply(self, idx: int, h: torch.Tensor) -> torch.Tensor:
        """Residual expert mix: h + W_out @ GELU(W_in @ h). h: (..., d_model)."""
        z = F.gelu(F.linear(h, self.W_in[idx]))
        return h + F.linear(z, self.W_out[idx])

    def logits(self, idx: int, h: torch.Tensor, lm_head: nn.Linear) -> torch.Tensor:
        return lm_head(self.apply(idx, h))


# ---------------------------------------------------------------------------
# Growable base model (Anthracite 1 style: single looped block)
# ---------------------------------------------------------------------------
class GrowableModel(nn.Module):
    def __init__(
        self,
        vocab_size: int = 640,
        d_model: int = 64,
        n_heads: int = 4,
        d_ff: int = 256,
        n_loops: int = 4,
        max_seq_len: int = 64,
        d_memory: int = 64,
        tie_weights: bool = True,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_ff = d_ff
        self.n_loops = n_loops
        self.max_seq_len = max_seq_len
        self.d_memory = d_memory
        self.tie_weights = tie_weights

        self.tok_emb  = nn.Embedding(vocab_size, d_model)
        self.pos_emb  = nn.Embedding(max_seq_len, d_model)
        self.iter_emb = nn.Embedding(n_loops, d_model)
        self.drop     = nn.Dropout(dropout)
        self.block    = AnthraciteBlock(d_model, n_heads, d_ff, dropout)
        self.ln_f     = nn.LayerNorm(d_model)
        self.lm_head  = nn.Linear(d_model, vocab_size, bias=False)
        if tie_weights:
            self.lm_head.weight = self.tok_emb.weight

        # Part of BASE: projects hidden state to the Freeze key space.
        self.query_proj = nn.Linear(d_model, d_memory, bias=False)

        self._init_weights()
        self.register_buffer(
            "_causal_mask",
            torch.tril(torch.ones(max_seq_len, max_seq_len)).unsqueeze(0).unsqueeze(0),
            persistent=False,
        )

    def _init_weights(self):
        for name, p in self.named_parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
            elif "bias" in name:
                nn.init.zeros_(p)

    # -- parameter accounting -------------------------------------------------
    def base_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, input_ids: torch.Tensor, return_hidden: bool = False) -> dict:
        B, T = input_ids.shape
        dev = input_ids.device
        pos = torch.arange(T, device=dev).unsqueeze(0)
        x = self.drop(self.tok_emb(input_ids) + self.pos_emb(pos))
        mask = self._causal_mask[:, :, :T, :T]

        for li in range(self.n_loops):
            ie = self.iter_emb(torch.tensor(li, device=dev))
            x = x + ie.unsqueeze(0).unsqueeze(0)
            x = self.block(x, mask)

        x = self.ln_f(x)
        logits = self.lm_head(x)
        out = {"logits": logits}
        if return_hidden:
            out["hidden"] = x
        return out


# ---------------------------------------------------------------------------
# Freeze vector index (frozen, non-gradient)
# ---------------------------------------------------------------------------
class FreezeIndex:
    """
    Indexed store of the Freeze corpus in vector form:

      keys       (N, d_memory) : L2-normalised query_proj(h_t) for each position
      values     (N, d_model)  : the data vectors h_t themselves
      owner      (N,)          : expert slice bound to the position's chunk
      token_ids  (N,)          : next token stored at this position
      positions  (N,)          : global token position in the Freeze stream
    """

    def __init__(self, keys, values, owner, token_ids, positions, n_experts):
        self.keys = F.normalize(keys.float(), dim=-1)
        self.values = values.float().clone()
        self.owner = owner.long().clone()
        self.token_ids = token_ids.long().clone()
        self.positions = positions.long().clone()
        self.n_experts = n_experts

    def __len__(self):
        return self.keys.shape[0]

    def search(self, q: torch.Tensor, k: int = 1):
        qn = F.normalize(q.float(), dim=-1)
        sims = qn @ self.keys.T
        return sims.topk(k, dim=-1)

    def state_dict(self):
        return {
            "keys": self.keys,
            "values": self.values,
            "owner": self.owner,
            "token_ids": self.token_ids,
            "positions": self.positions,
            "n_experts": self.n_experts,
        }


# ---------------------------------------------------------------------------
# Stream utilities (non-overlapping windows of `window` tokens)
# ---------------------------------------------------------------------------
def make_windows(ids, window: int = 64, pad_id: int = 0):
    """Split a token stream into non-overlapping windows, padded on the right."""
    chunks = [list(ids[i:i + window]) for i in range(0, len(ids), window)]
    X = torch.full((len(chunks), window), pad_id, dtype=torch.long)
    lens = torch.tensor([len(c) for c in chunks], dtype=torch.long)
    for i, c in enumerate(chunks):
        X[i, :len(c)] = torch.tensor(c, dtype=torch.long)
    return X, lens


def target_matrix(ids, X, lens, window: int = 64):
    """Next-token targets aligned with windows. Positions with no next token = -100.

    For every window position p < L, target = stream[t+1] where t = w*window+p,
    so the last position of a non-final window predicts the first token of the
    next window (no stream boundary is lost).
    """
    N = len(ids)
    Y = torch.full_like(X, -100)
    for w in range(X.shape[0]):
        L = int(lens[w])
        for p in range(L):
            t = w * window + p
            if t + 1 < N:
                Y[w, p] = int(ids[t + 1])
    return Y


def entropy_from_logits(logits: torch.Tensor) -> torch.Tensor:
    logp = F.log_softmax(logits.float(), dim=-1)
    return -(logp.exp() * logp).sum(dim=-1)


# ---------------------------------------------------------------------------
# Base training on the 200-token stream
# ---------------------------------------------------------------------------
def train_base(model: GrowableModel, ids, epochs: int, lr: float,
               window: int = 64, seed: int = 0, log_path=None):
    torch.manual_seed(seed)
    X, lens = make_windows(ids, window)
    Y = target_matrix(ids, X, lens, window)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.02)
    model.train()
    history = []
    for ep in range(epochs):
        logits = model(X)["logits"]
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), Y.reshape(-1), ignore_index=-100)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        history.append(loss.item())
        if log_path is not None and (ep == 0 or (ep + 1) % max(1, epochs // 10) == 0 or ep == epochs - 1):
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(f"    base ep {ep+1:4d}/{epochs}  loss={loss.item():.4f}  ppl={math.exp(min(loss.item(), 20)):.3f}\n")
    model.eval()
    return history


# ---------------------------------------------------------------------------
# Encode a stream with the frozen base model -> hidden states + logits
# ---------------------------------------------------------------------------
@torch.no_grad()
def encode_stream(model: GrowableModel, ids, window: int = 64, pad_id: int = 0):
    """Run the base model over the stream windows; return scored positions.

    Returns dict:
      H       (n, d_model)  post-ln_f hidden states at scored positions
      logits  (n, V)        base logits at scored positions
      targets (n,)          next token id
      gpos    (n,)          global token position t in the stream
      entropy (n,)          base next-token entropy (nats)
      X, lens               windows (for reference)
    """
    ids = torch.as_tensor(ids, dtype=torch.long)
    N = len(ids)
    X, lens = make_windows(ids.tolist(), window, pad_id)
    out = model(X, return_hidden=True)
    H, logits = out["hidden"], out["logits"]
    hs, ls, ts, gs = [], [], [], []
    for w in range(X.shape[0]):
        L = int(lens[w])
        for p in range(L):
            t = w * window + p
            if t + 1 >= N:
                continue
            hs.append(H[w, p])
            ls.append(logits[w, p])
            ts.append(int(ids[t + 1]))
            gs.append(t)
    H = torch.stack(hs).float()
    logits = torch.stack(ls).float()
    targets = torch.tensor(ts, dtype=torch.long)
    gpos = torch.tensor(gs, dtype=torch.long)
    ent = entropy_from_logits(logits)
    return {"H": H, "logits": logits, "targets": targets, "gpos": gpos,
            "entropy": ent, "X": X, "lens": lens}


# ---------------------------------------------------------------------------
# Fit one expert slice on a chunk of cached base hidden states
# ---------------------------------------------------------------------------
def fit_expert_slice(H: torch.Tensor, Y: torch.Tensor, lm_head_weight: torch.Tensor,
                     rank: int, steps: int = 400, lr: float = 1e-2,
                     weight_decay: float = 1e-4, seed: int = 0):
    """Train a low-rank residual MLP adapter (W_in, W_out) on one chunk.

    H: (n, d) cached base hidden states (post-ln_f), Y: (n,) next-token targets.
    Base weights are frozen; only the tiny slice is optimized.
    """
    torch.manual_seed(seed)
    n, d = H.shape
    V = lm_head_weight.shape[0]
    W = lm_head_weight.detach().float()
    H = H.detach().float()
    Y = Y.long()

    w_in = torch.empty(rank, d)
    nn.init.xavier_uniform_(w_in)
    w_out = torch.zeros(d, rank)
    w_in.requires_grad_(True)
    w_out.requires_grad_(True)

    with torch.no_grad():
        base_logits = H @ W.T
        base_loss = F.cross_entropy(base_logits, Y).item()
        base_acc = (base_logits.argmax(-1) == Y).float().mean().item()

    opt = torch.optim.Adam([w_in, w_out], lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr * 0.05)
    for _ in range(steps):
        z = F.gelu(F.linear(H, w_in))
        h2 = H + F.linear(z, w_out)
        logits = h2 @ W.T
        loss = F.cross_entropy(logits, Y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

    with torch.no_grad():
        z = F.gelu(F.linear(H, w_in))
        h2 = H + F.linear(z, w_out)
        logits = h2 @ W.T
        final_loss = F.cross_entropy(logits, Y).item()
        final_acc = (logits.argmax(-1) == Y).float().mean().item()

    stats = {
        "n": int(n),
        "base_loss": base_loss, "base_acc": base_acc,
        "final_loss": final_loss, "final_acc": final_acc,
    }
    return w_in.detach().clone(), w_out.detach().clone(), stats


def chunk_owner(gpos: torch.Tensor, chunk: int, n_experts: int) -> torch.Tensor:
    return torch.clamp(gpos // chunk, max=n_experts - 1).long()


def build_freeze_store(model: GrowableModel, cache: dict, chunk: int, n_experts: int):
    """Encode Freeze data into the indexed vector store (keys = query_proj(h))."""
    with torch.no_grad():
        q = model.query_proj(cache["H"])
    owner = chunk_owner(cache["gpos"], chunk, n_experts)
    idx = FreezeIndex(keys=q, values=cache["H"], owner=owner,
                      token_ids=cache["targets"], positions=cache["gpos"],
                      n_experts=n_experts)
    return idx


# ---------------------------------------------------------------------------
# Router + evaluation on a stream
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_stream(model: GrowableModel, pool: ExpertPool, index, cache: dict,
                    tau: float, mode: str = "router", n_experts: int = 35,
                    chunk: int = 40, wrong_offset: int = 7):
    """Evaluate next-token prediction along the stream.

    mode:
      "router" : base entropy > tau -> retrieve top-1 key -> owner slice defreezes
      "oracle" : always use the true chunk's slice (upper bound)
      "wrong"  : router retrieval, but slice index shifted by wrong_offset
      "random" : router retrieval, but random untrained slices (separate pool)
      "base"   : no Freeze (base only)
    Returns per-position logits/NLL plus routing and active-parameter traces.
    """
    H = cache["H"]
    Y = cache["targets"]
    gpos = cache["gpos"]
    ent_base = cache["entropy"]
    n = len(Y)
    V = model.vocab_size
    true_owner = chunk_owner(gpos, chunk, n_experts)

    base_logits = cache["logits"]
    base_nll = F.cross_entropy(base_logits, Y, reduction="none")

    routed = torch.zeros(n, dtype=torch.bool)
    slice_used = torch.full((n,), -1, dtype=torch.long)
    sims = torch.full((n,), float("nan"))
    ret_owner = torch.full((n,), -1, dtype=torch.long)
    final_logits = base_logits.clone()

    if mode != "base":
        if mode == "router":
            routed = ent_base > tau
            if routed.any():
                with torch.no_grad():
                    q = model.query_proj(H[routed])
                sim, ind = index.search(q, k=1)
                sim = sim[:, 0]
                ind = ind[:, 0]
                ret_owner_r = index.owner[ind]
                sims[routed] = sim
                ret_owner[routed] = ret_owner_r
                slice_used[routed] = ret_owner_r
        elif mode == "oracle":
            routed[:] = True
            slice_used = true_owner.clone()
            ret_owner = true_owner.clone()
            sims[:] = 1.0
        elif mode == "wrong":
            routed = ent_base > tau
            if routed.any():
                with torch.no_grad():
                    q = model.query_proj(H[routed])
                sim, ind = index.search(q, k=1)
                sim = sim[:, 0]
                ind = ind[:, 0]
                ret_owner_r = (index.owner[ind] + wrong_offset) % n_experts
                sims[routed] = sim
                ret_owner[routed] = ret_owner_r
                slice_used[routed] = ret_owner_r
        elif mode == "random":
            # Same routing as "router"; slices are the pool's entries (expected
            # to be random-untrained in the caller for this control).
            routed = ent_base > tau
            if routed.any():
                with torch.no_grad():
                    q = model.query_proj(H[routed])
                sim, ind = index.search(q, k=1)
                sim = sim[:, 0]
                ind = ind[:, 0]
                ret_owner_r = index.owner[ind]
                sims[routed] = sim
                ret_owner[routed] = ret_owner_r
                slice_used[routed] = ret_owner_r

        # Apply slices position by position, tracking the defreeze order.
        newly = []
        active_mask = torch.zeros(n_experts, dtype=torch.bool)
        active_count = torch.zeros(n, dtype=torch.long)
        for i in range(n):
            c = int(slice_used[i])
            if c >= 0:
                if not active_mask[c]:
                    active_mask[c] = True
                    newly.append((int(gpos[i]), c))
                h2 = pool.apply(c, H[i])
                final_logits[i] = model.lm_head(h2)
            active_count[i] = int(active_mask.sum())
    else:
        newly = []
        active_count = torch.zeros(n, dtype=torch.long)

    final_nll = F.cross_entropy(final_logits, Y, reduction="none")
    final_ent = entropy_from_logits(final_logits)
    correct_base = (base_logits.argmax(-1) == Y)
    correct_final = (final_logits.argmax(-1) == Y)

    def _metrics(nll, logits):
        return {
            "ppl": float(math.exp(min(nll.mean().item(), 20))),
            "nll": float(nll.mean().item()),
            "acc": float((logits.argmax(-1) == Y).float().mean().item()),
            "mean_entropy": float(entropy_from_logits(logits).mean().item()),
        }

    out = {
        "mode": mode,
        "base": _metrics(base_nll, base_logits),
        "final": _metrics(final_nll, final_logits),
        "n_positions": int(n),
        "n_routed": int(routed.sum().item()),
        "route_rate": float(routed.float().mean().item()),
        "n_defrozen": int(len(newly)),
        "defreeze_order": newly,
        "base_active_params": model.base_param_count(),
        "slice_params": pool.slice_params,
        "final_active_params": model.base_param_count() + len(newly) * pool.slice_params,
        "active_count_per_pos": active_count.tolist(),
        "correct_base": correct_base.tolist(),
        "correct_final": correct_final.tolist(),
        "nll_base": base_nll.tolist(),
        "nll_final": final_nll.tolist(),
        "nll_base_original": base_nll.tolist(),
        "entropy_base": ent_base.tolist(),
        "entropy_final": final_ent.tolist(),
        "routed": routed.tolist(),
        "slice_used": slice_used.tolist(),
        "true_owner": true_owner.tolist(),
        "ret_owner": ret_owner.tolist(),
        "sims": [None if math.isnan(float(s)) else float(s) for s in sims],
        "gpos": gpos.tolist(),
    }
    if mode != "base" and routed.any():
        r = routed
        match = (ret_owner[r] == true_owner[r]).float().mean().item()
        rs = sims[r]
        out["retrieval_owner_acc"] = float(match)
        out["retrieval_sim_mean"] = float(rs.mean().item())
        out["retrieval_sim_min"] = float(rs.min().item())
    return out


def segment_report(eval_out: dict, n_experts: int, base_active: int, slice_params: int,
                   n_segments: int = 7):
    """Split the stream into equal segments; show PPL and active params growth."""
    n = eval_out["n_positions"]
    seg = max(1, n // n_segments)
    rows = []
    for s in range(0, n, seg):
        e = min(n, s + seg)
        nb = torch.tensor(eval_out["nll_base_original"][s:e]).mean().item()
        nf = torch.tensor(eval_out["nll_final"][s:e]).mean().item()
        ab = float(torch.tensor(eval_out["correct_base"][s:e], dtype=torch.float).mean().item())
        af = float(torch.tensor(eval_out["correct_final"][s:e], dtype=torch.float).mean().item())
        act = max(eval_out["active_count_per_pos"][s:e]) if e > s else 0
        rows.append({
            "start": s, "end": e,
            "base_ppl": float(math.exp(min(nb, 20))),
            "final_ppl": float(math.exp(min(nf, 20))),
            "base_acc": ab,
            "final_acc": af,
            "active_start": base_active + eval_out["active_count_per_pos"][s] * slice_params,
            "active_end": base_active + act * slice_params,
            "defrozen_end": int(act),
        })
    return rows


def growth_report(eval_out: dict, n_experts: int, base_active: int, slice_params: int,
                  chunk: int, n_checkpoints: int = 8):
    """Prefix view: for k = 1..n_experts slices defrozen, PPL on the prefix they cover.

    Shows the model getting better on more data as active parameters grow.
    """
    n = eval_out["n_positions"]
    rows = []
    ks = sorted(set([1, n_experts] + [max(1, round(n_experts * i / (n_checkpoints - 1))) for i in range(1, n_checkpoints - 1)]))
    nll_b = eval_out["nll_base_original"]
    nll_f = eval_out["nll_final"]
    for k in ks:
        end = min(n, k * chunk)
        if end <= 0:
            continue
        nb = float(torch.tensor(nll_b[:end]).mean().item())
        nf = float(torch.tensor(nll_f[:end]).mean().item())
        ab = float(torch.tensor(eval_out["correct_base"][:end], dtype=torch.float).mean().item())
        af = float(torch.tensor(eval_out["correct_final"][:end], dtype=torch.float).mean().item())
        rows.append({
            "slices_defrozen": int(k),
            "active_params": int(base_active + k * slice_params),
            "prefix_tokens": int(end),
            "base_ppl": float(math.exp(min(nb, 20))),
            "router_ppl": float(math.exp(min(nf, 20))),
            "base_acc": ab,
            "router_acc": af,
        })
    return rows


# ---------------------------------------------------------------------------
# Greedy generation within a window with automatic uncertainty routing
# ---------------------------------------------------------------------------
@torch.no_grad()
def generate_with_router(model: GrowableModel, pool: ExpertPool, index,
                         prompt_ids, tau: float, max_new: int = 24,
                         allow_window: int = 64):
    """Greedy generation from a prompt that starts at a window boundary.

    At each step: base forward -> last hidden h -> entropy -> if entropy > tau
    retrieve from Freeze, defreeze owner slice, mix into h. Stops at
    `allow_window` total tokens (the cached hidden states are exact only
    inside the window the prompt started in).
    """
    model.eval()
    ids = list(prompt_ids)
    start_len = len(ids)
    defrozen = set()
    steps = []
    n_ret = 0
    while len(ids) < min(allow_window, start_len + max_new):
        x = torch.tensor([ids], dtype=torch.long)
        out = model(x, return_hidden=True)
        h = out["hidden"][0, -1]
        logits = out["logits"][0, -1]
        ent = float(entropy_from_logits(logits.unsqueeze(0)).item())
        info = {"pos": len(ids) - 1, "entropy": ent, "routed": False}
        if ent > tau:
            q = model.query_proj(h).unsqueeze(0)
            sim, ind = index.search(q, k=1)
            c = int(index.owner[ind[0, 0]])
            info.update({"routed": True, "sim": float(sim[0, 0]), "slice": c})
            if c not in defrozen:
                defrozen.add(c)
            logits = model.lm_head(pool.apply(c, h))
            n_ret += 1
        nxt = int(logits.argmax().item())
        info["next"] = nxt
        steps.append(info)
        ids.append(nxt)
    return {
        "prompt_len": start_len,
        "generated": ids[start_len:],
        "tokens": ids,
        "steps": steps,
        "defrozen": sorted(defrozen),
        "n_routed": n_ret,
        "active_params": model.base_param_count() + len(defrozen) * pool.slice_params,
    }
