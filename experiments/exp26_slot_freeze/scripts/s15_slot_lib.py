"""Exp26 helpers: topic-slot Freeze on raw text (no QA pairs), slot sentence index,
fast embedding-only retrieval, live token-level numeric evidence gate and claim repair.

Honest scope notes:
  * Slot adapters tap the base model's post-norm hidden state (inside the model, before lm_head):
        h <- h + B_k(A_k h),  rank r,  params = 2*r*D per slot.
    This is the same residual-adapter family as Exp24/25 but taps the post-norm state (as in
    Exp23) so base hidden states can be cached ONCE for fast raw-text training (Exp22 fast path).
  * The slot index stores every sentence under its topic slot with provenance (doc id, url, date,
    int_score) and embeddings from the base model's own embedding layer (`in_mean`) plus TF-IDF;
    MiniLM is used only as an external RAG baseline for comparison.
  * Live verification: every generated token that is/extends a number is checked against the
    numbers in the retrieved slot evidence before it is allowed (hard token gate). Claim-level
    spans (numbers + capitalised entities) are then verified against the evidence and, if
    unsupported, the model is told its draft conflicts and asked to correct or hedge.
"""
import hashlib
import json
import math
import os
import re
import time

import numpy as np
import torch
import torch.nn.functional as F

STOP_CAP = {
    'The', 'This', 'That', 'These', 'Those', 'There', 'Their', 'They', 'Then', 'Than', 'However',
    'Although', 'Because', 'While', 'When', 'Where', 'Which', 'What', 'Who', 'Why', 'How', 'After',
    'Before', 'During', 'Since', 'Until', 'Today', 'Many', 'Some', 'Most', 'Other', 'Others',
    'Another', 'Each', 'Every', 'Both', 'All', 'One', 'Two', 'Three', 'Four', 'Five', 'First',
    'Second', 'Third', 'Finally', 'Also', 'But', 'And', 'For', 'From', 'With', 'Without', 'Into',
    'Over', 'Under', 'Between', 'Among', 'Through', 'About', 'Above', 'Below', 'Such', 'More',
    'Less', 'Even', 'Only', 'Just', 'Very', 'Well', 'Often', 'Sometimes', 'Usually', 'In', 'On',
    'At', 'By', 'To', 'Of', 'As', 'If', 'It', 'Its', 'He', 'She', 'We', 'You', 'I', 'A', 'An',
    'Answer', 'Based', 'According', 'Using', 'Therefore', 'Thus', 'So', 'Yes', 'No', 'Not',
    'His', 'Her', 'Our', 'Your', 'My', 'New', 'Old', 'Example', 'Note', 'Figure', 'Table',
    'Chapter', 'Section', 'Question', 'Sentence', 'Slot', 'Evidence', 'Correct', 'Corrected',
    'However', 'Moreover', 'Furthermore', 'Additionally', 'Instead', 'Meanwhile', 'Overall',
}

SENT_SPLIT_RE = re.compile(r'(?<=[.!?])\s+(?=[A-Z0-9"\'])')
YEAR_RE = re.compile(r'\b(1[5-9]\d{2}|20[0-2]\d)\b')
NUM_RE = re.compile(r'(?<![\w.,])(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\b')
ENT_RE = re.compile(r'\b([A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,}){0,2})\b')
NUM_TOKEN_RE = re.compile(r'\d[\d,.]*')
HEDGE_PATTERNS = ['not sure', 'unsure', "don't know", 'do not know', "can't determine",
                  'cannot determine', 'no information', 'insufficient', 'unable to',
                  'not enough', 'cannot be determined', 'unclear']


# --------------------------------------------------------------------------------------
# basic utilities
# --------------------------------------------------------------------------------------
def base_checksum(model):
    h = hashlib.sha256()
    for name in ['model.embed_tokens.weight',
                 'model.layers.0.self_attn.q_proj.weight',
                 'model.layers.12.mlp.gate_proj.weight',
                 'model.layers.23.self_attn.v_proj.weight',
                 'model.norm.weight']:
        p = dict(model.named_parameters())[name].detach()
        if p.ndim == 2:
            p = p[:256]
        arr = p.contiguous().cpu().view(torch.uint8).numpy()
        h.update(name.encode())
        h.update(arr.tobytes())
    return h.hexdigest()


def to_py(o):
    if isinstance(o, dict):
        return {str(k): to_py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_py(v) for v in o]
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


def sync():
    torch.cuda.synchronize()


def lat_summary(vals):
    a = np.asarray(vals, dtype=float)
    if len(a) == 0:
        return {'n': 0, 'mean': None, 'median': None, 'p50': None, 'p95': None, 'max': None, 'min': None}
    return {'n': int(len(a)), 'mean': round(float(a.mean()), 3), 'median': round(float(np.median(a)), 3),
            'p50': round(float(np.percentile(a, 50)), 3), 'p95': round(float(np.percentile(a, 95)), 3),
            'max': round(float(a.max()), 3), 'min': round(float(a.min()), 3)}


def paired_diff_ci(a, b, n_boot=3000, seed=123):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(1)
    return {'label': 'a_minus_b', 'n': int(len(d)), 'mean_diff': round(float(d.mean()), 3),
            'ci95': [round(float(np.percentile(boots, 2.5)), 3), round(float(np.percentile(boots, 97.5)), 3)],
            'p_le_0': round(float((boots <= 0).mean()), 5)}


def acc_ci(corr):
    corr = np.asarray(corr).astype(float)
    n = int(len(corr)); c = int(corr.sum())
    if n == 0:
        return {'n': 0, 'correct': 0, 'accuracy': None, 'ci95': None}
    acc = c / n
    rng = np.random.default_rng(7)
    idx = rng.integers(0, n, size=(3000, n))
    boots = corr[idx].mean(1)
    return {'n': n, 'correct': c, 'accuracy': round(float(acc), 4),
            'ci95': [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)]}


# --------------------------------------------------------------------------------------
# SlotFreeze: residual rank-r adapters on the post-norm hidden state (inside base model)
# --------------------------------------------------------------------------------------
class SlotFreeze:
    def __init__(self, model, rank=64, seed=0):
        self.model = model
        self.rank = int(rank)
        self.D = int(model.config.hidden_size)
        self.adapters = {}   # k -> (A (r,D), B (D,r)) float32 cuda Parameters
        self.active_k = -1
        self.seed = int(seed)
        self._hook = model.model.norm.register_forward_hook(self._hook_fn)

    def _hook_fn(self, module, inp, out):
        is_tuple = isinstance(out, tuple)
        h = out[0] if is_tuple else out
        if self.active_k not in self.adapters:
            return out
        A, B = self.adapters[self.active_k]
        orig_dtype = h.dtype
        hf = h.float()
        d = F.linear(F.linear(hf, A), B)
        nh = (hf + d).to(orig_dtype)
        if is_tuple:
            return (nh,) + out[1:]
        return nh

    def add_slot(self, k, rank=None, init_std=0.01, seed=None):
        k = int(k)
        if k in self.adapters:
            return self.adapters[k]
        r = self.rank if rank is None else int(rank)
        if seed is None:
            seed = self.seed * 1000 + k
        g = torch.Generator(device='cpu'); g.manual_seed(int(seed))
        A = torch.nn.Parameter((torch.randn(r, self.D, generator=g) * init_std).to('cuda').float())
        B = torch.nn.Parameter(torch.zeros(self.D, r, device='cuda', dtype=torch.float32))
        self.adapters[k] = (A, B)
        return self.adapters[k]

    def params_of(self, k):
        A, B = self.adapters[int(k)]
        return [A, B]

    def params_per_slot(self, rank=None):
        r = self.rank if rank is None else int(rank)
        return 2 * r * self.D

    def remove(self, k):
        self.adapters.pop(int(k), None)
        if self.active_k == int(k):
            self.active_k = -1

    def remove_hook(self):
        try:
            self._hook.remove()
        except Exception:
            pass


def save_adapter(path, freeze, k):
    k = int(k)
    A, B = freeze.adapters[k]
    sd = {'A': A.detach().cpu().float().clone(), 'B': B.detach().cpu().float().clone(),
          'rank': int(freeze.rank), 'D': int(freeze.D)}
    tmp = path + '.tmp'
    torch.save(sd, tmp)
    os.replace(tmp, path)


def load_adapter(path, freeze, k):
    k = int(k)
    sd = torch.load(path, map_location='cpu', weights_only=False)
    A, B = freeze.add_slot(k, rank=int(sd['rank']))
    with torch.no_grad():
        A.copy_(sd['A'].to('cuda').float())
        B.copy_(sd['B'].to('cuda').float())
    return {'rank': int(sd['rank']), 'D': int(sd['D'])}


def adapter_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------------------
# embeddings / retrieval
# --------------------------------------------------------------------------------------
@torch.no_grad()
def embed_in_mean_batch(model, tok, texts, batch_size=256, max_len=96, fp16=True):
    """Batched exact replica of if_lib.embed_texts(kinds=('in_mean',)): no transformer forward."""
    model.eval()
    outs = []
    for i in range(0, len(texts), batch_size):
        chunk = [str(t) for t in texts[i:i + batch_size]]
        enc = tok(chunk, padding=True, truncation=True, max_length=max_len,
                  return_tensors='pt', add_special_tokens=False)
        ids = enc['input_ids'].to('cuda'); mask = enc['attention_mask'].to('cuda').bool()
        te = model.model.embed_tokens(ids).float()
        pooled = (te * mask.unsqueeze(-1).float()).sum(1) / mask.sum(1, keepdim=True).clamp(min=1).float()
        pooled = F.normalize(pooled, dim=-1)
        outs.append(pooled.to(torch.float16 if fp16 else torch.float32).cpu().numpy())
    if not outs:
        return np.zeros((0, model.config.hidden_size), dtype=np.float16 if fp16 else np.float32)
    return np.concatenate(outs, 0)


def slot_max_scores(score_vec, slot_arr, n_slots):
    """Max sentence score per slot from a single query's sentence score vector."""
    out = np.full(n_slots, -1e9, dtype=np.float32)
    for k in range(n_slots):
        m = (slot_arr == k)
        if m.any():
            out[k] = float(score_vec[m].max())
    return out


class SlotRetriever:
    """Sentence-level slot index: own in_mean dense + TF-IDF cosine, optional MiniLM baseline."""

    def __init__(self, sent_in_mean, tfidf_vec, tfidf_mat, slot_arr, n_slots,
                 mini_emb=None, device='cuda'):
        self.device = device
        self.slot_arr = np.asarray(slot_arr, dtype=np.int16)
        self.n_slots = int(n_slots)
        self.E = torch.from_numpy(np.asarray(sent_in_mean, dtype=np.float32)).to(device)
        self.M = (torch.from_numpy(np.asarray(mini_emb, dtype=np.float32)).to(device)
                  if mini_emb is not None else None)
        self.tfidf_vec = tfidf_vec
        self.tfidf_mat = tfidf_mat
        self.slot_masks = [np.where(self.slot_arr == k)[0] for k in range(self.n_slots)]

    def dense_scores_gpu(self, q_emb_tensor):
        """q_emb_tensor (N,D) float cuda -> (N,S) float cuda scores."""
        return q_emb_tensor @ self.E.T

    def mini_scores_gpu(self, m_emb_tensor):
        return m_emb_tensor @ self.M.T

    def tfidf_scores(self, q_texts):
        qv = self.tfidf_vec.transform(q_texts)
        return np.asarray((self.tfidf_mat @ qv.T).todense(), dtype=np.float32)  # (S,N)

    def route_slot_from_dense(self, q_emb):
        sc = (self.E @ torch.from_numpy(np.asarray(q_emb, dtype=np.float32)).to(self.device)).cpu().numpy()
        return int(np.argmax(slot_max_scores(sc, self.slot_arr, self.n_slots))), sc

    def retrieve_precomputed(self, score_mat_row, topk=4, slot_filter=None):
        """score_mat_row (S,) numpy -> top-k sentence indices."""
        sc = score_mat_row.copy()
        if slot_filter is not None:
            mask = np.ones(len(sc), dtype=bool)
            mask[self.slot_masks[int(slot_filter)]] = False
            sc[mask] = -1e9
        idxs = np.argsort(-sc)[:topk]
        return idxs, sc[idxs]


class SentenceScorer:
    """Convenience wrapper for single-query retrieval with precomputed score tables."""

    def __init__(self, retriever, mode='hybrid', dense_w=0.5):
        self.r = retriever
        self.mode = mode
        self.dense_w = dense_w

    def score_row(self, q_dense_row, q_lex_row, q_mini_row=None):
        if self.mode == 'dense':
            return q_dense_row
        if self.mode == 'tfidf':
            return q_lex_row
        if self.mode == 'minilm':
            return q_mini_row
        return self.dense_w * q_dense_row + (1.0 - self.dense_w) * q_lex_row


# --------------------------------------------------------------------------------------
# chat generation helpers
# --------------------------------------------------------------------------------------
def render_msgs(tok, msgs):
    s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return tok(s, add_special_tokens=False)['input_ids']


def pad_left(tok, id_lists, pad_id=None):
    if pad_id is None:
        pad_id = tok.pad_token_id
    maxlen = max(len(x) for x in id_lists)
    ids = torch.full((len(id_lists), maxlen), pad_id, dtype=torch.long)
    mask = torch.zeros((len(id_lists), maxlen), dtype=torch.long)
    for i, x in enumerate(id_lists):
        ids[i, maxlen - len(x):] = torch.tensor(x, dtype=torch.long)
        mask[i, maxlen - len(x):] = 1
    return ids, mask


def make_msgs(question, context=None, system=None):
    if context:
        sys = system or 'You are a precise assistant. Use the slot evidence to answer factually and concisely.'
        user = f"Slot evidence:\n{context}\n\nQuestion: {question}"
    else:
        sys = system or 'You are a precise factual assistant. Answer questions concisely.'
        user = question
    return [{'role': 'system', 'content': sys}, {'role': 'user', 'content': user}]


@torch.no_grad()
def generate_row_list(model, tok, freeze, items, max_new_tokens=4, batch_size=16):
    """items: list of dicts {msgs, adapter_k}. Returns list of decoded texts + elapsed."""
    model.eval()
    t0 = time.perf_counter()
    out = [None] * len(items)
    groups = {}
    for i, it in enumerate(items):
        groups.setdefault(int(it.get('adapter_k', -1)), []).append(i)
    for ak, idxs in groups.items():
        freeze.active_k = int(ak)
        for b in range(0, len(idxs), batch_size):
            sub = idxs[b:b + batch_size]
            id_lists = [render_msgs(tok, items[j]['msgs']) for j in sub]
            ids, mask = pad_left(tok, id_lists)
            ids = ids.to('cuda'); mask = mask.to('cuda')
            gen = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=max_new_tokens,
                                 do_sample=False, pad_token_id=tok.pad_token_id,
                                 eos_token_id=tok.eos_token_id)
            dec = gen[:, ids.shape[1]:]
            texts = tok.batch_decode(dec, skip_special_tokens=True)
            for j, tx in zip(sub, texts):
                out[j] = tx.strip()
    freeze.active_k = -1
    return out, round(time.perf_counter() - t0, 3)


def numeric_gate_allows(out_text, s, ev_nums):
    """Hard prefix-tree gate for numeric spans.

    * A number can only start/extend if the accumulated digits are a prefix of some number in the
      slot evidence (so multi-token numbers like "20"+"0" -> "200" work).
    * When a token does not continue the trailing number (e.g. " million" after "20"), the previous
      number is closed and must be an EXACT evidence number, not merely a prefix.
    * Non-numeric tokens are always allowed; arbitrary semantic claims are checked separately at
      the claim level (see unsupported_claims).
    """
    if not ev_nums or not s:
        return True
    tail_m = re.search(r'(\d[\d,.]*)$', out_text)
    prev_raw = tail_m.group(1) if tail_m else ''
    prev_norm = normalize_num(prev_raw)
    continues = False
    if prev_raw:
        if re.match(r'^\d', s) or re.match(r'^[.,]\d', s):
            continues = True
        elif s.strip() in ('.', ',') and any(num.startswith(prev_norm) and len(num) > len(prev_norm)
                                             for num in ev_nums):
            continues = True
    if prev_raw and not continues and prev_norm not in ev_nums:
        return False
    new_tail_m = re.search(r'(\d[\d,.]*)$', out_text + s)
    if new_tail_m:
        nt = normalize_num(new_tail_m.group(1))
        if nt and not any(num.startswith(nt) for num in ev_nums):
            return False
    else:
        m = re.search(r'(\d[\d,.]*)', s)
        if m:
            nt = normalize_num(m.group(1))
            if nt and not any(num.startswith(nt) for num in ev_nums):
                return False
    return True


@torch.no_grad()
def generate_with_token_gate(model, tok, freeze, question, adapter_k=-1, evidence_text='',
                             context=None, max_new_tokens=8, candidate_pool=32):
    """Greedy decode with live per-token numeric-evidence gate.

    At every token step the top candidates are inspected with numeric_gate_allows(): partial
    numbers must be a prefix of an evidence number, and a number may only be closed when it is an
    exact evidence number; otherwise the token is blocked and the next candidate is tried. If the
    whole candidate pool is blocked the top token is used (counted as bypass). Non-numeric tokens
    pass unchanged. This is a hard evidence check for numeric spans only -- arbitrary words are
    not semantically verifiable token-by-token (stated honestly in the report).
    """
    model.eval()
    prev = freeze.active_k
    freeze.active_k = int(adapter_k)
    ids = render_msgs(tok, make_msgs(question, context))
    ev_nums = [normalize_num(x) for x in NUM_TOKEN_RE.findall(evidence_text or '')]
    ev_nums = [x for x in ev_nums if x]
    input_ids = torch.tensor([ids], dtype=torch.long, device='cuda')
    out_text = ''
    blocked = 0
    bypass = 0
    steps = 0
    hit_eos = False
    try:
        for _ in range(int(max_new_tokens)):
            outs = model(input_ids=input_ids, use_cache=False)
            logits = outs.logits[0, -1].float()
            order = torch.argsort(logits, descending=True)
            chosen = None
            for ri in range(min(int(candidate_pool), order.shape[0])):
                tid = int(order[ri])
                s = tok.decode([tid], skip_special_tokens=True)
                if not numeric_gate_allows(out_text, s, ev_nums):
                    blocked += 1
                    continue
                chosen = (tid, s)
                break
            if chosen is None:
                tid = int(order[0]); s = tok.decode([tid], skip_special_tokens=True)
                chosen = (tid, s)
                bypass += 1
            tid, s = chosen
            out_text += s
            steps += 1
            if tid == tok.eos_token_id:
                hit_eos = True
                break
            input_ids = torch.cat([input_ids, torch.tensor([[tid]], dtype=torch.long, device='cuda')], dim=1)
    finally:
        freeze.active_k = prev
    return out_text.strip(), {'blocked_tokens': int(blocked), 'bypass_tokens': int(bypass),
                              'gate_active': bool(blocked > 0 or bypass > 0),
                              'steps': int(steps), 'hit_eos': bool(hit_eos)}


# --------------------------------------------------------------------------------------
# hidden extraction, cached raw-text adapter training, NLL scoring
# --------------------------------------------------------------------------------------
@torch.no_grad()
def extract_last_hidden(model, id_lists, batch_size=8, freeze=None, adapter_k=-1):
    """Return post-norm last hidden states at the logit tap (CPU fp16), shape (N,T,D).

    id_lists must be equal-length lists (no padding) or lists padded to max length.
    """
    model.eval()
    if freeze is not None:
        prev = freeze.active_k
        freeze.active_k = int(adapter_k)
    else:
        prev = None
    T = max(len(x) for x in id_lists)
    D = model.config.hidden_size
    out = torch.empty((len(id_lists), T, D), dtype=torch.float16)
    try:
        for i in range(0, len(id_lists), batch_size):
            chunk = id_lists[i:i + batch_size]
            ids = torch.full((len(chunk), T), model.config.pad_token_id or 0, dtype=torch.long)
            mask = torch.zeros((len(chunk), T), dtype=torch.long)
            for r, x in enumerate(chunk):
                ids[r, :len(x)] = torch.tensor(x, dtype=torch.long)
                mask[r, :len(x)] = 1
            ids = ids.to('cuda'); mask = mask.to('cuda')
            o = model.model(input_ids=ids, attention_mask=mask, use_cache=False, return_dict=True)
            out[i:i + len(chunk)] = o.last_hidden_state.detach().to('cpu', torch.float16)
    finally:
        if freeze is not None:
            freeze.active_k = prev
    return out


def build_windows(tokens, win=128, stride=128, start_offset=0, max_windows=None):
    """tokens: 1-D int array. Return input windows (n,win) and targets (n,win) predicting next token."""
    xs, ys = [], []
    pos = int(start_offset)
    while pos + win + 1 <= len(tokens):
        xs.append(tokens[pos:pos + win])
        ys.append(tokens[pos + 1:pos + win + 1])
        pos += stride
        if max_windows and len(xs) >= max_windows:
            break
    if not xs:
        return np.zeros((0, win), dtype=np.int64), np.zeros((0, win), dtype=np.int64)
    return np.asarray(xs, dtype=np.int64), np.asarray(ys, dtype=np.int64)


def train_cached_adapter(model, freeze, k, H, Y, epochs=3, lr=1e-3, weight_decay=0.01,
                         batch_windows=8, loss_start=32, seed=0, log_prefix='[train]'):
    """Train slot adapter k on cached post-norm hidden states with next-token CE (raw text, no QA)."""
    t0 = time.perf_counter()
    freeze.add_slot(k)
    params = freeze.params_of(k)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    W = model.lm_head.weight
    n = int(H.shape[0])
    T = int(H.shape[1])
    g = torch.Generator(device='cpu'); g.manual_seed(int(seed) + 31 * int(k))
    A, B = freeze.adapters[int(k)]
    losses = []
    for ep in range(int(epochs)):
        order = torch.randperm(n, generator=g).tolist()
        ep_losses = []
        for b in range(0, n, int(batch_windows)):
            idx = order[b:b + int(batch_windows)]
            h = H[idx].to('cuda', non_blocking=True).float()     # (B,T,D)
            y = Y[idx].to('cuda', non_blocking=True).long()      # (B,T)
            d = F.linear(F.linear(h, A), B)
            h_out = h + d
            logits = F.linear(h_out[:, loss_start:, :].to(W.dtype), W)  # (B,T-ls,V)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(),
                                   y[:, loss_start:].reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            ep_losses.append(float(loss.item()))
        losses.append(round(float(np.mean(ep_losses)), 5))
        if log_prefix:
            print(f"{log_prefix} slot={k} epoch={ep + 1}/{epochs} loss={losses[-1]:.4f} "
                  f"elapsed={time.perf_counter() - t0:.1f}s", flush=True)
    return {'slot': int(k), 'n_windows': n, 'epochs': int(epochs), 'batch_windows': int(batch_windows),
            'loss_start': int(loss_start), 'epoch_losses': losses,
            'first_loss': losses[0] if losses else None, 'last_loss': losses[-1] if losses else None,
            'train_s': round(time.perf_counter() - t0, 2), 'n_params': int(sum(p.numel() for p in params))}


@torch.no_grad()
def nll_from_cached_hidden(model, H, Y, adapter=None, start=64, chunk=16, k=0):
    """Mean token NLL over positions [start:T) using cached post-norm hidden states.

    adapter: None for base, or (A,B) to apply h + B(A h) (exactly the SlotFreeze hook).
    Returns (per_window_mean_nll list, token_weighted_mean_nll, n_tokens).
    """
    W = model.lm_head.weight
    n = int(H.shape[0]); T = int(H.shape[1])
    per_win = []
    total_sum = 0.0; total_n = 0
    for i in range(0, n, chunk):
        h = H[i:i + chunk].to('cuda').float()
        y = Y[i:i + chunk, start:].to('cuda').long()
        if adapter is not None:
            A, B = adapter
            h = h + F.linear(F.linear(h, A), B)
        logits = F.linear(h[:, start:, :].to(W.dtype), W).float()
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction='none')
        ce = ce.view(y.shape[0], y.shape[1])
        per_win.extend(ce.mean(1).cpu().numpy().tolist())
        total_sum += float(ce.sum().item()); total_n += int(ce.numel())
    return per_win, (total_sum / max(1, total_n)), total_n


@torch.no_grad()
def nll_with_context(model, tok, freeze, context, window_in, window_target, adapter_k=-1,
                     start=64, max_ctx_tokens=128):
    """Score second-half tokens of a 128-token window with plain-text retrieved context prepended."""
    model.eval()
    ctx_ids = tok.encode((context or '').strip(), add_special_tokens=False)[:max_ctx_tokens]
    seq = list(ctx_ids) + list(window_in)
    pl = len(ctx_ids)
    prev = freeze.active_k
    freeze.active_k = int(adapter_k)
    try:
        ids = torch.tensor([seq], dtype=torch.long, device='cuda')
        o = model.model(input_ids=ids, use_cache=False, return_dict=True)
        h = o.last_hidden_state[0, pl + start:pl + len(window_in), :].float()
        W = model.lm_head.weight
        logits = F.linear(h.to(W.dtype), W).float()
        y = torch.tensor(window_target[start:], dtype=torch.long, device='cuda')
        ce = F.cross_entropy(logits, y, reduction='none')
        return float(ce.mean().item()), float(ce.sum().item()), int(ce.numel())
    finally:
        freeze.active_k = prev


# --------------------------------------------------------------------------------------
# probes (evaluation only -- constructed from held-out templates, never used for training)
# --------------------------------------------------------------------------------------
def split_sentences(text):
    parts = SENT_SPLIT_RE.split(text or '')
    out = []
    for p in parts:
        p = ' '.join(p.split())
        if 40 <= len(p) <= 320 and 6 <= len(p.split()) <= 60:
            out.append(p)
    return out


def candidate_spans(sentence):
    cands = []
    used = []
    for m in YEAR_RE.finditer(sentence):
        cands.append((m.start(), m.end(), m.group(0), 'year')); used.append((m.start(), m.end()))
    for m in NUM_RE.finditer(sentence):
        if any(not (m.end() <= a or m.start() >= b) for a, b in used):
            continue
        # skip pure small ordinals at sentence start / single digits
        if len(m.group(0).replace(',', '').replace('.', '')) < 2:
            continue
        cands.append((m.start(), m.end(), m.group(0), 'num'))
    for m in ENT_RE.finditer(sentence):
        if m.start() == 0:
            continue
        txt = m.group(1)
        if txt in STOP_CAP:
            continue
        if all(w in STOP_CAP for w in txt.split()):
            continue
        # avoid overlapping number spans
        if any(not (m.end() <= a or m.start() >= b) for a, b in used):
            continue
        cands.append((m.start(), m.end(), txt, 'entity'))
    return cands


def _norm_span(s):
    return re.sub(r'\s+', ' ', str(s).strip().lower())


def build_probes(sent_texts, sent_slot, sent_doc_url, sent_doc_date, slot_sent_indices,
                 n_per_slot=10, seed=0):
    """Build MC cloze probes from train sentences (the same sentences indexed in each slot)."""
    rng = np.random.default_rng(seed + 555)
    probes = []
    # span pools per slot & kind
    for k, idxs in enumerate(slot_sent_indices):
        pool = {'year': [], 'num': [], 'entity': []}
        cand_by_sent = {}
        for gi in idxs:
            s = sent_texts[gi]
            cs = candidate_spans(s)
            cand_by_sent[gi] = cs
            for (a, b, txt, kind) in cs:
                pool[kind].append((gi, _norm_span(txt), txt))
        # dedup by normalized span text for distractors
        pool_dedup = {}
        for kind, arr in pool.items():
            seen = set(); dd = []
            for gi, nt, txt in arr:
                if nt in seen:
                    continue
                seen.add(nt); dd.append((gi, nt, txt))
            pool_dedup[kind] = dd
        order = list(idxs)
        rng.shuffle(order)
        made = 0
        used_masked = set()
        for gi in order:
            if made >= n_per_slot:
                break
            cs = cand_by_sent.get(gi, [])
            if not cs:
                continue
            rng.shuffle(cs)
            s = sent_texts[gi]
            chosen = None
            for (a, b, txt, kind) in cs:
                cands_d = pool_dedup[kind]
                if len(cands_d) < 4:
                    continue
                ntxt = _norm_span(txt)
                distract = [x[2] for x in cands_d if x[1] != ntxt and x[0] != gi]
                # unique distractors
                ud = []
                seen_d = {ntxt}
                for d in distract:
                    nd = _norm_span(d)
                    if nd in seen_d:
                        continue
                    seen_d.add(nd); ud.append(d)
                if len(ud) < 3:
                    continue
                chosen = (a, b, txt, kind, ud)
                break
            if chosen is None:
                continue
            a, b, txt, kind, ud = chosen
            masked = s[:a] + '____' + s[b:]
            if masked in used_masked:
                continue
            used_masked.add(masked)
            opts = [txt] + [ud[j] for j in rng.choice(len(ud), size=3, replace=False).tolist()]
            perm = rng.permutation(4).tolist()
            choices = [opts[j] for j in perm]
            gold_idx = int(perm.index(0))
            gold_letter = 'ABCD'[gold_idx]
            mc_q = ("Fill in the missing value in the sentence.\n"
                    f"Sentence: {masked}\nChoices:\n" +
                    "\n".join(f"{'ABCD'[j]}) {choices[j]}" for j in range(4)) +
                    "\nAnswer with only the letter.")
            open_q = ("Fill in the missing value in the sentence using your knowledge.\n"
                      f"Sentence: {masked}\nAnswer with only the missing value.")
            probes.append({
                'probe_id': len(probes), 'slot': int(k), 'sent_global': int(gi),
                'span': txt, 'span_type': kind, 'span_start': int(a), 'span_end': int(b),
                'masked': masked, 'choices': choices, 'gold_idx': gold_idx, 'gold_letter': gold_letter,
                'mc_question': mc_q, 'open_question': open_q,
                'source_url': str(sent_doc_url[gi]) if sent_doc_url is not None else '',
                'source_date': str(sent_doc_date[gi]) if sent_doc_date is not None else '',
                'source_sentence': s,
            })
            made += 1
    return probes


def norm_text(s):
    s = str(s).lower()
    s = re.sub(r'[^a-z0-9%.,\-\s]', ' ', s)
    s = re.sub(r'\s+', ' ', s).strip()
    return s


def normalize_num(s):
    return re.sub(r'[^0-9.]', '', str(s)).strip('.')


def parse_mc(text):
    t = str(text).strip().upper()
    m = re.search(r'^\s*([ABCD])\b', t)
    if m:
        return m.group(1)
    m = re.search(r'\b([ABCD])\b', t)
    return m.group(1) if m else None


def is_hedge(text):
    t = str(text).lower()
    return any(p in t for p in HEDGE_PATTERNS)


def span_in_answer(answer, gold):
    na = norm_text(answer)
    ng = norm_text(gold)
    if not ng:
        return False
    if re.fullmatch(r'[\d.,]+', ng.strip()):
        nums = [normalize_num(x) for x in NUM_TOKEN_RE.findall(str(answer))]
        return normalize_num(ng) in nums
    return ng in na


def unsupported_claims(answer, evidence, ignore_terms=()):
    """Simple factual-span check: numbers + capitalised entities in answer not present in evidence."""
    ev = norm_text(evidence)
    ev_nums = {normalize_num(x) for x in NUM_TOKEN_RE.findall(str(evidence))}
    bad = []
    text = str(answer)
    for m in NUM_TOKEN_RE.finditer(text):
        n = normalize_num(m.group(0))
        if len(n) < 2:
            continue
        if n not in ev_nums:
            bad.append({'type': 'num', 'span': m.group(0)})
    ign = {norm_text(x) for x in ignore_terms}
    for m in ENT_RE.finditer(text):
        e = m.group(1)
        if m.start() == 0 and e.split()[0] in STOP_CAP:
            # strip a leading common capitalised word and retry its remainder
            rest = ' '.join(e.split()[1:])
            if not rest:
                continue
            e = rest
        if all(w in STOP_CAP for w in e.split()):
            continue
        if norm_text(e) in ign:
            continue
        words = [w for w in e.split() if w not in STOP_CAP]
        if not words:
            continue
        ne = norm_text(' '.join(words))
        if ne and ne not in ev:
            bad.append({'type': 'entity', 'span': e})
    # dedup
    seen = set(); out = []
    for b in bad:
        key = (b['type'], b['span'].lower())
        if key in seen:
            continue
        seen.add(key); out.append(b)
    return out
