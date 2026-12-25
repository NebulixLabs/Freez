"""Model helpers for Exp24: internal residual LoRA slices, batched generation, embeddings."""
import time, math, random
import numpy as np
import torch
import torch.nn.functional as F

from if_data import make_messages


def get_model_and_tok(model_id, cache_dir):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id, cache_dir=cache_dir)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = 'left'
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16,
                                                cache_dir=cache_dir).to('cuda').eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


class InternalFreeze:
    """Per-slice residual rank-r LoRA taps on decoder layer outputs, inside the base model.

    hook: h <- h + B_l(A_l h) at each selected layer l. Base weights stay frozen.
    mode: 'single' applies adapters[active_k]; 'sum' applies sum over all adapters.
    """
    def __init__(self, model, layer_idxs, rank=16, seed=0):
        self.model = model
        self.layers = list(layer_idxs)
        self.rank = rank
        self.D = model.config.hidden_size
        self.adapters = {}  # k -> {layer: (A, B)} with A (r,D), B (D,r) float32 cuda Parameters
        self.active_k = -1
        self.mode = 'single'
        self.seed = seed
        self.handles = []
        for l in self.layers:
            self.handles.append(model.model.layers[l].register_forward_hook(self._make_hook(l)))

    def _make_hook(self, l):
        def hook(module, inp, out):
            is_tuple = isinstance(out, tuple)
            h = out[0] if is_tuple else out
            if self.mode == 'sum' and self.adapters:
                ks = list(self.adapters.keys())
            elif self.active_k in self.adapters:
                ks = [self.active_k]
            else:
                ks = []
            if not ks:
                return out
            orig_dtype = h.dtype
            hf = h.float()
            delta = None
            for k in ks:
                A, B = self.adapters[k][l]
                d = F.linear(F.linear(hf, A), B)
                delta = d if delta is None else delta + d
            nh = (hf + delta).to(orig_dtype)
            if is_tuple:
                return (nh,) + out[1:]
            return nh
        return hook

    def add_slice(self, k, init_std=0.01, seed=None, rank=None):
        if k in self.adapters:
            return self.adapters[k]
        r = self.rank if rank is None else int(rank)
        g = torch.Generator(device='cpu')
        if seed is None:
            seed = self.seed * 1000 + k
        g.manual_seed(int(seed))
        d = {}
        for l in self.layers:
            A = torch.nn.Parameter((torch.randn(r, self.D, generator=g) * init_std).to('cuda').float())
            B = torch.nn.Parameter(torch.zeros(self.D, r, device='cuda', dtype=torch.float32))
            d[l] = (A, B)
        self.adapters[k] = d
        return d

    def params_of(self, k):
        ps = []
        for l in self.layers:
            A, B = self.adapters[k][l]
            ps.extend([A, B])
        return ps

    def params_per_slice(self):
        return len(self.layers) * 2 * self.rank * self.D

    def snapshot_params(self, k):
        snap = {}
        for l in self.layers:
            A, B = self.adapters[k][l]
            snap[('A', l)] = A.detach().cpu().clone()
            snap[('B', l)] = B.detach().cpu().clone()
        return snap

    def param_delta_norm(self, k, snap):
        tot = 0.0
        for l in self.layers:
            A, B = self.adapters[k][l]
            dA = (A.detach().cpu() - snap[('A', l)]).float()
            dB = (B.detach().cpu() - snap[('B', l)]).float()
            tot += float((dA * dA).sum() + (dB * dB).sum())
        return math.sqrt(tot)

    def remove_hooks(self):
        for h in self.handles:
            h.remove()
        self.handles = []


def render_ids(tok, msgs, add_generation_prompt=True):
    s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=add_generation_prompt)
    return tok(s, add_special_tokens=False)['input_ids']


def chat_ids(tok, question, add_generation_prompt=True):
    return render_ids(tok, make_messages(question), add_generation_prompt=add_generation_prompt)


def pad_batch(tok, id_lists, left=True, pad_id=None):
    if pad_id is None:
        pad_id = tok.pad_token_id
    maxlen = max(len(x) for x in id_lists)
    ids = torch.full((len(id_lists), maxlen), pad_id, dtype=torch.long)
    mask = torch.zeros((len(id_lists), maxlen), dtype=torch.long)
    for i, x in enumerate(id_lists):
        x = torch.tensor(x, dtype=torch.long)
        if left:
            ids[i, maxlen - len(x):] = x
            mask[i, maxlen - len(x):] = 1
        else:
            ids[i, :len(x)] = x
            mask[i, :len(x)] = 1
    return ids, mask


@torch.no_grad()
def generate_batch(model, tok, freeze, questions, adapter_k=-1, contexts=None,
                   max_new_tokens=8, batch_size=16, need_logprob=False, mode='single',
                   min_new_tokens=None):
    """Batched greedy generation. contexts: list[str] or None (same length as questions).

    Exp25 addition: optional min_new_tokens for forced-length latency controls
    (default None keeps Exp24 behaviour unchanged).
    """
    model.eval()
    freeze.mode = mode
    prev_k = freeze.active_k
    freeze.active_k = adapter_k
    prompts_text = []
    for i, q in enumerate(questions):
        if contexts is not None and contexts[i]:
            ct = contexts[i]
            msgs = [{'role': 'system', 'content': 'You are a precise assistant. Use the context to answer factually and concisely.'},
                    {'role': 'user', 'content': f"Context:\n{ct}\n\nQuestion: {q} Answer with only the value."}]
            prompts_text.append(msgs)
        else:
            prompts_text.append(make_messages(q))
    id_lists = [render_ids(tok, m, add_generation_prompt=True) for m in prompts_text]
    all_texts, all_lp = [], []
    t0 = time.time()
    for i in range(0, len(questions), batch_size):
        chunk = id_lists[i:i + batch_size]
        ids, mask = pad_batch(tok, chunk, left=True)
        ids = ids.to('cuda'); mask = mask.to('cuda')
        gen_kwargs = dict(input_ids=ids, attention_mask=mask, max_new_tokens=max_new_tokens,
                          do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
        if min_new_tokens is not None:
            gen_kwargs['min_new_tokens'] = int(min_new_tokens)
        if need_logprob:
            out = model.generate(**gen_kwargs, return_dict_in_generate=True, output_scores=True)
            seq = out.sequences
            new = seq[:, ids.shape[1]:]
            scores = torch.stack(out.scores, dim=1).float()  # (B, T, V)
            T = scores.shape[1]
            lp = torch.log_softmax(scores, dim=-1)
            chosen = new[:, :T]
            tok_lp = lp.gather(-1, chosen.unsqueeze(-1)).squeeze(-1)  # (B,T)
            valid = (chosen != tok.pad_token_id).float()
            mean_lp = (tok_lp * valid).sum(1) / valid.sum(1).clamp(min=1)
            all_lp.extend(mean_lp.cpu().numpy().tolist())
            dec = new
        else:
            out = model.generate(**gen_kwargs)
            dec = out[:, ids.shape[1]:]
        all_texts.extend(tok.batch_decode(dec, skip_special_tokens=True))
    freeze.active_k = prev_k
    elapsed = time.time() - t0
    if need_logprob:
        return all_texts, all_lp, elapsed
    return all_texts, elapsed


def train_slice_adapter(model, tok, freeze, k, train_examples, epochs=6, lr=5e-4,
                        batch_size=8, weight_decay=0.01, max_len=160, log_prefix='', seed=0):
    """Defrost: train internal residual LoRA slice k on frozen slice QA pairs (loss on answer only)."""
    t0 = time.time()
    d = freeze.add_slice(k)
    params = freeze.params_of(k)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    # tokenize once
    examples = []
    for ex in train_examples:
        msgs = [{'role': 'system', 'content': 'You are a precise factual assistant. Answer questions concisely.'},
                {'role': 'user', 'content': ex['q'] + ' Answer with only the value.'},
                {'role': 'assistant', 'content': str(ex['a'])}]
        full_ids = render_ids(tok, msgs, add_generation_prompt=False)
        prompt_ids = render_ids(tok, msgs[:-1], add_generation_prompt=True)
        n_prompt = len(prompt_ids)
        labels = list(full_ids)
        for j in range(min(n_prompt, len(labels))):
            labels[j] = -100
        if len(full_ids) > max_len:
            full_ids = full_ids[:max_len]; labels = labels[:max_len]
        examples.append((full_ids, labels))
    freeze.active_k = k
    freeze.mode = 'single'
    history = []
    first_loss = None
    last_loss = None
    g = torch.Generator(device='cpu'); g.manual_seed(seed + 17 * k)
    t1 = time.time()
    model.train()
    for ep in range(epochs):
        order = torch.randperm(len(examples), generator=g).tolist()
        ep_losses = []
        for i in range(0, len(examples), batch_size):
            batch = [examples[j] for j in order[i:i + batch_size]]
            maxlen = max(len(x[0]) for x in batch)
            ids = torch.full((len(batch), maxlen), tok.pad_token_id, dtype=torch.long)
            labels = torch.full((len(batch), maxlen), -100, dtype=torch.long)
            attn = torch.zeros((len(batch), maxlen), dtype=torch.long)
            for bi, (x, y) in enumerate(batch):
                ids[bi, :len(x)] = torch.tensor(x, dtype=torch.long)
                labels[bi, :len(y)] = torch.tensor(y, dtype=torch.long)
                attn[bi, :len(x)] = 1
            ids = ids.to('cuda'); labels = labels.to('cuda'); attn = attn.to('cuda')
            out = model.model(input_ids=ids, attention_mask=attn,
                              use_cache=False, return_dict=True)
            h = out.last_hidden_state
            # causal shift: hidden at position t predicts token t+1
            lbl_shift = labels[:, 1:]
            sel = lbl_shift != -100
            h_sel = h[:, :-1, :][sel]
            targets = lbl_shift[sel]
            logits = F.linear(h_sel.float(), model.lm_head.weight.float())
            loss = F.cross_entropy(logits, targets)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            lv = float(loss.detach().item())
            ep_losses.append(lv)
            if first_loss is None:
                first_loss = lv
            last_loss = lv
        history.append(round(float(np.mean(ep_losses)), 4))
    model.eval()
    freeze.active_k = -1
    train_s = time.time() - t1
    total_s = time.time() - t0
    stats = {'slice': k, 'n_examples': len(train_examples), 'epochs': epochs,
             'extract_s': 0.0, 'train_s': round(train_s, 2), 'total_s': round(total_s, 2),
             'first_batch_loss': round(first_loss, 4) if first_loss is not None else None,
             'final_batch_loss': round(last_loss, 4) if last_loss is not None else None,
             'epoch_losses': history}
    print(f"{log_prefix}[defrost slice={k}] ex={len(train_examples)} epochs={epochs} "
          f"loss {stats['first_batch_loss']} -> {stats['final_batch_loss']} train={train_s:.1f}s", flush=True)
    return stats


@torch.no_grad()
def embed_texts(model, tok, texts, batch_size=32, kinds=('in_mean', 'l12_mean', 'l12_last', 'final_mean', 'final_last')):
    """Embed raw user queries with the model's own embedding layer / hidden states (base, no adapter)."""
    model.eval()
    # disable adapters
    freeze = getattr(model, '_freeze_ref', None)
    prev = None
    if freeze is not None:
        prev = freeze.active_k; freeze.active_k = -1
    tok_pad = tok.pad_token_id
    ids_all, mask_all = [], []
    for t in texts:
        ids_all.append(tok.encode(str(t), add_special_tokens=False))
    # pad right for forward
    maxlen = max(max(len(x) for x in ids_all), 1)
    ids = torch.full((len(texts), maxlen), tok_pad, dtype=torch.long)
    mask = torch.zeros((len(texts), maxlen), dtype=torch.long)
    for i, x in enumerate(ids_all):
        if x:
            ids[i, :len(x)] = torch.tensor(x)
            mask[i, :len(x)] = 1
    ids = ids.to('cuda'); mask = mask.to('cuda')
    out = {k: [] for k in kinds}
    need_fwd = any(k != 'in_mean' for k in kinds)
    for i in range(0, len(texts), batch_size):
        ib = ids[i:i + batch_size]; mb = mask[i:i + batch_size]
        lengths = mb.sum(1).clamp(min=1)
        idx_last = (lengths - 1)
        row_idx = torch.arange(ib.shape[0], device='cuda')
        if 'in_mean' in kinds:
            with torch.no_grad():
                te = model.model.embed_tokens(ib).float()  # (B,L,D)
            pooled = (te * mb.unsqueeze(-1).float()).sum(1) / lengths.unsqueeze(1).float()
            out['in_mean'].append(F.normalize(pooled, dim=1).cpu())
        if need_fwd:
            o = model.model(input_ids=ib, attention_mask=mb, output_hidden_states=True,
                            use_cache=False, return_dict=True)
            hs = o.hidden_states
            l12 = hs[min(12, len(hs) - 1)].float()
            fin = o.last_hidden_state.float()
            if 'l12_mean' in kinds:
                p = (l12 * mb.unsqueeze(-1).float()).sum(1) / lengths.unsqueeze(1).float()
                out['l12_mean'].append(F.normalize(p, dim=1).cpu())
            if 'final_mean' in kinds:
                p = (fin * mb.unsqueeze(-1).float()).sum(1) / lengths.unsqueeze(1).float()
                out['final_mean'].append(F.normalize(p, dim=1).cpu())
            if 'l12_last' in kinds:
                p = l12[row_idx, idx_last]
                out['l12_last'].append(F.normalize(p, dim=1).cpu())
            if 'final_last' in kinds:
                p = fin[row_idx, idx_last]
                out['final_last'].append(F.normalize(p, dim=1).cpu())
    if freeze is not None:
        freeze.active_k = prev
    return {k: torch.cat(v, 0).numpy().astype(np.float32) for k, v in out.items()}


def router_scores(query_emb, slice_keys):
    """query_emb (N,D), slice_keys list of (M_k,D) -> score matrix (N,K) = max cosine per slice."""
    K = len(slice_keys)
    sc = np.zeros((len(query_emb), K), dtype=np.float32)
    for k, keys in enumerate(slice_keys):
        sc[:, k] = (query_emb @ keys.T).max(axis=1)
    return sc
