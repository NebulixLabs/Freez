"""Exp27: all-slices-active 0.51B internal Freeze (base 494,032,768 + 16,056,320 extra = 510,089,088).

Question: if the 0.5B frozen base gets +16.06M extra slice params (+3.25% -> 0.510B active total)
and ALL slices are active in every forward pass (mode='sum'), can the resulting 0.51B active
model answer all slices' questions without a router/gate?

Arms:
  joint    : all K slice adapters active and trained jointly on mixed slice QA batches
             (one additive residual; every slice trains on every step).
  separate : each slice adapter trained alone (mode='single'), then all activated together at
             inference (the Exp24 'merged-all' construction, now with same rank/budget).

Eval (Exp24 synthetic facts; 8 slices x 40 facts = 320 facts; 12 train templates/fact;
4 disjoint held-out question templates; 96 held-out eval queries):
  * held-out eval: all-active sum, single-slice oracle, no-adapter (removal)
  * curated known QA (104): general knowledge retention (base, all-active)
  * FineWeb-Edu held-out windows NLL: general language retention (base vs all-active)
  * active-inference timing base vs all-active
  * removal + reload identity, base checksum unchanged
"""
import argparse
import gc
import hashlib
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from if_data import build_freeze_slices, KNOWN_QA, gold_match
from if_lib import (get_model_and_tok, InternalFreeze, generate_batch, train_slice_adapter,
                    render_ids)
from if_eval import acc_ci, paired_acc_contrast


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
        h.update(name.encode()); h.update(arr.tobytes())
    return h.hexdigest()


def tokenize_qa(tok, examples, max_len=160):
    out = []
    for ex in examples:
        msgs = [{'role': 'system', 'content': 'You are a precise factual assistant. Answer questions concisely.'},
                {'role': 'user', 'content': ex['q'] + ' Answer with only the value.'},
                {'role': 'assistant', 'content': str(ex['a'])}]
        full_ids = render_ids(tok, msgs, add_generation_prompt=False)
        prompt_ids = render_ids(tok, msgs[:-1], add_generation_prompt=True)
        labels = list(full_ids)
        for j in range(min(len(prompt_ids), len(labels))):
            labels[j] = -100
        if len(full_ids) > max_len:
            full_ids = full_ids[:max_len]
            labels = labels[:max_len]
        out.append((full_ids, labels))
    return out


def gen_eval(model, tok, freeze, qs, max_new_tokens, batch_size=16, mode='sum', adapter_k=-1):
    ans, elapsed = generate_batch(model, tok, freeze, qs, adapter_k=adapter_k,
                                  max_new_tokens=max_new_tokens, batch_size=batch_size, mode=mode)
    return ans, elapsed


def eval_no_adapter(model, tok, freeze, qs, gold, max_new_tokens):
    ans, elapsed = gen_eval(model, tok, freeze, qs, max_new_tokens, mode='single', adapter_k=-1)
    corr = [gold_match(a, g) for a, g in zip(ans, gold)]
    return {'acc': acc_ci(corr), 'answers': ans, 'correct': corr, 'gen_s': round(elapsed, 2)}


def eval_known(model, tok, freeze, known_qs, known_gold, max_new_tokens, mode):
    ans, elapsed = gen_eval(model, tok, freeze, known_qs, max_new_tokens, mode=mode, adapter_k=-1)
    corr = [gold_match(a, g) for a, g in zip(ans, known_gold)]
    return {'acc': acc_ci(corr), 'answers': ans, 'correct': corr, 'gen_s': round(elapsed, 2)}


def eval_post(model, tok, freeze, slices, max_new_tokens):
    qs, gold, sid = [], [], []
    for k, sl in enumerate(slices):
        for ex in sl['eval']:
            qs.append(ex['q']); gold.append(ex['a']); sid.append(k)
    out = {}
    ans_sum, el_sum = gen_eval(model, tok, freeze, qs, max_new_tokens, mode='sum', adapter_k=-1)
    corr_sum = [gold_match(a, g) for a, g in zip(ans_sum, gold)]
    out['all_active_sum'] = {
        'acc': acc_ci(corr_sum), 'answers': ans_sum, 'correct': corr_sum,
        'per_slice': {str(k): acc_ci([corr_sum[i] for i in range(len(qs)) if sid[i] == k])
                      for k in range(len(slices))},
        'gen_s': round(el_sum, 2)}
    ans_o = [None] * len(qs); el_o = 0.0
    for k in range(len(slices)):
        idx = [i for i in range(len(qs)) if sid[i] == k]
        a_k, e_k = gen_eval(model, tok, freeze, [qs[i] for i in idx], max_new_tokens,
                            mode='single', adapter_k=k)
        el_o += e_k
        for j, i in enumerate(idx):
            ans_o[i] = a_k[j]
    corr_o = [gold_match(a, g) for a, g in zip(ans_o, gold)]
    out['single_slice_oracle'] = {
        'acc': acc_ci(corr_o), 'answers': ans_o, 'correct': corr_o,
        'per_slice': {str(k): acc_ci([corr_o[i] for i in range(len(qs)) if sid[i] == k])
                      for k in range(len(slices))},
        'gen_s': round(el_o, 2)}
    return out


@torch.no_grad()
def nll_windows(model, freeze, windows, mode='single', adapter_k=-1, batch_size=4):
    model.eval()
    freeze.mode = mode
    freeze.active_k = adapter_k
    total_loss = 0.0
    total_tok = 0
    for i in range(0, len(windows), batch_size):
        chunk = windows[i:i + batch_size]
        ids = torch.tensor(chunk, dtype=torch.long, device='cuda')
        attn = torch.ones_like(ids)
        out = model.model(input_ids=ids, attention_mask=attn, use_cache=False, return_dict=True)
        h = out.last_hidden_state[:, :-1, :]
        targets = ids[:, 1:].reshape(-1)
        logits = F.linear(h.reshape(-1, h.shape[-1]).float(), model.lm_head.weight.float())
        loss = F.cross_entropy(logits, targets, reduction='sum')
        total_loss += float(loss.item())
        total_tok += int(targets.numel())
    return total_loss / max(1, total_tok)


def get_fineweb_windows(tok, cache_path, n_windows=64, window_len=128):
    if os.path.exists(cache_path):
        toks = json.load(open(cache_path))['tokens']
    else:
        from datasets import load_dataset
        ds = load_dataset('HuggingFaceFW/fineweb-edu', 'sample-10BT', split='train', streaming=True)
        toks = []
        ndocs = 0
        need = n_windows * window_len
        for doc in ds:
            ids = tok.encode(doc.get('text', ''), add_special_tokens=False)
            if not ids:
                continue
            toks.extend(ids)
            ndocs += 1
            if len(toks) >= need:
                break
        toks = toks[:need]
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        json.dump({'tokens': toks, 'n_docs': ndocs}, open(cache_path, 'w'))
    toks = toks[:n_windows * window_len]
    return [toks[i * window_len:(i + 1) * window_len] for i in range(n_windows)]


def train_joint(model, tok, freeze, slices, epochs, lr, weight_decay, batch_size,
                max_len=160, seed=0, eval_cb=None, eval_every=2, log_prefix='[s16joint]'):
    t0 = time.time()
    K = len(slices)
    for k in range(K):
        freeze.add_slice(k, seed=seed * 1000 + k)
    all_ex = []
    for k, sl in enumerate(slices):
        for ex in sl['train']:
            all_ex.append({'q': ex['q'], 'a': ex['a'], 'slice': k})
    examples = tokenize_qa(tok, all_ex, max_len)
    params = []
    for k in range(K):
        params.extend(freeze.params_of(k))
    n_params = int(sum(p.numel() for p in params))
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    freeze.mode = 'sum'
    freeze.active_k = -1
    g = torch.Generator(device='cpu'); g.manual_seed(seed + 17)
    history = []
    eval_history = []
    first_loss = None
    last_loss = None
    model.train()
    for ep in range(1, epochs + 1):
        t_ep = time.time()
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
        mean_loss = round(float(np.mean(ep_losses)), 4)
        history.append(mean_loss)
        line = {'epoch': ep, 'mean_loss': mean_loss, 'epoch_s': round(time.time() - t_ep, 1)}
        if eval_cb is not None and (ep % eval_every == 0 or ep == epochs):
            ev = eval_cb(ep)
            line['heldout_all_active'] = ev
            eval_history.append(ev)
            print(f'{log_prefix} ep={ep}/{epochs} loss={mean_loss:.4f} '
                  f'heldout={ev["correct"]}/{ev["n"]} ({ev["heldout_acc"]:.4f}) '
                  f'{line["epoch_s"]}s', flush=True)
            model.train()
        else:
            print(f'{log_prefix} ep={ep}/{epochs} loss={mean_loss:.4f} {line["epoch_s"]}s', flush=True)
        history[-1] = line
    model.eval()
    freeze.active_k = -1
    total_s = time.time() - t0
    return {'n_examples': len(examples), 'epochs': epochs, 'lr': lr, 'weight_decay': weight_decay,
            'batch_size': batch_size, 'n_trainable_slice_params': n_params,
            'first_batch_loss': round(first_loss, 4) if first_loss is not None else None,
            'final_batch_loss': round(last_loss, 4) if last_loss is not None else None,
            'train_s': round(total_s, 2), 'history': history, 'eval_history': eval_history}


def train_separate(model, tok, freeze, slices, epochs, lr, weight_decay, batch_size,
                   seed=0, log_prefix='[s16sep]'):
    t0 = time.time()
    per_slice = []
    for k, sl in enumerate(slices):
        stats = train_slice_adapter(model, tok, freeze, k, sl['train'], epochs=epochs, lr=lr,
                                    batch_size=batch_size, weight_decay=weight_decay,
                                    max_len=160, log_prefix=log_prefix, seed=seed)
        per_slice.append(stats)
    freeze.mode = 'sum'
    freeze.active_k = -1
    return {'n_examples_total': int(sum(s['n_examples'] for s in per_slice)),
            'epochs': epochs, 'lr': lr, 'weight_decay': weight_decay, 'batch_size': batch_size,
            'train_s': round(time.time() - t0, 2), 'per_slice': per_slice}


def save_adapter_state(freeze, path):
    state = {}
    for k in sorted(freeze.adapters.keys()):
        for l in freeze.layers:
            A, B = freeze.adapters[k][l]
            state[f'k{k}_l{l}_A'] = A.detach().cpu().clone()
            state[f'k{k}_l{l}_B'] = B.detach().cpu().clone()
    torch.save(state, path)
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for ch in iter(lambda: f.read(1 << 20), b''):
            h.update(ch)
    return {'path': path, 'bytes': os.path.getsize(path), 'sha256': h.hexdigest()}


def load_adapter_state(freeze, state, device='cuda'):
    with torch.no_grad():
        for k in sorted(freeze.adapters.keys()):
            for l in freeze.layers:
                A, B = freeze.adapters[k][l]
                A.copy_(state[f'k{k}_l{l}_A'].to(device=device, dtype=torch.float32))
                B.copy_(state[f'k{k}_l{l}_B'].to(device=device, dtype=torch.float32))


def timed_gen(model, tok, freeze, qs, mode, max_new_tokens, repeats=2, batch_size=16):
    times = []
    for _ in range(repeats):
        _, el = gen_eval(model, tok, freeze, qs, max_new_tokens, batch_size=batch_size,
                         mode=mode, adapter_k=-1)
        times.append(el)
    return {'n_queries': len(qs), 'repeats': repeats, 'times_s': [round(t, 3) for t in times],
            'mean_s': round(float(np.mean(times)), 3),
            'mean_ms_per_query': round(float(np.mean(times) * 1000.0 / max(1, len(qs))), 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', choices=['joint', 'separate'], required=True)
    ap.add_argument('--model', default='Qwen/Qwen2.5-0.5B-Instruct')
    ap.add_argument('--cache-dir', default='/content/freeze_v11/cache')
    ap.add_argument('--out-dir', default='/content/freeze_v11/results')
    ap.add_argument('--tag', default='active_all_seed0')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--n-slices', type=int, default=8)
    ap.add_argument('--n-entities', type=int, default=10)
    ap.add_argument('--n-eval-per-slice', type=int, default=12)
    ap.add_argument('--layers', default='8,12,16,20,23')
    ap.add_argument('--rank', type=int, default=224)
    ap.add_argument('--epochs', type=int, default=12)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--weight-decay', type=float, default=0.01)
    ap.add_argument('--train-batch', type=int, default=8)
    ap.add_argument('--max-new-tokens', type=int, default=8)
    ap.add_argument('--eval-every', type=int, default=2)
    ap.add_argument('--speed-queries', type=int, default=24)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    assert torch.cuda.is_available(), 'CUDA required'
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    t_all = time.time()
    print('[s16] args', json.dumps(vars(args)), flush=True)

    t0 = time.time()
    model, tok = get_model_and_tok(args.model, args.cache_dir)
    base_params = int(sum(p.numel() for p in model.parameters()))
    D = model.config.hidden_size
    layer_idxs = [int(x) for x in args.layers.split(',')]
    rank = args.rank
    freeze = InternalFreeze(model, layer_idxs, rank=rank, seed=args.seed)
    model._freeze_ref = freeze
    slice_params = freeze.params_per_slice()
    K = args.n_slices
    extra_params = slice_params * K
    total_active = base_params + extra_params
    trainable_initial = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    assert trainable_initial == 0
    base_hash_start = base_checksum(model)
    print(f'[s16] LOADED params={base_params:,} D={D} layers={layer_idxs} rank={rank} '
          f'n_slices={K} slice_params={slice_params:,} extra={extra_params:,} '
          f'total_active={total_active:,} ({total_active/1e9:.4f}B, extra {100.0*extra_params/base_params:.3f}%) '
          f'base_sha={base_hash_start[:16]} ({time.time()-t0:.1f}s)', flush=True)

    # ---------------- data ----------------
    slices = build_freeze_slices(K, args.n_entities, args.n_eval_per_slice, seed=args.seed)
    test_unk = []
    for sl in slices:
        test_unk.extend(sl['eval'])
    unk_qs = [x['q'] for x in test_unk]
    unk_gold = [x['a'] for x in test_unk]
    known_qs = [q for q, a in KNOWN_QA]
    known_gold = [a for q, a in KNOWN_QA]
    n_train_pairs = int(sum(len(sl['train']) for sl in slices))
    print(f'[s16] DATA slices={K} facts={K*args.n_entities*4} train_pairs={n_train_pairs} '
          f'eval_queries={len(unk_qs)} known_qa={len(known_qs)} '
          f'example={slices[0]["train"][0]}', flush=True)

    # ---------------- base metrics (no adapters added yet) ----------------
    t0 = time.time()
    base_eval = eval_no_adapter(model, tok, freeze, unk_qs, unk_gold, args.max_new_tokens)
    base_known = eval_known(model, tok, freeze, known_qs, known_gold, args.max_new_tokens, mode='single')
    print(f'[s16] BASE heldout={base_eval["acc"]["correct"]}/{base_eval["acc"]["n"]} '
          f'({base_eval["acc"]["accuracy"]:.4f}) known={base_known["acc"]["correct"]}/{base_known["acc"]["n"]} '
          f'({base_known["acc"]["accuracy"]:.4f}) gen={time.time()-t0:.1f}s', flush=True)

    fw_path = os.path.join(args.cache_dir, 'fineweb_eval_tokens_64x128.json')
    fw_windows = get_fineweb_windows(tok, fw_path, n_windows=64, window_len=128)
    base_nll = nll_windows(model, freeze, fw_windows, mode='single', adapter_k=-1)
    print(f'[s16] BASE fineweb_nll={base_nll:.5f} (64 windows x 128 tokens)', flush=True)

    spec_qs = unk_qs[:args.speed_queries]
    base_speed = timed_gen(model, tok, freeze, spec_qs, 'single', args.max_new_tokens,
                           repeats=2, batch_size=16)

    results = {
        'args': vars(args), 'model': args.model, 'base_params': base_params, 'd_model': D,
        'layer_idxs': layer_idxs, 'rank': rank, 'n_slices': K,
        'slice_params': slice_params, 'extra_params': extra_params,
        'total_active_params': total_active, 'total_active_billions': round(total_active / 1e9, 4),
        'extra_params_pct_of_base': round(100.0 * extra_params / base_params, 4),
        'trainable_base_params': 0, 'base_sha256_start': base_hash_start,
        'data': {'source': 'Exp24 synthetic fictional facts (if_data.py), held-out templates',
                 'n_slices': K, 'facts': K * args.n_entities * 4, 'train_pairs': n_train_pairs,
                 'eval_queries': len(unk_qs), 'known_qa': len(known_qs),
                 'per_slice_eval': [len(sl['eval']) for sl in slices]},
        'base': {'heldout': base_eval, 'known': base_known, 'fineweb_nll': round(float(base_nll), 5),
                 'speed': base_speed},
    }

    # ---------------- train requested arm ----------------
    if args.arm == 'joint':
        def cb(ep):
            model.eval()
            a, el = gen_eval(model, tok, freeze, unk_qs, args.max_new_tokens, mode='sum', adapter_k=-1)
            model.train()
            corr = [gold_match(x, g) for x, g in zip(a, unk_gold)]
            return {'epoch': ep, 'correct': int(sum(corr)), 'n': len(corr),
                    'heldout_acc': round(float(np.mean(corr)), 4), 'gen_s': round(el, 2)}
        train_stats = train_joint(model, tok, freeze, slices, epochs=args.epochs, lr=args.lr,
                                  weight_decay=args.weight_decay, batch_size=args.train_batch,
                                  seed=args.seed, eval_cb=cb, eval_every=args.eval_every)
    else:
        train_stats = train_separate(model, tok, freeze, slices, epochs=args.epochs, lr=args.lr,
                                     weight_decay=args.weight_decay, batch_size=args.train_batch,
                                     seed=args.seed)

    # ---------------- post eval ----------------
    model.eval()
    freeze.mode = 'sum'
    freeze.active_k = -1
    post = eval_post(model, tok, freeze, slices, args.max_new_tokens)
    known_sum = eval_known(model, tok, freeze, known_qs, known_gold, args.max_new_tokens, mode='sum')
    base_correct_idx = [i for i, c in enumerate(base_known['correct']) if c]
    known_sum_on_base_correct = {
        'n': len(base_correct_idx),
        'correct': int(sum(1 for i in base_correct_idx if known_sum['correct'][i])),
        'accuracy': round(float(np.mean([known_sum['correct'][i] for i in base_correct_idx])), 4) if base_correct_idx else None,
    }
    sum_nll = nll_windows(model, freeze, fw_windows, mode='sum', adapter_k=-1)
    sum_speed = timed_gen(model, tok, freeze, spec_qs, 'sum', args.max_new_tokens,
                          repeats=2, batch_size=16)

    # removal check: adapters attached but inactive (no_adapter) should match base on first 8
    rem_qs = unk_qs[:8]
    rem_ans, _ = gen_eval(model, tok, freeze, rem_qs, args.max_new_tokens, mode='single', adapter_k=-1)
    changed_after_remove = int(sum(1 for a, b in zip(rem_ans, base_eval['answers'][:8]) if a.strip() != b.strip()))

    # save state and reload identity
    state_path = os.path.join(args.out_dir, f'{args.tag}_{args.arm}_adapters.pt')
    state_info = save_adapter_state(freeze, state_path)
    sum_ans_before, _ = gen_eval(model, tok, freeze, rem_qs, args.max_new_tokens, mode='sum', adapter_k=-1)
    state = torch.load(state_path, map_location='cpu', weights_only=True)
    load_adapter_state(freeze, state)
    sum_ans_after, _ = gen_eval(model, tok, freeze, rem_qs, args.max_new_tokens, mode='sum', adapter_k=-1)
    identical_after_reload = int(sum(1 for a, b in zip(sum_ans_before, sum_ans_after) if a.strip() == b.strip()))
    del state
    freeze.mode = 'single'; freeze.active_k = -1
    base_hash_end = base_checksum(model)

    print(f'[s16] ARM={args.arm} POST all_active_sum={post["all_active_sum"]["acc"]["correct"]}/{post["all_active_sum"]["acc"]["n"]} '
          f'({post["all_active_sum"]["acc"]["accuracy"]:.4f}) '
          f'oracle_single={post["single_slice_oracle"]["acc"]["correct"]}/{post["single_slice_oracle"]["acc"]["n"]} '
          f'({post["single_slice_oracle"]["acc"]["accuracy"]:.4f})', flush=True)
    print(f'[s16] ARM={args.arm} KNOWN all_active={known_sum["acc"]["correct"]}/{known_sum["acc"]["n"]} '
          f'({known_sum["acc"]["accuracy"]:.4f}) base_correct_retained={known_sum_on_base_correct["correct"]}/{known_sum_on_base_correct["n"]} '
          f'fineweb_nll base={base_nll:.5f} -> sum={sum_nll:.5f}', flush=True)
    print(f'[s16] ARM={args.arm} SPEED base={base_speed["mean_ms_per_query"]}ms/query '
          f'sum={sum_speed["mean_ms_per_query"]}ms/query', flush=True)
    print(f'[s16] ARM={args.arm} REMOVAL changed={changed_after_remove}/8 '
          f'reload_identical={identical_after_reload}/8 base_unchanged={base_hash_start == base_hash_end}', flush=True)
    print(f'[s16] ARM={args.arm} TRAIN {train_stats.get("train_s")}s '
          f'loss {train_stats.get("first_batch_loss")} -> {train_stats.get("final_batch_loss")}', flush=True)

    results.update({
        'arm': args.arm, 'training': train_stats,
        'post': post,
        'known_all_active': known_sum,
        'known_all_active_on_base_correct': known_sum_on_base_correct,
        'fineweb_nll_all_active': round(float(sum_nll), 5),
        'fineweb_nll_delta_all_minus_base': round(float(sum_nll - base_nll), 5),
        'speed_all_active': sum_speed,
        'removal_reload': {'n_check': 8, 'changed_after_remove': changed_after_remove,
                           'identical_after_reload': identical_after_reload,
                           'base_sha256_end': base_hash_end,
                           'base_weights_unchanged': bool(base_hash_start == base_hash_end),
                           'adapter_state': state_info},
        'contrasts': {
            'all_active_minus_base_heldout': paired_acc_contrast(
                post['all_active_sum']['correct'], base_eval['correct'], label='sum_base'),
            'oracle_minus_base_heldout': paired_acc_contrast(
                post['single_slice_oracle']['correct'], base_eval['correct'], label='oracle_base'),
            'all_active_minus_oracle_heldout': paired_acc_contrast(
                post['all_active_sum']['correct'], post['single_slice_oracle']['correct'],
                label='sum_oracle'),
            'known_all_minus_base': paired_acc_contrast(
                known_sum['correct'], base_known['correct'], label='known_sum_base'),
        },
        'total_elapsed_s': round(time.time() - t_all, 1),
    })
    out_path = os.path.join(args.out_dir, f'{args.tag}_{args.arm}.json')
    json.dump(results, open(out_path, 'w'), indent=1)
    print(f'[s16] DONE arm={args.arm} elapsed={results["total_elapsed_s"]}s saved={out_path}', flush=True)


if __name__ == '__main__':
    main()
