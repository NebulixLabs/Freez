"""Helpers for Exp24 stage 2: real QA (TriviaQA), reasoning (GSM8K), coding (MBPP/HumanEval)."""
import json, math, os, re, subprocess, sys, tempfile, time
import numpy as np
import torch
import torch.nn.functional as F
from if_lib import render_ids, pad_batch, embed_texts


def norm_sq(s):
    s = str(s).lower()
    s = re.sub(r'\b(a|an|the)\b', ' ', s)
    s = re.sub(r"[^a-z0-9.]+", ' ', s)
    return ' '.join(s.split())


def trivia_match(resp, aliases):
    r = norm_sq(resp)
    if not r:
        return False
    rtoks = r.split()
    for a in aliases:
        an = norm_sq(a)
        if not an:
            continue
        if an == r:
            return True
        at = an.split()
        for i in range(len(rtoks) - len(at) + 1):
            if rtoks[i:i + len(at)] == at:
                return True
    return False


@torch.no_grad()
def gen_messages(model, tok, freeze, msgs_list, adapter_k=-1, max_new_tokens=64,
                 batch_size=8, need_logprob=False, mode='single'):
    """Batched greedy generation for arbitrary chat message lists."""
    model.eval()
    freeze.mode = mode
    prev_k = freeze.active_k
    freeze.active_k = adapter_k
    id_lists = [render_ids(tok, m, add_generation_prompt=True) for m in msgs_list]
    all_texts, all_lp = [], []
    t0 = time.time()
    for i in range(0, len(id_lists), batch_size):
        chunk = id_lists[i:i + batch_size]
        ids, mask = pad_batch(tok, chunk, left=True)
        ids = ids.to('cuda'); mask = mask.to('cuda')
        gen_kwargs = dict(input_ids=ids, attention_mask=mask, max_new_tokens=max_new_tokens,
                          do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
        if need_logprob:
            out = model.generate(**gen_kwargs, return_dict_in_generate=True, output_scores=True)
            seq = out.sequences
            new = seq[:, ids.shape[1]:]
            scores = torch.stack(out.scores, dim=1).float()
            T = scores.shape[1]
            lp = torch.log_softmax(scores, dim=-1)
            chosen = new[:, :T]
            tok_lp = lp.gather(-1, chosen.unsqueeze(-1)).squeeze(-1)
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


# ----------------------------- GSM8K -----------------------------
def gsm_gold(ans):
    m = re.search(r'####\s*([\-0-9.,]+)', str(ans))
    if not m:
        return None
    return float(m.group(1).replace(',', '').rstrip('.'))


def gsm_clean_solution(ans):
    s = re.sub(r'<<[^>]*>>', '', str(ans))
    s = re.sub(r'####\s*([\-0-9.,]+)', r'Answer: \1', s)
    return s.strip()


def extract_answer_number(text):
    """Extract final numeric answer from generated solution."""
    t = str(text)
    pats = [r'(?i)answer\s*(?:is|:|=)\s*\$?\s*(-?\d[\d,]*(?:\.\d+)?)',
            r'(?i)final answer\s*(?:is|:|=)?\s*\$?\s*(-?\d[\d,]*(?:\.\d+)?)',
            r'\\boxed\{\s*(-?\d[\d,]*(?:\.\d+)?)\s*\}']
    for p in pats:
        ms = re.findall(p, t)
        if ms:
            try:
                return float(ms[-1].replace(',', ''))
            except Exception:
                pass
    ms = re.findall(r'-?\d[\d,]*(?:\.\d+)?', t)
    if ms:
        try:
            return float(ms[-1].replace(',', ''))
        except Exception:
            return None
    return None


def num_eq(pred, gold):
    if pred is None or gold is None:
        return False
    return abs(float(pred) - float(gold)) <= 1e-4 * max(1.0, abs(float(gold)))


GSM_SYSTEM = "You are a precise math tutor. Solve the problem step by step and end with 'Answer: <number>'."


def gsm_user(q):
    return "Problem: " + q.strip() + "\nSolution:"


def gsm_msgs(q, rag_examples=None):
    if rag_examples:
        ex_txt = ""
        for ex in rag_examples:
            ex_txt += f"Problem: {ex['q'].strip()}\nSolution: {ex['solution']}\n\n"
        content = ("Here are some worked examples.\n\n" + ex_txt +
                   f"Now solve this problem.\nProblem: {q.strip()}\nSolution:")
    else:
        content = gsm_user(q)
    return [{'role': 'system', 'content': GSM_SYSTEM}, {'role': 'user', 'content': content}]


def gsm_train_msgs(q, solution):
    return [{'role': 'system', 'content': GSM_SYSTEM},
            {'role': 'user', 'content': gsm_user(q)},
            {'role': 'assistant', 'content': solution}]


# ----------------------------- coding utils -----------------------------
def extract_code_block(text):
    t = str(text)
    ms = re.findall(r'```(?:python|py)?\s*\n(.*?)```', t, flags=re.S)
    if ms:
        return ms[-1].strip('\n')
    m = re.search(r'(?m)^(?:def |class |import |from )', t)
    if m:
        return t[m.start():].strip()
    return t.strip()


def mbpp_func_name(code):
    m = re.search(r'def\s+(\w+)\s*\(', str(code))
    return m.group(1) if m else None


def build_mbpp_prompt(text, name):
    return (f"{text.strip()}\n\nWrite the Python function named `{name}` that solves the task. "
            "Return only the code inside a single ```python ... ``` block, with no explanation.")


def mbpp_msgs(text, name, rag_examples=None):
    content = ""
    if rag_examples:
        content += "Here are some worked examples of Python tasks and solutions.\n\n"
        for ex in rag_examples:
            content += f"Task: {ex['prompt'].strip()}\nSolution:\n```python\n{ex['code'].strip()}\n```\n\n"
        content += "Now solve this task.\n\n"
    content += build_mbpp_prompt(text, name)
    return [{'role': 'system', 'content': 'You are an expert Python programmer. Write correct, self-contained functions.'},
            {'role': 'user', 'content': content}]


def mbpp_train_msgs(text, name, code):
    return [{'role': 'system', 'content': 'You are an expert Python programmer. Write correct, self-contained functions.'},
            {'role': 'user', 'content': build_mbpp_prompt(text, name)},
            {'role': 'assistant', 'content': "```python\n" + str(code).strip() + "\n```"}]


def run_python(script, timeout=5.0):
    d = tempfile.mkdtemp(prefix='evalpy_')
    try:
        p = subprocess.run([sys.executable, '-I', '-c', script], timeout=timeout,
                           stdin=subprocess.DEVNULL, capture_output=True, text=True, cwd=d)
        return p.returncode == 0, (p.stderr or p.stdout or '')[-300:]
    except subprocess.TimeoutExpired:
        return False, 'timeout'
    except Exception as e:
        return False, f'run_error:{type(e).__name__}:{str(e)[:150]}'


def test_mbpp(response, item, timeout=5.0):
    code = extract_code_block(response)
    imports = "\n".join(item.get('test_imports') or [])
    tests = "\n".join(item.get('test_list') or [])
    script = code + "\n\n" + ("\n".join([imports]) if imports else "") + "\n" + tests + "\n"
    ok, err = run_python(script, timeout=timeout)
    return ok, err, code


def he_prompt_text(prompt):
    return ("Complete the following Python function. Return only the complete function code "
            "(including the signature and body) inside a single ```python ... ``` block.\n\n"
            "```python\n" + prompt.rstrip() + "\n```")


def he_msgs(prompt):
    return [{'role': 'system', 'content': 'You are an expert Python programmer.'},
            {'role': 'user', 'content': he_prompt_text(prompt)}]


def test_humaneval(response, item, timeout=5.0):
    code = extract_code_block(response)
    if 'def ' not in code:
        cand = item['prompt'] + str(response)
    else:
        cand = code
    script = (cand.rstrip() + "\n\n" + item['test'] +
              f"\n\ncheck({item['entry_point']})\n")
    ok, err = run_python(script, timeout=timeout)
    return ok, err, cand


# ----------------------------- data loaders -----------------------------
def load_trivia(total_n, seed=0):
    from datasets import load_dataset
    ds = load_dataset('mandarjoshi/trivia_qa', 'rc.nocontext', split='validation')
    ds = ds.shuffle(seed=seed).select(range(min(total_n, len(ds))))
    out = []
    for row in ds:
        a = row['answer']
        aliases = [a.get('value', '')] + list(a.get('aliases') or []) + list(a.get('normalized_aliases') or [])
        aliases = [x for x in aliases if x]
        out.append({'q': row['question'], 'aliases': aliases, 'answer': a.get('value', ''),
                    'id': row['question_id']})
    return out


def qa_msgs(q, choices=None):
    if choices is not None:
        letters = ['A', 'B', 'C', 'D']
        opts = "\n".join(f"{letters[i]}. {c}" for i, c in enumerate(choices))
        content = f"Question: {q}\n{opts}\nAnswer with the letter of the correct option only."
    else:
        content = q.strip() + " Answer with a short phrase."
    return [{'role': 'system', 'content': 'You are a helpful factual assistant. Answer concisely.'},
            {'role': 'user', 'content': content}]


def load_gsm(train_n, eval_n, seed=0):
    from datasets import load_dataset
    tr = load_dataset('openai/gsm8k', 'main', split='train').shuffle(seed=seed)
    te = load_dataset('openai/gsm8k', 'main', split='test').shuffle(seed=seed + 1)
    train = [{'q': tr[i]['question'], 'gold': gsm_gold(tr[i]['answer']),
              'solution': gsm_clean_solution(tr[i]['answer'])} for i in range(min(train_n, len(tr)))]
    ev = [{'q': te[i]['question'], 'gold': gsm_gold(te[i]['answer']),
           'gold_raw': te[i]['answer']} for i in range(min(eval_n, len(te)))]
    return train, ev


def load_mbpp(train_n, eval_n, seed=0):
    from datasets import load_dataset
    tr = load_dataset('google-research-datasets/mbpp', 'sanitized', split='train')
    va = load_dataset('google-research-datasets/mbpp', 'sanitized', split='validation')
    te = load_dataset('google-research-datasets/mbpp', 'sanitized', split='test').shuffle(seed=seed)
    pool = []
    for ds in (tr, va):
        for row in ds:
            name = mbpp_func_name(row['code'])
            if name is None:
                continue
            pool.append({'task_id': row['task_id'], 'text': row['prompt'], 'prompt': row['prompt'],
                         'code': row['code'], 'test_list': list(row['test_list']),
                         'test_imports': list(row.get('test_imports') or []), 'name': name})
    pool = pool[:train_n]
    ev = []
    for i in range(min(eval_n, len(te))):
        row = te[i]
        name = mbpp_func_name(row['code'])
        if name is None:
            continue
        ev.append({'task_id': row['task_id'], 'text': row['prompt'], 'prompt': row['prompt'],
                   'code': row['code'], 'test_list': list(row['test_list']),
                   'test_imports': list(row.get('test_imports') or []), 'name': name})
    return pool, ev


def load_humaneval(n, seed=0):
    from datasets import load_dataset
    ds = load_dataset('openai/openai_humaneval', split='test').shuffle(seed=seed).select(range(n))
    return [{'task_id': r['task_id'], 'prompt': r['prompt'], 'test': r['test'],
             'entry_point': r['entry_point'], 'canonical_solution': r['canonical_solution']} for r in ds]


# ----------------------------- SFT helper -----------------------------
def train_internal_adapter(model, tok, freeze, k, msgs_examples, epochs=3, lr=2e-4,
                           batch_size=4, weight_decay=0.01, max_len=272, grad_accum=1,
                           seed=0, log_prefix='', log_every=20, load_path=None, save_path=None):
    """Defrost an internal residual adapter k on chat examples (loss on assistant tokens only).
    If load_path exists, loads the saved slice adapter and skips training (resume support)."""
    t0 = time.time()
    freeze.add_slice(k)
    if load_path and os.path.exists(load_path):
        sd = torch.load(load_path, map_location='cpu')
        with torch.no_grad():
            for l in freeze.layers:
                A, B = freeze.adapters[k][l]
                A.copy_(sd[f'A_{l}'].to(device=A.device, dtype=A.dtype))
                B.copy_(sd[f'B_{l}'].to(device=B.device, dtype=B.dtype))
        print(f"{log_prefix}[sft k={k}] loaded saved adapter from {load_path}", flush=True)
        return {'slice': k, 'loaded_from': load_path, 'total_s': 0.0, 'train_s': 0.0,
                'n_examples': len(msgs_examples), 'epochs': epochs, 'lr': lr,
                'first_batch_loss': None, 'final_batch_loss': None, 'epoch_losses': []}
    params = freeze.params_of(k)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    examples = []
    for msgs in msgs_examples:
        full_ids = render_ids(tok, msgs, add_generation_prompt=False)
        prompt_ids = render_ids(tok, msgs[:-1], add_generation_prompt=True)
        n_prompt = len(prompt_ids)
        labels = list(full_ids)
        for j in range(min(n_prompt, len(labels))):
            labels[j] = -100
        if len(full_ids) > max_len:
            full_ids = full_ids[:max_len]; labels = labels[:max_len]
        if all(x == -100 for x in labels):
            continue
        examples.append((full_ids, labels))
    freeze.active_k = k
    freeze.mode = 'single'
    g = torch.Generator(device='cpu'); g.manual_seed(seed + 17 * k)
    history = []; first_loss = None; last_loss = None
    n_steps = 0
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
            out = model.model(input_ids=ids, attention_mask=attn, use_cache=False, return_dict=True)
            h = out.last_hidden_state
            lbl_shift = labels[:, 1:]
            sel = lbl_shift != -100
            if not bool(sel.any()):
                continue
            h_sel = h[:, :-1, :][sel]
            targets = lbl_shift[sel]
            logits = F.linear(h_sel.float(), model.lm_head.weight.float())
            loss = F.cross_entropy(logits, targets)
            (loss / grad_accum).backward()
            if (n_steps + 1) % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
            lv = float(loss.detach().item())
            ep_losses.append(lv)
            if first_loss is None:
                first_loss = lv
            last_loss = lv
            n_steps += 1
            if log_every and n_steps % log_every == 0:
                print(f"{log_prefix}[sft k={k}] ep={ep+1} step={n_steps} loss={lv:.4f} elapsed={time.time()-t1:.1f}s", flush=True)
        if len(examples) % (batch_size * grad_accum) != 0:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
        history.append(round(float(np.mean(ep_losses)), 4) if ep_losses else None)
        print(f"{log_prefix}[sft k={k}] epoch {ep+1}/{epochs} done mean_loss={history[-1]} elapsed={time.time()-t1:.1f}s", flush=True)
    model.eval()
    freeze.active_k = -1
    stats = {'slice': k, 'n_examples': len(examples), 'epochs': epochs, 'lr': lr, 'batch_size': batch_size,
             'grad_accum': grad_accum, 'max_len': max_len, 'train_s': round(time.time() - t1, 2),
             'total_s': round(time.time() - t0, 2), 'steps': n_steps,
             'first_batch_loss': round(first_loss, 4) if first_loss is not None else None,
             'final_batch_loss': round(last_loss, 4) if last_loss is not None else None,
             'epoch_losses': history}
    if save_path:
        sd = {}
        for l in freeze.layers:
            A, B = freeze.adapters[k][l]
            sd[f'A_{l}'] = A.detach().cpu().clone()
            sd[f'B_{l}'] = B.detach().cpu().clone()
        torch.save(sd, save_path)
        print(f"{log_prefix}[sft k={k}] saved adapter -> {save_path}", flush=True)
    print(f"{log_prefix}[sft k={k}] done ex={len(examples)} steps={n_steps} loss {stats['first_batch_loss']} -> "
          f"{stats['final_batch_loss']} train={stats['train_s']}s", flush=True)
    return stats
