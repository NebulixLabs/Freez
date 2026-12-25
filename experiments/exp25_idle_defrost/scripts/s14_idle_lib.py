"""Exp25 helpers: embedding-only Freeze gate path + preemptible idle-time defrost worker.

Design notes (honest):
  * In Exp24 stage 1 the gate probe selected by calibration CV was `probe_in_mean` and the
    router used `in_mean` keys. `in_mean` only needs the token embedding layer -> mean pool ->
    L2 normalise. It does NOT need a transformer forward pass. `embed_in_mean_fast` reproduces
    `if_lib.embed_texts(kinds=('in_mean',))` exactly (verified in the main script) without the
    extra forward, which is the legitimate inference speed-up of the internal-Freeze path.
  * Defrost training reuses the Exp24 recipe (frozen base, only slice adapter params trained,
    answer-token-only CE, pre-tokenised batches, AdamW) but splits every batch of 8 into
    preemptible micro-batches. A background thread trains one micro-batch per GPU-lock
    acquisition; queries take priority and wait at most one in-flight micro-batch.
  * Fast training pieces reused from earlier Freeze work: frozen base + adapter-only optimizer
    state (Exp22/Exp24) and answer-token-only loss (Exp24 `train_slice_adapter`). The optional
    `loss_fp16` path computes the lm_head matmul in fp16 and CE in fp32 (standard HF practice).
"""
import os
import time
import threading
import traceback

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_score

from if_lib import render_ids, router_scores


# --------------------------------------------------------------------------------------
# Fast embedding-only gate/router feature path (exact replica of if_lib in_mean)
# --------------------------------------------------------------------------------------
@torch.no_grad()
def embed_in_mean_fast(model, tok, texts):
    """Token-embedding-layer mean pool + L2 normalise. No transformer forward pass."""
    out = []
    hidden = model.config.hidden_size
    for t in texts:
        x = tok.encode(str(t), add_special_tokens=False)
        if not x:
            out.append(np.zeros(hidden, dtype=np.float32))
            continue
        ib = torch.tensor([x], dtype=torch.long, device='cuda')
        te = model.model.embed_tokens(ib)[0].float()  # (L, D)
        pooled = te.mean(0)
        out.append(F.normalize(pooled, dim=0).cpu().numpy().astype(np.float32))
    if not out:
        return np.zeros((0, hidden), dtype=np.float32)
    return np.stack(out, 0).astype(np.float32)


def fit_in_mean_probe(X_cal, y_cal, seed=0, Cs=(0.01, 0.1, 1.0, 10.0)):
    """Same probe recipe as if_eval.fit_eval_probe, but returns the fitted sklearn pipeline."""
    y_cal = np.asarray(y_cal).astype(int)
    n_pos = int(y_cal.sum())
    n_neg = int(len(y_cal) - n_pos)
    skf = StratifiedKFold(n_splits=max(2, min(5, n_pos, n_neg)), shuffle=True, random_state=seed)
    best = None
    grid = {}
    for C in Cs:
        pipe = make_pipeline(StandardScaler(with_mean=False),
                             LogisticRegression(C=C, max_iter=5000, solver='lbfgs'))
        try:
            sc = cross_val_score(pipe, X_cal, y_cal, cv=skf, scoring='balanced_accuracy').mean()
        except Exception:
            sc = 0.0
        grid[str(C)] = round(float(sc), 4)
        if best is None or sc > best[0] + 1e-9:
            best = (float(sc), C, pipe)
    cv_score, C, pipe = best
    pipe.fit(X_cal, y_cal)
    return pipe, {'cal_cv_balanced_accuracy': round(cv_score, 4), 'C': C, 'cal_cv_grid': grid}


def fast_gate_route(emb, pipe, slice_keys, thr=0.5):
    """Gate probability + slice route from a precomputed in_mean embedding (N,D) or (D,)."""
    e = np.asarray(emb, dtype=np.float32)
    single = (e.ndim == 1)
    if single:
        e = e[None, :]
    p_unk = pipe.predict_proba(e)[:, 1]
    route = np.full(len(e), -1, dtype=np.int64)
    rscore = np.full(len(e), np.nan, dtype=np.float32)
    unk_mask = p_unk >= thr
    if bool(unk_mask.any()):
        sc = router_scores(e[unk_mask], slice_keys)
        idx = sc.argmax(1)
        route[unk_mask] = idx
        rscore[unk_mask] = sc[np.arange(len(idx)), idx]
    if single:
        return float(p_unk[0]), int(route[0]), float(rscore[0])
    return p_unk, route, rscore


# --------------------------------------------------------------------------------------
# Preemptible slice trainer (Exp24 defrost recipe, micro-batch granularity)
# --------------------------------------------------------------------------------------
class SliceTrainer:
    """Defrost trainer for one internal-Freeze slice, executed one micro-batch per call.

    Mathematically equivalent to if_lib.train_slice_adapter(epochs, lr, batch_size, ...):
      * identical tokenisation (system + question + ' Answer with only the value.' + answer)
      * identical example ordering (Generator seeded seed + 17*k)
      * identical loss: mean CE over answer tokens of each full batch of `batch_size`
      * gradient accumulation over micro-batches reproduces the full-batch gradient before
        clip_grad_norm_ + AdamW.step()
    """

    def __init__(self, model, tok, freeze, k, train_examples, epochs=12, lr=1e-3,
                 batch_size=8, weight_decay=0.01, max_len=160, micro_batch=2, seed=0,
                 loss_fp16=True):
        self.model = model
        self.tok = tok
        self.freeze = freeze
        self.k = int(k)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.micro_batch = max(1, min(int(micro_batch), self.batch_size))
        self.loss_fp16 = bool(loss_fp16)
        self.max_len = int(max_len)

        freeze.add_slice(self.k)
        self.params = freeze.params_of(self.k)
        self.opt = torch.optim.AdamW(self.params, lr=lr, weight_decay=weight_decay)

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
            if len(full_ids) > self.max_len:
                full_ids = full_ids[:self.max_len]
                labels = labels[:self.max_len]
            examples.append((full_ids, labels))
        self.examples = examples
        self.n_examples = len(examples)

        g = torch.Generator(device='cpu')
        g.manual_seed(int(seed) + 17 * self.k)
        self.schedule = []  # (epoch_idx, [example indices])
        for ep in range(self.epochs):
            order = torch.randperm(len(examples), generator=g).tolist()
            for i in range(0, len(examples), self.batch_size):
                self.schedule.append((ep, order[i:i + self.batch_size]))
        self.n_batches_total = len(self.schedule)

        self.batch_idx = 0
        self.micro_idx = 0
        self.n_steps = 0       # optimizer steps
        self.n_micro = 0       # micro-batches processed
        self.first_loss = None
        self.last_loss = None
        self.batch_losses = []
        self.epoch_losses = []
        self._epoch_buf = []
        self._cur_loss_t = None
        self._cur_epoch = None
        self.micro_chunks = []
        self.total_tokens = 0
        if not self.done:
            self._prep_batch()

    @property
    def done(self):
        return self.batch_idx >= len(self.schedule)

    def _prep_batch(self):
        ep, idxs = self.schedule[self.batch_idx]
        self._cur_epoch = ep
        self.micro_chunks = [idxs[i:i + self.micro_batch]
                             for i in range(0, len(idxs), self.micro_batch)]
        self.total_tokens = 0
        for j in idxs:
            lab = self.examples[j][1]
            self.total_tokens += int(sum(1 for t in lab[1:] if t != -100))
        self._cur_loss_t = None
        self.micro_idx = 0

    def _build_micro(self, chunk):
        batch = [self.examples[j] for j in chunk]
        maxlen = max(len(x[0]) for x in batch)
        ids = torch.full((len(batch), maxlen), self.tok.pad_token_id, dtype=torch.long)
        labels = torch.full((len(batch), maxlen), -100, dtype=torch.long)
        attn = torch.zeros((len(batch), maxlen), dtype=torch.long)
        for bi, (x, y) in enumerate(batch):
            ids[bi, :len(x)] = torch.tensor(x, dtype=torch.long)
            labels[bi, :len(y)] = torch.tensor(y, dtype=torch.long)
            attn[bi, :len(x)] = 1
        return ids.to('cuda'), labels.to('cuda'), attn.to('cuda')

    def micro_step(self):
        """Run one micro-batch forward/backward; optimizer step on the last micro of a batch."""
        if self.done:
            return {'loss': None, 'batch_done': False, 'done': True,
                    'steps': self.n_steps, 'micro': self.n_micro}
        chunk = self.micro_chunks[self.micro_idx]
        n_micro = len(self.micro_chunks)
        if self.micro_idx == 0:
            self.opt.zero_grad(set_to_none=True)

        ids, labels, attn = self._build_micro(chunk)
        out = self.model.model(input_ids=ids, attention_mask=attn, use_cache=False, return_dict=True)
        h = out.last_hidden_state
        lbl_shift = labels[:, 1:]
        sel = lbl_shift != -100
        loss_micro = None
        if bool(sel.any()):
            h_sel = h[:, :-1, :][sel]
            targets = lbl_shift[sel]
            w = self.model.lm_head.weight
            if self.loss_fp16:
                logits = F.linear(h_sel.to(w.dtype), w)
            else:
                logits = F.linear(h_sel.float(), w.float())
            loss_micro = F.cross_entropy(logits.float(), targets, reduction='sum') / max(1, self.total_tokens)
            loss_micro.backward()
            self._cur_loss_t = loss_micro.detach() if self._cur_loss_t is None else (self._cur_loss_t + loss_micro.detach())

        self.n_micro += 1
        batch_done = False
        out_loss = None
        if self.micro_idx == n_micro - 1:
            lv = float(self._cur_loss_t.item()) if self._cur_loss_t is not None else None
            torch.nn.utils.clip_grad_norm_(self.params, 1.0)
            self.opt.step()
            self.opt.zero_grad(set_to_none=True)
            self.n_steps += 1
            if lv is not None:
                self.batch_losses.append(lv)
                self._epoch_buf.append(lv)
                if self.first_loss is None:
                    self.first_loss = lv
                self.last_loss = lv
            # epoch boundary?
            next_ep = None if self.batch_idx + 1 >= len(self.schedule) else self.schedule[self.batch_idx + 1][0]
            if next_ep is None or next_ep != self._cur_epoch:
                if self._epoch_buf:
                    self.epoch_losses.append(round(float(np.mean(self._epoch_buf)), 4))
                else:
                    self.epoch_losses.append(None)
                self._epoch_buf = []
            self.batch_idx += 1
            self.micro_idx = 0
            batch_done = True
            out_loss = lv
            if not self.done:
                self._prep_batch()
        else:
            self.micro_idx += 1
        return {'loss': out_loss, 'batch_done': batch_done, 'done': self.done,
                'steps': self.n_steps, 'micro': self.n_micro}


# --------------------------------------------------------------------------------------
# Preemptible idle-time defrost worker
# --------------------------------------------------------------------------------------
class _QuerySlot:
    def __init__(self, worker):
        self.worker = worker
        self.wait_ms = 0.0

    def __enter__(self):
        self.wait_ms = self.worker._slot_enter()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.worker._slot_exit()
        return False


class IdleDefrostWorker:
    """Background defrost thread that only runs when no query is being served.

    - Queries call `with worker.request_slot():` <do GPU inference>.
      Enter increments busy_queries, then waits for the GPU lock. If the worker is mid
      micro-batch, the wait is at most one micro-batch; otherwise ~0.
    - The worker acquires the GPU lock non-blocking for exactly one micro-batch, re-checks
      that no query is waiting/busy, and releases. If a query is waiting, the worker skips.
    - `idle_grace_s > 0` additionally requires that no query has arrived for that long
      before starting the next micro-batch (strict idle-window mode); 0 = preemptible mode.
    """

    def __init__(self, model, tok, freeze, slices, *, epochs=12, lr=1e-3, batch_size=8,
                 micro_batch=2, weight_decay=0.01, max_len=160, seed=0, loss_fp16=True,
                 idle_grace_s=0.0, adapter_dir=None, tag='idle', verbose=True):
        self.model = model
        self.tok = tok
        self.freeze = freeze
        self.slices = slices
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.micro_batch = micro_batch
        self.weight_decay = weight_decay
        self.max_len = max_len
        self.seed = seed
        self.loss_fp16 = loss_fp16
        self.idle_grace_s = float(idle_grace_s)
        self.adapter_dir = adapter_dir
        self.tag = tag
        self.verbose = verbose

        self.gpu_lock = threading.Lock()
        self.cond = threading.Condition()
        self.pending = []
        self.queued_at = {}
        self.current = None
        self.current_started_at = None
        self.current_chunks = 0
        self.ready = set()
        self.jobs = {}
        self.busy_queries = 0
        self.last_query_end = -1e9
        self.cancel_current = False
        self.stop_flag = False
        self.error = None
        self.chunk_ms = []
        self.query_lock_waits_ms = []
        self._thread = None
        self._trainer = None

    # ---------------- lifecycle ----------------
    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        with self.cond:
            self.stop_flag = True
            self.cancel_current = True
            self.cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=15.0)

    # ---------------- query side ----------------
    def request_slot(self):
        return _QuerySlot(self)

    def _slot_enter(self):
        with self.cond:
            self.busy_queries += 1
            self.cond.notify_all()
        t0 = time.perf_counter()
        self.gpu_lock.acquire()
        wait_ms = (time.perf_counter() - t0) * 1000.0
        self.query_lock_waits_ms.append(wait_ms)
        return wait_ms

    def _slot_exit(self):
        self.gpu_lock.release()
        with self.cond:
            self.busy_queries -= 1
            self.last_query_end = time.perf_counter()
            self.cond.notify_all()

    # ---------------- job side ----------------
    def enqueue(self, k):
        k = int(k)
        with self.cond:
            if k in self.ready or k == self.current or k in self.pending:
                return False
            self.pending.append(k)
            self.queued_at[k] = time.perf_counter()
            self.cond.notify_all()
            return True

    def queued_or_running(self):
        with self.cond:
            return len(self.pending) + (1 if self.current is not None else 0)

    def wait_all(self, poll=0.25, log_every=10.0, log_prefix='[worker]'):
        t0 = time.perf_counter()
        last_log = t0
        while True:
            if self.error:
                raise RuntimeError(self.error)
            with self.cond:
                pending = len(self.pending)
                cur = self.current
                ready = sorted(self.ready)
            if pending == 0 and cur is None:
                break
            now = time.perf_counter()
            if now - last_log >= log_every:
                last_log = now
                print(f"{log_prefix} waiting: pending={pending} current={cur} ready={ready} "
                      f"elapsed={now - t0:.1f}s", flush=True)
            time.sleep(poll)
        return round(time.perf_counter() - t0, 2)

    def cancel_all(self):
        """Drop queued jobs and abort the current slice (removes its adapter)."""
        with self.cond:
            self.pending = []
            self.cancel_current = True
            self.cond.notify_all()

    # ---------------- internals ----------------
    def _idle_ok_locked(self):
        if self.busy_queries > 0:
            return False
        if self.idle_grace_s > 0.0 and (time.perf_counter() - self.last_query_end) < self.idle_grace_s:
            return False
        return True

    def _abort_current(self):
        with self.cond:
            k = self.current
            self.current = None
            self._trainer = None
            self.cancel_current = False
            self.cond.notify_all()
        if k is not None:
            self.gpu_lock.acquire()
            try:
                self.freeze.active_k = -1
                self.freeze.adapters.pop(k, None)
                self.ready.discard(k)
                if self.verbose:
                    print(f"[worker] aborted slice={k} (adapter removed)", flush=True)
            finally:
                self.gpu_lock.release()

    def _finish_current(self):
        k = self.current
        tr = self._trainer
        t_now = time.perf_counter()
        stats = {
            'slice': int(k), 'n_examples': int(tr.n_examples), 'epochs': int(tr.epochs),
            'batch_size': int(tr.batch_size), 'micro_batch': int(tr.micro_batch),
            'loss_fp16': bool(tr.loss_fp16), 'n_train_batches': int(tr.n_steps),
            'n_micro_batches': int(tr.n_micro),
            'train_s': round(t_now - self.current_started_at, 2) if self.current_started_at else None,
            'queue_to_ready_s': round(t_now - self.queued_at.get(k, self.current_started_at), 2),
            'first_batch_loss': round(tr.first_loss, 4) if tr.first_loss is not None else None,
            'final_batch_loss': round(tr.last_loss, 4) if tr.last_loss is not None else None,
            'epoch_losses': tr.epoch_losses,
        }
        saved = None
        if self.adapter_dir:
            try:
                os.makedirs(self.adapter_dir, exist_ok=True)
                sd = {}
                for l in self.freeze.layers:
                    A, B = self.freeze.adapters[k][l]
                    sd[f'A_{l}'] = A.detach().cpu().float().clone()
                    sd[f'B_{l}'] = B.detach().cpu().float().clone()
                saved = os.path.join(self.adapter_dir, f'{self.tag}_slice{k}.pt')
                torch.save(sd, saved)
            except Exception as e:
                print(f"[worker] adapter save failed slice={k}: {e!r}", flush=True)
                saved = None
        stats['adapter_path'] = saved
        with self.cond:
            self.jobs[int(k)] = stats
            self.ready.add(int(k))
            self.current = None
            self._trainer = None
            self.cond.notify_all()
        if self.verbose:
            print(f"[worker] DONE slice={k} train_s={stats['train_s']} q2r_s={stats['queue_to_ready_s']} "
                  f"batches={stats['n_train_batches']} micro={stats['n_micro_batches']} "
                  f"loss {stats['first_batch_loss']} -> {stats['final_batch_loss']}", flush=True)

    def _run(self):
        try:
            while True:
                with self.cond:
                    if self.stop_flag:
                        break
                    if self.current is None:
                        if not self.pending:
                            self.cond.wait(timeout=0.2)
                            continue
                        if not self._idle_ok_locked():
                            self.cond.wait(timeout=0.05)
                            continue
                        k = self.pending.pop(0)
                        self.current = k
                        self.current_started_at = time.perf_counter()
                        self.current_chunks = 0
                        self.cancel_current = False
                        self._trainer = None
                        if self.verbose:
                            print(f"[worker] START slice={k} queued_wait={self.current_started_at - self.queued_at.get(k, self.current_started_at):.2f}s",
                                  flush=True)
                    else:
                        if self.cancel_current:
                            self._trainer = None
                        elif not self._idle_ok_locked():
                            self.cond.wait(timeout=0.05)
                            continue

                if self._trainer is None:
                    k = self.current
                    if self.cancel_current:
                        self._abort_current()
                        continue
                    # Tiny GPU allocation for the slice adapter: only when idle.
                    self.gpu_lock.acquire()
                    aborted = False
                    try:
                        with self.cond:
                            aborted = self.cancel_current or self.stop_flag or self.current != k
                        if not aborted:
                            self.freeze.active_k = -1
                            self._trainer = SliceTrainer(
                                self.model, self.tok, self.freeze, k, self.slices[k]['train'],
                                epochs=self.epochs, lr=self.lr, batch_size=self.batch_size,
                                weight_decay=self.weight_decay, max_len=self.max_len,
                                micro_batch=self.micro_batch, seed=self.seed,
                                loss_fp16=self.loss_fp16)
                    finally:
                        self.gpu_lock.release()
                    if aborted:
                        self._abort_current()
                        continue

                # One micro-batch per lock acquisition; queries always win the next lock.
                got = self.gpu_lock.acquire(blocking=False)
                if not got:
                    time.sleep(0.0005)
                    continue
                res = None
                dt_ms = 0.0
                abort = False
                try:
                    with self.cond:
                        abort = self.cancel_current
                        allowed = (self.busy_queries == 0 and not self.stop_flag)
                    if abort:
                        pass
                    elif allowed:
                        k = self.current
                        self.freeze.mode = 'single'
                        self.freeze.active_k = k
                        self.model.eval()
                        t0 = time.perf_counter()
                        try:
                            res = self._trainer.micro_step()
                            torch.cuda.synchronize()
                        finally:
                            self.freeze.active_k = -1
                        dt_ms = (time.perf_counter() - t0) * 1000.0
                finally:
                    self.gpu_lock.release()

                if abort:
                    self._abort_current()
                    continue
                if res is None:
                    continue
                self.chunk_ms.append(dt_ms)
                self.current_chunks += 1
                if res.get('done'):
                    self._finish_current()
        except Exception:
            self.error = traceback.format_exc()
            print('[worker] ERROR:\n' + self.error, flush=True)
