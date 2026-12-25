"""Exp32 trainer: 11.0M Progressive-Freeze Anthracite LM on T4.

Base active at step 0: 10.02M params. Freeze bank: 8 slices x 122,880 = 983,040 params.
One slice is defrosted at each scheduled boundary; all earlier slices stay active.
Training budget: exactly 300,000,000 input tokens = 18,750 steps x 16,000 tokens (batch 125, seq 128).
15% of steps are controlled-ICL episodes; the other 85% sample windows uniformly from the
255M-token 9-source mixed LM corpus (which includes 76M sampled Freeze-knowledge tokens).
Optimizer: AnthraOpt v2 (Ortho-Adam).
"""
import argparse, json, math, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import torch.nn.functional as F
from exp32_core import (build_model, count_params, make_optimizer, get_lr, set_optimizer_lr,
                        make_icl_batch, eval_icl, MODEL_SPECS)


class DataMix:
    def __init__(self, data_dir, seq, n_val_windows=32):
        self.data_dir = data_dir
        self.meta = json.load(open(os.path.join(data_dir, "meta.json")))
        self.sources = list(self.meta["source_order"])
        self.train = np.memmap(os.path.join(data_dir, "train.bin"), dtype=np.uint16, mode="r")
        self.offsets = {s: int(self.meta["source_prefix_offsets"][s]) for s in self.sources}
        self.val = {s: np.fromfile(os.path.join(data_dir, f"val_{s}.bin"), dtype=np.uint16)
                    for s in self.sources}
        self.seq = seq
        self.n_val_windows = n_val_windows

    def lm_batch(self, rng, batch):
        n = len(self.train) - self.seq - 1
        offs = rng.integers(0, n, size=batch)
        idx = np.empty((batch, self.seq + 1), dtype=np.int64)
        for i, o in enumerate(offs):
            p = int(o)
            idx[i] = self.train[p:p + self.seq + 1]
        return idx[:, :-1], idx[:, 1:]


@torch.no_grad()
def eval_val(model, data, device, batch=64, n_windows=None):
    model.eval()
    n_windows = n_windows or data.n_val_windows
    res, macro = {}, 0.0
    for s in data.sources:
        arr = data.val[s]
        n_win = min(n_windows, len(arr) // data.seq - 1)
        ids_all = np.stack([arr[w * data.seq:(w + 1) * data.seq + 1] for w in range(n_win)]).astype(np.int64)
        sl, sn = 0.0, 0
        for i in range(0, n_win, batch):
            ids = torch.from_numpy(ids_all[i:i + batch]).to(device)
            x, y = ids[:, :-1], ids[:, 1:]
            with torch.autocast(device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
                logits = model(x)
            l = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum")
            sl += float(l.item()); sn += y.numel()
        res[s] = round(sl / max(1, sn), 5)
        macro += res[s]
    res["macro_nll"] = round(macro / len(data.sources), 5)
    model.train()
    return res


def icl_eval_brief(model, device, seq_len=128, n=200):
    r = eval_icl(model, device, seq_len=seq_len, n=n)
    return {"k0": r["k0"]["acc"], "k1": r["k1"]["acc"], "k2": r["k2"]["acc"],
            "k4": r["k4"]["acc"], "k8": r["k8"]["acc"],
            "k8_unseen_query": r["k8_unseen_query"]["acc"], "has_icl": r["has_icl"],
            "random_chance": r["random_chance"]}


def model_kwargs_from_cfg(cfg):
    keep = ("arch", "d_model", "n_heads", "n_layers", "n_loops", "d_ff", "seq_len", "prelude", "coda",
            "lora_rank", "poisson_depth", "loop_mean", "eval_loops", "min_loops", "film", "inject",
            "zero_init_core", "attn_gate", "value_residual", "short_conv", "conv_k", "mtp", "mtp_weight",
            "n_slices", "freeze_rank", "freeze_init_std")
    out = {k: v for k, v in cfg.items() if k in keep}
    out["name"] = cfg.get("spec_name", "loaded")
    return out


def save_ckpt(path, model, opt, scaler, step, tokens, history, train_time, defrost_events,
              extra=None, optim=True):
    ck = {"state_dict": model.state_dict(), "cfg": model.cfg,
          "freeze_active": [i for i, a in enumerate(model.freeze.active) if a],
          "step": int(step), "tokens": int(tokens), "history": history,
          "train_time_s": float(train_time), "defrost_events": defrost_events}
    if optim:
        ck["optimizer"] = opt.state_dict(); ck["scaler"] = scaler.state_dict()
    if extra:
        ck.update(extra)
    tmp = path + ".tmp"
    torch.save(ck, tmp)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/content/exp32/data")
    ap.add_argument("--out", default="/content/exp32/results/train.json")
    ap.add_argument("--ckpt-dir", default="/content/exp32/ckpts")
    ap.add_argument("--tag", default="pf11m_300m")
    ap.add_argument("--model", default="pf_11m")
    ap.add_argument("--opt", default="anthraopt_v2")
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--adam-lr", type=float, default=0.006)
    ap.add_argument("--adam-wd", type=float, default=0.0)
    ap.add_argument("--muon-wd", type=float, default=0.01)
    ap.add_argument("--ns-steps", type=int, default=5)
    ap.add_argument("--tokens", type=int, default=300_000_000)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--batch", type=int, default=125)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--warmup-frac", type=float, default=0.02)
    ap.add_argument("--min-lr-frac", type=float, default=0.05)
    ap.add_argument("--icl-frac", type=float, default=0.15)
    ap.add_argument("--eval-fracs", default="0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0")
    ap.add_argument("--eval-windows", type=int, default=32)
    ap.add_argument("--log-every", type=int, default=250)
    ap.add_argument("--ckpt-every", type=int, default=500)
    ap.add_argument("--resume-from", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    os.makedirs(args.ckpt_dir, exist_ok=True)
    args.eval_fracs = [float(x) for x in args.eval_fracs.split(",")]
    tok_per_step = args.batch * args.seq
    steps = args.tokens // tok_per_step
    assert steps * tok_per_step == args.tokens, "tokens must be divisible by batch*seq for an exact 300M budget"
    eval_steps = sorted(set([max(1, int(round(steps * f))) for f in args.eval_fracs] + [steps]))
    # defrost at fixed step boundaries; first slice after 24M tokens, last slice after 198M tokens
    defrost_at = [1500, 2812, 4125, 5625, 7125, 8750, 10500, 12375]
    assert all(s < steps for s in defrost_at)

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    spec = dict(MODEL_SPECS[args.model]); spec["name"] = args.model
    model = build_model(spec, seq_len=max(args.seq, 128))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    total_params = count_params(model)
    base_active = model.active_param_count()
    opt, base_lrs, ocfg = make_optimizer(args.opt, model, lr=args.lr, adam_lr=args.adam_lr,
                                         muon_wd=args.muon_wd, adam_wd=args.adam_wd, ns_steps=args.ns_steps)
    scaler = torch.amp.GradScaler(device.type, enabled=(device.type == "cuda"))
    data = DataMix(args.data, args.seq, n_val_windows=args.eval_windows)
    rng = np.random.default_rng(args.seed + 101)
    warmup = max(20, int(steps * args.warmup_frac))

    print(f"[train] tag={args.tag} model={args.model} total_params={total_params:,} base_active={base_active:,} "
          f"freeze_params={total_params-base_active:,} slices={model.freeze.n_slices}x{model.freeze.params_per_slice():,} "
          f"opt={args.opt} lr={args.lr} adam_lr={args.adam_lr} steps={steps} tokens={steps*tok_per_step:,} "
          f"seq={args.seq} batch={args.batch} icl={args.icl_frac} defrost_steps={defrost_at} device={device} "
          f"torch={torch.__version__}", flush=True)
    print(f"[train] model_cfg={model.cfg}", flush=True)

    history = []
    defrost_events = []
    train_time = 0.0
    wall_prev = 0.0
    skipped = 0
    lm_steps = icl_steps = 0
    last_loss = 0.0
    start_step = 0
    active_now = set()
    last_path = os.path.join(args.ckpt_dir, f"{args.tag}_last.pt")
    lean_path = os.path.join(args.ckpt_dir, f"{args.tag}_lean.pt")
    final_path = os.path.join(args.ckpt_dir, f"{args.tag}_final.pt")
    resume_path = args.resume_from or (last_path if os.path.exists(last_path)
                                       else (lean_path if os.path.exists(lean_path) else ""))

    if resume_path and os.path.exists(resume_path) and not args.no_resume:
        ck = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state_dict"], strict=False)
        active_now = set(int(x) for x in ck.get("freeze_active", []))
        model.set_active_slices(active_now)
        if "optimizer" in ck:
            opt.load_state_dict(ck["optimizer"])
        try:
            scaler.load_state_dict(ck["scaler"])
        except Exception:
            pass
        start_step = int(ck["step"]); train_time = float(ck.get("train_time_s", 0.0))
        wall_prev = float(ck.get("wall_time_s", 0.0))
        history = list(ck.get("history", [])); defrost_events = list(ck.get("defrost_events", []))
        extra = ck.get("rng", {})
        if extra:
            rng.bit_generator.state = extra["numpy_rng"]
            torch.set_rng_state(extra["torch_rng"])
        skipped = int(ck.get("skipped", 0)); lm_steps = int(ck.get("lm_steps", 0)); icl_steps = int(ck.get("icl_steps", 0))
        print(f"[resume] loaded {resume_path} at step={start_step} active={sorted(active_now)} has_opt={'optimizer' in ck}", flush=True)
    else:
        # step-0 evaluation before any freeze slice is active
        ev0 = eval_val(model, data, device, n_windows=args.eval_windows)
        ic0 = icl_eval_brief(model, device, seq_len=args.seq, n=200)
        history.append({"step": 0, "tokens": 0, "train_s": 0.0, "active_params": base_active,
                        "freeze_active": [], "eval": ev0, "icl": ic0})
        print(f"[eval] step 0 tok=0.0M active={base_active:,} macro={ev0['macro_nll']:.5f} "
              f"freeze={ev0['freeze']:.4f} fw={ev0['fineweb']:.4f} icl8={ic0['k8']:.3f}", flush=True)

    t_wall0 = time.time()
    t_start = time.time()

    def record(status="running"):
        elapsed_wall = wall_prev + (time.time() - t_wall0)
        active = model.active_param_count()
        rec = {"tag": args.tag, "model": args.model, "spec": spec, "model_cfg": model.cfg,
               "total_params": total_params, "base_active_params": base_active,
               "frozen_params_initial": total_params - base_active,
               "freeze_slice_params": model.freeze.params_per_slice(), "n_slices": model.freeze.n_slices,
               "active_params": int(active), "freeze_active": [i for i, a in enumerate(model.freeze.active) if a],
               "optimizer": ocfg, "args": vars(args), "steps": steps, "steps_done": int(start_step if status == "running" else steps),
               "tokens": steps * tok_per_step, "status": status, "history": history,
               "defrost_events": defrost_events, "skipped_steps": skipped,
               "train_time_s": round(train_time, 2), "wall_time_s": round(elapsed_wall, 2),
               "tokens_per_s": round(steps * tok_per_step / max(train_time, 1e-9), 1),
               "last_loss": round(float(last_loss), 5), "lm_steps": lm_steps, "icl_steps": icl_steps}
        tmp = args.out + ".tmp"
        with open(tmp, "w") as f:
            json.dump(rec, f, indent=1)
        os.replace(tmp, args.out)
        return rec

    model.train()
    for step in range(start_step, steps):
        # progressive defrost before scheduled optimizer steps
        for k, ds in enumerate(defrost_at):
            if step >= ds and k not in active_now:
                added = model.defrost(k)
                active_now.add(k)
                ev = {"step": int(step), "tokens": int(step * tok_per_step), "slice": k, "added_params": int(added),
                      "active_params": int(model.active_param_count())}
                defrost_events.append(ev)
                print(f"[defrost] slice={k} step={step} tok={step*tok_per_step/1e6:.2f}M +{added:,} -> "
                      f"active={model.active_param_count():,}/{total_params:,}", flush=True)
        mult = get_lr(step, steps, warmup, 1.0, args.min_lr_frac)
        set_optimizer_lr(opt, base_lrs, mult)
        opt.zero_grad(set_to_none=True)
        want_icl = (args.icl_frac > 0) and (rng.random() < args.icl_frac)
        ts = time.time()
        with torch.autocast(device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
            if want_icl:
                ids_np, labels_np = make_icl_batch(rng, args.batch, args.seq)
                ids = torch.from_numpy(ids_np).to(device); labels = torch.from_numpy(labels_np).to(device)
                logits = model(ids[:, :-1])
                loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)),
                                       labels[:, :-1].reshape(-1), ignore_index=-100)
                icl_steps += 1
            else:
                x_np, y_np = data.lm_batch(rng, args.batch)
                x = torch.from_numpy(x_np).to(device); y = torch.from_numpy(y_np).to(device)
                logits = model(x)
                loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1))
                lm_steps += 1
        if not torch.isfinite(loss):
            skipped += 1
            print(f"  WARN non-finite loss at step {step}", flush=True)
            continue
        last_loss = float(loss.detach())
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        scaler.step(opt); scaler.update()
        if device.type == "cuda":
            torch.cuda.synchronize()
        train_time += time.time() - ts
        if step == 0 or (step + 1) % args.log_every == 0:
            print(f"  step {step+1}/{steps} tok={(step+1)*tok_per_step/1e6:.2f}M {'icl' if want_icl else 'lm'} "
                  f"loss={last_loss:.4f} gn={float(gn):.2f} active={model.active_param_count():,} "
                  f"train_s={train_time:.1f} tok/s={(step+1)*tok_per_step/max(train_time,1e-9):,.0f}", flush=True)
            record("running")
        if args.ckpt_every > 0 and (step + 1) % args.ckpt_every == 0 and (step + 1) not in eval_steps:
            mid_extra = {"rng": {"numpy_rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state()},
                         "wall_time_s": wall_prev + (time.time() - t_wall0), "skipped": skipped,
                         "lm_steps": lm_steps, "icl_steps": icl_steps,
                         "active_params": int(model.active_param_count())}
            save_ckpt(last_path, model, opt, scaler, step + 1, (step + 1) * tok_per_step, history,
                      train_time, defrost_events, extra=mid_extra, optim=True)
            save_ckpt(lean_path, model, None, scaler, step + 1, (step + 1) * tok_per_step, history,
                      train_time, defrost_events, extra={"active_params": int(model.active_param_count())},
                      optim=False)
        if (step + 1) in eval_steps:
            ev = eval_val(model, data, device, n_windows=args.eval_windows)
            ic = icl_eval_brief(model, device, seq_len=args.seq, n=200)
            history.append({"step": step + 1, "tokens": (step + 1) * tok_per_step, "train_s": round(train_time, 2),
                            "active_params": int(model.active_param_count()),
                            "freeze_active": [i for i, a in enumerate(model.freeze.active) if a],
                            "eval": ev, "icl": ic})
            print(f"[eval] step {step+1}/{steps} tok={(step+1)*tok_per_step/1e6:.1f}M active={model.active_param_count():,} "
                  f"macro={ev['macro_nll']:.5f} freeze={ev['freeze']:.4f} fw={ev['fineweb']:.4f} fm={ev['finemath']:.4f} "
                  f"py={ev['python']:.4f} ts={ev['tinystories']:.4f} sa={ev['synth_arith']:.4f} icl8={ic['k8']:.3f} "
                  f"train_s={train_time:.0f}", flush=True)
            record("running")
            state_extra = {"rng": {"numpy_rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state()},
                           "wall_time_s": wall_prev + (time.time() - t_wall0), "skipped": skipped,
                           "lm_steps": lm_steps, "icl_steps": icl_steps}
            save_ckpt(last_path, model, opt, scaler, step + 1, (step + 1) * tok_per_step, history,
                      train_time, defrost_events, extra=state_extra, optim=True)
            save_ckpt(os.path.join(args.ckpt_dir, f"{args.tag}_step{step+1}.pt"), model, None, scaler,
                      step + 1, (step + 1) * tok_per_step, history, train_time, defrost_events,
                      extra={"active_params": int(model.active_param_count())}, optim=False)

    rec = record("done")
    save_ckpt(final_path, model, None, scaler, steps, steps * tok_per_step, history, train_time,
              defrost_events, extra={"active_params": int(model.active_param_count()),
                                     "rng": {"numpy_rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state()}},
              optim=False)
    print(f"[DONE] {args.tag} final={rec['history'][-1]['eval']['macro_nll']} active={rec['active_params']:,} "
          f"train_s={rec['train_time_s']} wall_s={rec['wall_time_s']} final_ckpt={final_path}", flush=True)


if __name__ == "__main__":
    main()
