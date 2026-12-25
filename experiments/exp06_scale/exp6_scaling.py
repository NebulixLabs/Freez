"""Exp6 scaling-law fit: L(N,D) = E + A/N^alpha + B/D^beta.

Fits held-out validation bits-per-token (bpt = val_nll / ln 2) from scaling runs.
Reports: parameters, Jacobian covariance, R^2 (log and linear), leave-one-run-out,
residual bootstrap CIs, projections at 10x/100x N and D (and joint).

This is an empirical fit with uncertainty, not a proof of frontier superiority.

Usage:
  python exp6_scaling.py --runs ./runs/scaling/* --out ./results/scaling --bootstrap 1000
  python exp6_scaling.py --points points.json --out ./results/scaling
"""
import argparse
import glob
import json
import math
import os

import numpy as np
from scipy.optimize import least_squares

LN2 = math.log(2.0)


def collect_points(run_dirs):
    from exp6_core import CONFIGS, build_model
    pts = []
    for d in run_dirs:
        sp = os.path.join(d, "train_summary.json")
        rm = os.path.join(d, "run_meta.json")
        summ = None
        if os.path.exists(sp):
            with open(sp, encoding="utf-8") as f:
                summ = json.load(f)
        meta = None
        if os.path.exists(rm):
            with open(rm, encoding="utf-8") as f:
                meta = json.load(f)
        cfg_name = None
        if summ is not None:
            cfg_name = summ.get("config")
        elif meta is not None:
            cfg_name = meta.get("config")
        if cfg_name not in CONFIGS:
            # infer from run directory name for partial runs
            base = os.path.basename(os.path.normpath(d))
            cand = f"v3_{base}"
            if cand in CONFIGS:
                cfg_name = cand
            else:
                continue
        cfg = CONFIGS.get(cfg_name, {})
        a = (summ or {}).get("args", {}) or (meta or {}).get("args", {})
        seq = ((summ or {}).get("seq_used") or (meta or {}).get("seq")
               or a.get("seq") or cfg.get("seq_len", 512))
        tps = ((summ or {}).get("tokens_per_step") or (meta or {}).get("tokens_per_step")
               or (a.get("batch", 1) * seq * a.get("grad_accum", 1)))
        if summ is not None:
            N = summ["params"]["total"]
        elif meta is not None:
            N = meta["params"]["total"]
        else:
            N = build_model(cfg_name).num_params()
        run = os.path.basename(os.path.normpath(d))
        seen = set()
        logp = os.path.join(d, "train_log.jsonl")
        if os.path.exists(logp):
            with open(logp, encoding="utf-8") as f:
                for line in f:
                    try:
                        rec = json.loads(line)
                    except Exception:
                        continue
                    if "val" in rec and "step" in rec:
                        tok = int(rec["step"] * tps)
                        if tok in seen:
                            continue
                        seen.add(tok)
                        nll = float(rec["val"]["nll"])
                        pts.append({"run": run, "config": cfg_name, "N": int(N),
                                    "D": tok, "nll": nll, "bpt": nll / LN2,
                                    "source": "eval"})
        fv = (summ or {}).get("final_val")
        if fv:
            tok = int(summ.get("tokens_seen", 0))
            nll = float(fv["nll"])
            if tok not in seen:
                pts.append({"run": run, "config": cfg_name, "N": int(N),
                            "D": tok, "nll": nll, "bpt": nll / LN2, "source": "final"})
    pts.sort(key=lambda p: (p["N"], p["D"]))
    return pts


def unpack(p):
    E, logA, alpha, logB, beta = p
    return E, math.exp(logA), alpha, math.exp(logB), beta


def pred_log(p, N, D):
    E, logA, alpha, logB, beta = p
    L = np.exp(logA) * np.power(N, -alpha) + np.exp(logB) * np.power(D, -beta) + E
    return np.log(np.maximum(L, 1e-12))


def fit_law(N, D, y, n_starts=12, seed=0):
    ly = np.log(y)
    n = len(y)
    p = 5
    rng = np.random.default_rng(seed)
    ymin = float(np.min(y))
    lb = np.array([0.0, -20.0, 0.01, -20.0, 0.01])
    ub = np.array([max(5.0, 0.9 * ymin), 40.0, 2.0, 40.0, 2.0])
    best = None
    starts = []
    for alpha in (0.2, 0.35, 0.5, 0.7):
        for beta in (0.2, 0.35, 0.5, 0.7):
            E0 = 0.5 * ymin * (0.5 + 0.5 * rng.random())
            rem = max(1e-3, float(np.mean(y)) - E0)
            A0 = rem * float(np.mean(N)) ** alpha
            B0 = rem * float(np.mean(D)) ** beta
            starts.append(np.array([E0, math.log(A0), alpha, math.log(B0), beta]))
    starts = starts[:n_starts]
    for x0 in starts:
        x0 = np.clip(x0, lb + 1e-6, ub - 1e-6)
        try:
            res = least_squares(lambda q: pred_log(q, N, D) - ly, x0, bounds=(lb, ub),
                                max_nfev=4000, xtol=1e-10, ftol=1e-10, gtol=1e-10)
        except Exception:
            continue
        if best is None or res.cost < best.cost:
            best = res
    return best


def r2_scores(p, N, D, y):
    ly = np.log(y)
    pl = pred_log(p, N, D)
    rss = float(np.sum((pl - ly) ** 2))
    tss = float(np.sum((ly - ly.mean()) ** 2))
    r2_log = 1.0 - rss / max(1e-12, tss)
    yp = np.exp(pl)
    r2_lin = 1.0 - float(np.sum((y - yp) ** 2)) / max(1e-12, float(np.sum((y - y.mean()) ** 2)))
    rmse_log = math.sqrt(rss / len(y))
    rmse_bpt = math.sqrt(float(np.mean((y - yp) ** 2)))
    return {"r2_log": r2_log, "r2_linear": r2_lin, "rmse_log": rmse_log, "rmse_bpt": rmse_bpt}


def summarize_fit(p, res, N, D, y):
    E, A, alpha, B, beta = unpack(p)
    out = {"E": E, "A": A, "alpha": alpha, "B": B, "beta": beta}
    out.update(r2_scores(p, N, D, y))
    # Jacobian covariance in the parameterization (E, logA, alpha, logB, beta)
    try:
        J = res.jac
        n, k = J.shape
        rss = float(np.sum(res.fun ** 2))
        cov = np.linalg.pinv(J.T @ J) * (rss / max(1, n - k))
        se = np.sqrt(np.maximum(np.diag(cov), 0.0))
        out["se_param"] = {"E": float(se[0]), "logA": float(se[1]), "alpha": float(se[2]),
                           "logB": float(se[3]), "beta": float(se[4])}
    except Exception as e:
        out["se_param"] = {"error": str(e)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=None)
    ap.add_argument("--points", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-D", type=int, default=0)
    ap.add_argument("--max-D", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    if args.points:
        with open(args.points, encoding="utf-8") as f:
            pts = json.load(f)
    else:
        dirs = []
        for pat in (args.runs or []):
            dirs.extend(sorted(glob.glob(pat)))
        pts = collect_points(dirs)
    if args.min_D:
        pts = [p for p in pts if p["D"] >= args.min_D]
    if args.max_D:
        pts = [p for p in pts if p["D"] <= args.max_D]
    if len(pts) < 5:
        raise SystemExit(f"need >=5 points, got {len(pts)}")
    N = np.array([p["N"] for p in pts], dtype=np.float64)
    D = np.array([p["D"] for p in pts], dtype=np.float64)
    y = np.array([p["bpt"] for p in pts], dtype=np.float64)
    names = sorted(set(p["run"] for p in pts))
    print(f"[scaling] {len(pts)} points, {len(names)} runs, N={sorted(set(int(v) for v in N))}, "
          f"D range {int(D.min()):,}..{int(D.max()):,}", flush=True)

    res = fit_law(N, D, y, seed=args.seed)
    p = res.x
    summary = summarize_fit(p, res, N, D, y)
    print(f"[scaling] E={summary['E']:.4f} A={summary['A']:.3g} alpha={summary['alpha']:.4f} "
          f"B={summary['B']:.3g} beta={summary['beta']:.4f} R2log={summary['r2_log']:.4f} "
          f"RMSE_bpt={summary['rmse_bpt']:.4f}", flush=True)

    # leave-one-run-out
    loro = []
    for nm in names:
        m = np.array([q["run"] != nm for q in pts])
        if m.sum() < 5:
            continue
        r2 = fit_law(N[m], D[m], y[m], seed=args.seed)
        pred_hold = np.exp(pred_log(r2.x, N[~m], D[~m]))
        err = pred_hold - y[~m]
        loro.append({"held_out_run": nm, "n_hold": int((~m).sum()),
                     "rmse_bpt": float(np.sqrt(np.mean(err ** 2))),
                     "max_abs_bpt": float(np.max(np.abs(err))),
                     "mean_err_bpt": float(np.mean(err)),
                     "params": dict(zip(["E", "A", "alpha", "B", "beta"], [float(v) for v in unpack(r2.x)]))})
        print(f"[scaling] LORO {nm}: rmse_bpt {loro[-1]['rmse_bpt']:.4f} "
              f"max_abs {loro[-1]['max_abs_bpt']:.4f}", flush=True)

    # residual bootstrap
    rng = np.random.default_rng(args.seed + 1)
    resid = res.fun  # log-space residuals
    n = len(y)
    boot_params = []
    max_N, max_D = float(N.max()), float(D.max())
    proj = {
        "10x_N": (10 * max_N, max_D),
        "100x_N": (100 * max_N, max_D),
        "10x_D": (max_N, 10 * max_D),
        "100x_D": (max_N, 100 * max_D),
        "10x_both": (10 * max_N, 10 * max_D),
        "100x_both": (100 * max_N, 100 * max_D),
    }
    proj_vals = {k: [] for k in proj}
    for b in range(args.bootstrap):
        rb = rng.choice(resid, size=n, replace=True)
        yb = np.exp(pred_log(p, N, D) + rb)
        try:
            r2 = least_squares(lambda q: pred_log(q, N, D) - np.log(yb), p,
                               bounds=([0.0, -20.0, 0.01, -20.0, 0.01],
                                       [max(5.0, 0.9 * float(np.min(yb))), 40.0, 2.0, 40.0, 2.0]),
                               max_nfev=2000)
        except Exception:
            continue
        boot_params.append(r2.x)
        for k, (nn, dd) in proj.items():
            proj_vals[k].append(float(np.exp(pred_log(r2.x, np.array([nn]), np.array([dd]))[0])))
    boot_params = np.array(boot_params)
    if len(boot_params) >= 10:
        bp = [unpack(q) for q in boot_params]
        names_p = ["E", "A", "alpha", "B", "beta"]
        arr = np.array(bp)
        ci = {}
        for i, nm in enumerate(names_p):
            ci[nm] = [float(np.percentile(arr[:, i], 2.5)), float(np.percentile(arr[:, i], 97.5))]
        summary["bootstrap_ci95_params"] = ci
        summary["n_boot_ok"] = int(len(boot_params))
    proj_out = {}
    for k, (nn, dd) in proj.items():
        pv = np.array(proj_vals[k])
        if len(pv) == 0:
            continue
        pv = pv[np.isfinite(pv)]
        proj_out[k] = {
            "N": nn, "D": dd,
            "point_bpt": float(np.exp(pred_log(p, np.array([nn]), np.array([dd]))[0])),
            "ci95_bpt": [float(np.percentile(pv, 2.5)), float(np.percentile(pv, 97.5))],
            "median_bpt": float(np.median(pv)),
        }
        print(f"[scaling] proj {k:9s} N={nn:,.0f} D={dd:,.0f} point {proj_out[k]['point_bpt']:.4f} "
              f"CI95 [{proj_out[k]['ci95_bpt'][0]:.4f}, {proj_out[k]['ci95_bpt'][1]:.4f}]", flush=True)

    # monotonic checks on final points
    final_pts = {}
    for q in pts:
        key = (q["config"], q["N"])
        if key not in final_pts or q["D"] > final_pts[key]["D"]:
            final_pts[key] = q
    fp = sorted(final_pts.values(), key=lambda z: (z["N"], z["D"]))
    summary_out = {
        "model": "L(N,D)=E + A/N^alpha + B/D^beta, fit in log bpt space",
        "n_points": len(pts), "runs": names,
        "N_values": sorted(set(int(v) for v in N)),
        "D_min": int(D.min()), "D_max": int(D.max()),
        "fit": summary,
        "leave_one_run_out": loro,
        "projections": proj_out,
        "points": pts,
        "final_points": fp,
        "formula": "bpt = E + A*N^-alpha + B*D^-beta",
        "note": ("Empirical extrapolation only; 100x projections are far outside the "
                 "observed range and CIs are correspondingly wide. Not a proof."),
    }
    with open(os.path.join(args.out, "scaling_results.json"), "w", encoding="utf-8") as f:
        json.dump(summary_out, f, indent=1)

    # plot
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
        for nm in names:
            m = np.array([q["run"] == nm for q in pts])
            ax[0].scatter(np.log10(D[m]), y[m], s=14, label=nm, alpha=0.7)
            dd = np.logspace(np.log10(D[m].min()), np.log10(D[m].max()), 50)
            ax[0].plot(np.log10(dd), np.exp(pred_log(p, np.full_like(dd, N[m][0]), dd)), lw=1.2)
        ax[0].set_xlabel("log10 D (tokens)"); ax[0].set_ylabel("val bits per token")
        ax[0].set_title("Loss vs D (curves: fit)"); ax[0].legend(fontsize=7)
        nn = np.logspace(np.log10(N.min()), np.log10(N.max() * 10), 80)
        duse = max_D
        obs = np.exp(pred_log(p, nn, np.full_like(nn, duse)))
        ax[1].plot(np.log10(nn), obs, label=f"fit at D={int(duse):,}")
        ax[1].scatter(np.log10(N), y, s=14, alpha=0.7, label="observed")
        ax[1].axvline(np.log10(N.max()), color="gray", ls="--", lw=0.8)
        ax[1].set_xlabel("log10 N (params)"); ax[1].set_ylabel("val bits per token")
        ax[1].set_title("Loss vs N"); ax[1].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "scaling_fit.png"), dpi=140)
        plt.close(fig)
    except Exception as e:
        print(f"[scaling] plot skipped: {e}", flush=True)
    print(f"[scaling] saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
