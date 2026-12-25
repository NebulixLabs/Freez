"""Generate Exp4 figures from results JSON (run after exp4_run.py 100k and 1m)."""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
SCALES = ["100k", "1m"]


def load(scale):
    p = os.path.join(RES, f"exp4_{scale}_results.json")
    if not os.path.exists(p):
        return None
    return json.load(open(p, encoding="utf-8"))


def tau_curves(d):
    taus = [row["tau"] for row in d["seeds"]["seed_0"]["tau_grid"]]
    ppls = []
    for s in d["seeds"].values():
        m = {round(r["tau"], 6): r["ppl"] for r in s["tau_grid"]}
        ppls.append([m.get(round(t, 6), np.nan) for t in taus])
    ppls = np.array(ppls, dtype=float)
    return np.array(taus), ppls


def growth_curves(d):
    ks = None
    curves = []
    act = None
    for s in d["seeds"].values():
        rows = s["growth_router"]
        if ks is None:
            ks = [0] + [r["slices_defrozen"] for r in rows]
            act = [s["params"]["base_active"]] + [r["active_params"] for r in rows]
        curve = [s["freeze_eval_base"]["ppl"]] + [r["router_ppl"] for r in rows]
        curves.append(curve)
    return np.array(ks), np.array(act), np.array(curves, dtype=float)


def plot_scale(scale, d, axs):
    seeds = d["seeds"]
    taus, ppls = tau_curves(d)
    ax = axs[0]
    mean = np.nanmean(ppls, axis=0)
    lo = np.nanmin(ppls, axis=0)
    hi = np.nanmax(ppls, axis=0)
    ax.fill_between(taus, lo, hi, alpha=0.2, color="tab:blue")
    ax.plot(taus, mean, "o-", color="tab:blue", label="router (mean, min-max)")
    base_ppl = np.mean([s["freeze_eval_base"]["ppl"] for s in seeds.values()])
    orc_ppl = np.mean([s["eval_oracle"]["final"]["ppl"] for s in seeds.values()])
    ax.axhline(base_ppl, ls="--", color="tab:red", label=f"base only ({base_ppl:.0f})")
    ax.axhline(orc_ppl, ls=":", color="tab:green", label=f"oracle ({orc_ppl:.2f})")
    tau0 = seeds["seed_0"]["config"]["tau"]
    ax.axvline(tau0, ls="-.", color="gray", label=f"calibrated tau={tau0:.3f}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("router threshold tau (nats)")
    ax.set_ylabel("freeze_1400 PPL (log)")
    ax.set_title(f"Exp4 {scale}: PPL vs tau (3 seeds)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=7)

    ax = axs[1]
    ks, act, curves = growth_curves(d)
    mean = np.nanmean(curves, axis=0)
    lo = np.nanmin(curves, axis=0)
    hi = np.nanmax(curves, axis=0)
    ax.fill_between(act / 1000.0, lo, hi, alpha=0.2, color="tab:purple")
    ax.plot(act / 1000.0, mean, "o-", color="tab:purple")
    ax.set_yscale("log")
    for i in [0, len(ks) // 2, len(ks) - 1]:
        ax.annotate(f"{ks[i]} slices\n{act[i]/1000:.1f}K act.",
                    (act[i] / 1000.0, mean[i]), textcoords="offset points",
                    xytext=(4, -18 if i == 0 else 8), fontsize=7)
    ax.set_xlabel("active params at inference (thousands)")
    ax.set_ylabel("PPL on prefix covered (log)")
    ax.set_title(f"Exp4 {scale}: defreeze growth (router)")
    ax.grid(True, which="both", alpha=0.25)

    ax = axs[2]
    keys = ["base", "random", "shuffled", "router", "oracle"]
    labels = ["base\n(no Freeze)", "random\nslices", "shuffled\nkeys", "router", "oracle"]
    vals = {k: [] for k in keys}
    for s in seeds.values():
        vals["base"].append(s["freeze_eval_base"]["ppl"])
        vals["random"].append(s["eval_random_slices"]["final"]["ppl"])
        vals["shuffled"].append(s["eval_shuffled_keys"]["final"]["ppl"])
        vals["router"].append(s["eval_router"]["final"]["ppl"])
        vals["oracle"].append(s["eval_oracle"]["final"]["ppl"])
    x = np.arange(len(keys))
    means = [np.mean(vals[k]) for k in keys]
    ax.bar(x, means, color=["tab:red", "tab:orange", "tab:brown", "tab:blue", "tab:green"])
    for i, k in enumerate(keys):
        for j, v in enumerate(vals[k]):
            ax.text(i + (j - 1) * 0.22, max(v, 1.0) * 1.25, f"{v:.1f}" if v < 100 else f"{v:.0f}",
                    ha="center", fontsize=6, rotation=90)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("freeze_1400 PPL (log)")
    ax.set_title(f"Exp4 {scale}: controls (per-seed values)")
    ax.grid(True, axis="y", alpha=0.25)


def main():
    fig, axes = plt.subplots(len(SCALES), 3, figsize=(16, 9.5))
    for r, scale in enumerate(SCALES):
        d = load(scale)
        axs = axes[r]
        if d is None:
            for a in axs:
                a.text(0.5, 0.5, f"{scale}: results missing", ha="center")
            continue
        plot_scale(scale, d, axs)
    plt.tight_layout()
    out = os.path.join(RES, "plots_exp4.png")
    plt.savefig(out, dpi=130)
    print("saved", out)


if __name__ == "__main__":
    main()
