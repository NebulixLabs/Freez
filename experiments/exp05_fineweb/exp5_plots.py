"""Exp5 plots: reads results.json + train_log.json, writes plots_exp5.png.
Can be run locally or from the eval stage:
    python exp5_plots.py results.json train_log.json plots_exp5.png
"""
import json
import sys


def make_plots(results_path, train_log_path, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    with open(results_path, encoding="utf-8") as f:
        R = json.load(f)
    with open(train_log_path, encoding="utf-8") as f:
        TL = json.load(f)

    rnames = list(R["router"]["specs"].keys())
    fig, axes = plt.subplots(2, 3, figsize=(19, 10.5))

    # training loss + val PPL
    ax = axes[0, 0]
    tr = TL.get("train", [])
    va = TL.get("val", [])
    if tr:
        ax.plot([x["step"] for x in tr], [x["loss"] for x in tr], color="#1f77b4", lw=1.8, label="train batch loss")
    ax.set_xlabel("step")
    ax.set_ylabel("train loss (nats)", color="#1f77b4")
    ax.tick_params(axis="y", labelcolor="#1f77b4")
    ax.grid(alpha=0.25)
    if va:
        ax2 = ax.twinx()
        ax2.plot([x["step"] for x in va], [x["ppl"] for x in va], color="#d62728", marker="o", ms=3, lw=1.5, label="val PPL (calib_gen)")
        ax2.set_ylabel("val PPL (calib_gen)", color="#d62728")
        ax2.tick_params(axis="y", labelcolor="#d62728")
        ax2.set_yscale("log")
    ax.set_title("Base training (20M-token train split)")
    ax.legend(loc="upper right", fontsize=8)

    # per-split PPL
    ax = axes[0, 1]
    order = ["train", "freeze_fit", "calib_mem", "calib_gen", "test_mem", "test_gen"]
    x = np.arange(len(order))
    w = 0.27
    base = [R["splits"][s]["routers"]["base"]["ppl"] for s in order]
    best = [R["splits"][s]["routers"]["best"]["ppl"] for s in order]
    orc = [R["splits"][s]["routers"]["oracle"]["ppl"] for s in order]
    ax.bar(x - w, base, w, label="base", color="#7f7f7f")
    ax.bar(x, best, w, label=f"best router ({R['router']['best']})", color="#1f77b4")
    ax.bar(x + w, orc, w, label="oracle", color="#2ca02c")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(order, rotation=20)
    ax.set_ylabel("PPL (log, capped exp(20))")
    ax.set_title("PPL by split")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)

    # router score AUC for "slice helps" label by split
    ax = axes[0, 2]
    splits_auc = ["test_mem", "test_gen"]
    x = np.arange(len(rnames))
    w = 0.36
    cols = {"test_mem": "#1f77b4", "test_gen": "#ff7f0e"}
    for j, sp in enumerate(splits_auc):
        auc = (R["splits"][sp].get("auc_gain") or {})
        vals = [float(auc.get(r, np.nan)) for r in rnames]
        ax.bar(x + (j - 0.5) * w, vals, w, label=sp, color=cols[sp])
        for xi, v in zip(x + (j - 0.5) * w, vals):
            if not np.isnan(v):
                ax.text(xi, v + 0.01, f"{v:.3f}", ha="center", fontsize=7)
    ax.axhline(0.5, color="k", ls="--", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(rnames, fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_ylabel("AUC for slice-helps label")
    ax.set_title("Router score AUC (held-out splits)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)

    # test_mem routers and controls
    ax = axes[1, 0]
    tm = R["splits"]["test_mem"]
    rows = [("base", tm["routers"]["base"]["ppl"])]
    rows += [(r, tm["routers"][r]["ppl"]) for r in rnames]
    rows += [
        ("BEST", tm["routers"]["best"]["ppl"]),
        ("random matched", tm["routers"]["random_matched"]["ppl"]),
        ("global routed", tm["controls"]["global_adapter_routed"]["ppl"]),
        ("global always", tm["controls"]["global_adapter_always"]["ppl"]),
        ("wrong cluster", tm["controls"]["wrong_cluster"]["ppl"]),
        ("shuffled keys", tm["controls"]["shuffled_keys"]["ppl"]),
        ("random cluster", tm["controls"]["random_cluster"]["ppl"]),
        ("always adapter", tm["routers"]["always"]["ppl"]),
        ("oracle", tm["routers"]["oracle"]["ppl"]),
    ]
    labels = [r[0] for r in rows]
    vals = [r[1] for r in rows]
    colors = []
    for l in labels:
        if l == "BEST":
            colors.append("#1f77b4")
        elif l == "base":
            colors.append("#7f7f7f")
        elif l == "oracle":
            colors.append("#2ca02c")
        elif l in rnames or l == "always adapter":
            colors.append("#17becf")
        else:
            colors.append("#d62728")
    y = np.arange(len(rows))
    ax.barh(y, vals, color=colors)
    ax.set_xscale("log")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("test_mem PPL (log, capped exp(20))")
    ax.set_title("Final memory test (test_mem)")
    for i, v in enumerate(vals):
        ax.text(v * 1.06, i, f"{v:.2f}" if v < 1e4 else f"{v:.2e}", va="center", fontsize=7.5)
    ax.grid(axis="x", alpha=0.25)

    # route rate + active slices on splits
    ax = axes[1, 1]
    splits_all = ["train", "freeze_fit", "calib_mem", "calib_gen", "test_mem", "test_gen"]
    rr = [R["splits"][s]["routers"]["best"]["route_rate"] for s in splits_all]
    nd = [R["splits"][s]["routers"]["best"]["n_defrozen"] for s in splits_all]
    xx = np.arange(len(splits_all))
    ax.bar(xx - 0.2, rr, 0.4, color="#1f77b4", label="route rate")
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("route rate", color="#1f77b4")
    ax.set_xticks(xx)
    ax.set_xticklabels(splits_all, rotation=20)
    ax.grid(axis="y", alpha=0.25)
    axb = ax.twinx()
    axb.bar(xx + 0.2, nd, 0.4, color="#ff7f0e", label="distinct defrozen slices")
    axb.set_ylabel("distinct defrozen slices", color="#ff7f0e")
    axb.set_ylim(0, R["n_experts"] * 1.1)
    ax.set_title("Router selectivity & active slices (best router)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = axb.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper right")

    # bootstrap NLL gain (test_mem / test_gen)
    ax = axes[1, 2]
    keys = [("best_vs_base", "best - base"), ("best_vs_entropy", "best - entropy"),
            ("best_vs_always", "best - always"), ("best_vs_random", "best - random"),
            ("best_vs_global", "best - global"), ("always_vs_base", "always - base"),
            ("oracle_vs_base", "oracle - base")]
    ypos = np.arange(len(keys))
    for j, (sp, col) in enumerate([("test_mem", "#1f77b4"), ("test_gen", "#ff7f0e")]):
        means = [R["splits"][sp]["bootstrap"][k]["mean_nll_gain"] for k, _ in keys]
        cis = [R["splits"][sp]["bootstrap"][k]["ci95"] for k, _ in keys]
        err = [[m - c[0] for m, c in zip(means, cis)], [c[1] - m for m, c in zip(means, cis)]]
        ax.errorbar(means, ypos + (j - 0.5) * 0.18 + 0.09, xerr=err, fmt="o", capsize=3, color=col,
                    label=sp, ms=4)
    ax.axvline(0.0, color="k", lw=1)
    ax.set_yticks(ypos + 0.09)
    ax.set_yticklabels([lab for _, lab in keys], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("mean paired NLL gain (nats/token, 95% window-bootstrap CI)")
    ax.set_title("Paired NLL gains (positive = method better)")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(fontsize=8)

    fig.suptitle(
        f"Open Anthracite Exp5 - Anthracite v2 (998,880 base params, {R['n_experts']} expert slices, "
        f"profile={R['profile']})  |  verdict: {R['verdict']}",
        fontsize=13)
    fig.tight_layout(rect=[0, 0.01, 1, 0.97])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("usage: python exp5_plots.py results.json train_log.json out.png")
        sys.exit(2)
    make_plots(sys.argv[1], sys.argv[2], sys.argv[3])
    print("wrote", sys.argv[3])
