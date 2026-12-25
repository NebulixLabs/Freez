"""Exp5 RAG vs Freeze comparison plots: reads rag_compare_results.json -> plots_rag_compare.png."""
import json
import sys


def make_plots(results_path, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    with open(results_path, encoding="utf-8") as f:
        R = json.load(f)

    order = ["base", "freeze_always", "freeze_router", "rag_prompt_top1", "rag_prompt_top4",
             "rag_blend_top1", "rag_blend_top4", "rag_copy_top1"]
    short = {"base": "base", "freeze_always": "freeze\nalways", "freeze_router": "freeze\nrouter",
             "rag_prompt_top1": "RAG prompt\ntop1", "rag_prompt_top4": "RAG prompt\ntop4",
             "rag_blend_top1": "RAG blend\ntop1", "rag_blend_top4": "RAG blend\ntop4",
             "rag_copy_top1": "RAG copy\ntop1"}
    colors = {"base": "#7f7f7f", "freeze_always": "#17becf", "freeze_router": "#1f77b4",
              "rag_prompt_top1": "#ff9896", "rag_prompt_top4": "#d62728",
              "rag_blend_top1": "#98df8a", "rag_blend_top4": "#2ca02c", "rag_copy_top1": "#8c564b"}
    splits = ["test_mem", "test_gen"]
    spl_col = {"test_mem": "#1f77b4", "test_gen": "#ff7f0e"}

    fig, axes = plt.subplots(2, 3, figsize=(19, 10.5))

    # accuracy
    ax = axes[0, 0]
    x = np.arange(len(order))
    w = 0.38
    for j, s in enumerate(splits):
        vals = [R["splits"][s]["methods"][m]["acc"] for m in order]
        ax.bar(x + (j - 0.5) * w, vals, w, label=s, color=spl_col[s])
        for xi, v in zip(x + (j - 0.5) * w, vals):
            ax.text(xi, v + 0.01, f"{v:.2f}", ha="center", fontsize=6.5)
    ax.set_xticks(x)
    ax.set_xticklabels([short[m] for m in order], fontsize=7.5)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("next-token accuracy")
    ax.set_title("Accuracy (same queries; 64-token context)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)

    # PPL (skip copy)
    ax = axes[0, 1]
    porder = [m for m in order if R["splits"]["test_mem"]["methods"][m]["ppl"] is not None]
    x = np.arange(len(porder))
    for j, s in enumerate(splits):
        vals = [R["splits"][s]["methods"][m]["ppl"] for m in porder]
        ax.bar(x + (j - 0.5) * w, vals, w, label=s, color=spl_col[s])
        for xi, v in zip(x + (j - 0.5) * w, vals):
            ax.text(xi, v * 1.02, f"{v:.1f}", ha="center", fontsize=6.5)
    ax.set_xticks(x)
    ax.set_xticklabels([short[m] for m in porder], fontsize=7.5)
    ax.set_yscale("log")
    ax.set_ylabel("PPL (log, capped exp(20))")
    ax.set_title("PPL by split (rag_copy_top1 accuracy-only omitted)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)

    # single-query latency
    ax = axes[0, 2]
    lat = R["latency"]["single_query"]
    lorder = [m for m in order if m in lat]
    vals = [lat[m]["median_ms"] for m in lorder]
    y = np.arange(len(lorder))
    ax.barh(y, vals, color=[colors[m] for m in lorder])
    ax.set_xscale("log")
    ax.set_yticks(y)
    ax.set_yticklabels([short[m].replace("\n", " ") for m in lorder], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("median end-to-end latency per query (ms, log)")
    ax.set_title("Single-query serving latency (test_mem queries)")
    for i, v in enumerate(vals):
        ax.text(v * 1.08, i, f"{v:.2f} ms", va="center", fontsize=7.5)
    ax.grid(axis="x", alpha=0.25)

    # batched throughput
    ax = axes[1, 0]
    bt = R["latency"]["batch"]
    border = [m for m in order if m in bt]
    vals = [bt[m]["median_qps"] for m in border]
    y = np.arange(len(border))
    ax.barh(y, vals, color=[colors[m] for m in border])
    ax.set_xscale("log")
    ax.set_yticks(y)
    ax.set_yticklabels([short[m].replace("\n", " ") for m in border], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel(f"queries / s (batch {R['latency']['protocol']['batch']}, log)")
    ax.set_title("Batched throughput")
    for i, v in enumerate(vals):
        ax.text(v * 1.05, i, f"{v:,.0f} q/s", va="center", fontsize=7.5)
    ax.grid(axis="x", alpha=0.25)

    # storage
    ax = axes[1, 1]
    rag = R["index"]["rag"]
    frz = R["index"]["freeze"]
    items = [
        ("RAG raw tokens", rag["raw_corpus_bytes"], "#8c564b"),
        ("RAG TF-IDF index", rag["csc_index_bytes"], "#c49c94"),
        ("Freeze codes (uint8)", frz["code_store_bytes"], "#1f77b4"),
        ("Freeze codebook", frz["codebook_bytes"], "#aec7e8"),
        ("Freeze slices+router", frz["slices_bytes"] + frz["router_file_bytes"], "#17becf"),
    ]
    xx = np.arange(len(items))
    ax.bar(xx, [it[1] for it in items], color=[it[2] for it in items])
    ax.set_yscale("log")
    ax.set_xticks(xx)
    ax.set_xticklabels([it[0] for it in items], rotation=18, fontsize=7.5, ha="right")
    ax.set_ylabel("bytes (log)")
    ax.set_title(f"Stored memory: RAG total {rag['total_bytes']/1e6:.0f} MB vs Freeze index {frz['total_index_bytes']/1e6:.1f} MB")
    for i, it in enumerate(items):
        ax.text(i, it[1] * 1.15, f"{it[1]/1e6:.2f} MB" if it[1] >= 1e5 else f"{it[1]/1e3:.1f} KB",
                ha="center", fontsize=7)
    ax.grid(axis="y", alpha=0.25)

    # paired bootstrap NLL gains
    ax = axes[1, 2]
    ckeys = [("freeze_router_vs_base", "freeze - base"),
             ("rag_prompt_top4_vs_base", "RAG prompt4 - base"),
             ("freeze_router_vs_rag_prompt_top4", "freeze - RAG prompt4"),
             ("freeze_router_vs_rag_blend_top4", "freeze - RAG blend4")]
    ypos = np.arange(len(ckeys))
    for j, s in enumerate(splits):
        means, lo, hi = [], [], []
        for k, _ in ckeys:
            b = R["splits"][s]["bootstrap"].get(k)
            if b is None or b.get("nll_gain_a_minus_b") is None:
                means.append(np.nan); lo.append(np.nan); hi.append(np.nan)
            else:
                v = b["nll_gain_a_minus_b"]
                means.append(v["nll_gain_a_minus_b"])
                lo.append(v["ci95"][0]); hi.append(v["ci95"][1])
        means, lo, hi = np.array(means), np.array(lo), np.array(hi)
        err = np.vstack([means - lo, hi - means])
        ax.errorbar(means, ypos + (j - 0.5) * 0.2 + 0.1, xerr=err, fmt="o", capsize=3,
                    color=spl_col[s], label=s, ms=4)
    ax.axvline(0.0, color="k", lw=1)
    ax.set_yticks(ypos + 0.1)
    ax.set_yticklabels([lab for _, lab in ckeys], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("paired NLL gain a-b (nats/token, + = second method better; 95% CI)")
    ax.set_title("Paired accuracy contrasts (per-query bootstrap)")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(fontsize=8)

    fig.suptitle(f"Open Anthracite Exp5 - Basic RAG vs Freeze (profile={R['profile']}, "
                 f"base model 998,880 params, best router={R['base_model']['router_best']}) | benchmark checks: {R['verdict']}",
                 fontsize=13)
    fig.tight_layout(rect=[0, 0.01, 1, 0.97])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("usage: python exp5_rag_plots.py rag_compare_results.json out.png")
        sys.exit(2)
    make_plots(sys.argv[1], sys.argv[2])
    print("wrote", sys.argv[2])
