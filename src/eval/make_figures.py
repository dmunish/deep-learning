"""M16 figures and the DEC-015 with/without table, from results/*.csv|json only."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11})
import polars as pl

R = Path("results")
LABEL = {
    "degree_prior": "Degree prior", "network_proximity": "Network proximity", "pathcount_2hop": "Path count",
    "kge_blind_s42": "KGE blind", "kge_undirected_s42": "KGE undirected", "kge_typed_s42": "KGE typed",
    "kge_harm_aware_s42": "KGE harm-aware", "txgnn_explorer_full_graph": "TxGNN (contaminated)",
}
OFFS = {"kge_blind_s42": (8, 12), "kge_typed_s42": (-62, -22), "kge_undirected_s42": (8, -20), "degree_prior": (8, -14)}
COL = {"Degree prior": "#888", "Network proximity": "#888", "Path count": "#888", "TxGNN (contaminated)": "#c0392b"}


def table(path: Path) -> dict[tuple[str, str], tuple[float, float, float]]:
    d = pl.read_csv(path).filter((pl.col("breakdown") == "overall") & (pl.col("scope") == "normalized_recovery"))
    return {(r["model"], r["metric"]): (r["mean"], r["ci_lo"], r["ci_hi"]) for r in d.iter_rows(named=True)}


def main() -> None:
    t = table(R / "eval_all_tier1.csv")
    models = [m for m in LABEL if (m, "hits_at_10") in t]

    def err(m, k):
        v, lo, hi = t[(m, k)]
        return [[v - lo], [hi - v]]

    # Fig 1: Hits@10 vs polarity AUROC
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    for m in models:
        x, y = t[(m, "hits_at_10")][0], t[(m, "polarity_auroc")][0]
        c = COL.get(LABEL[m], "#2471a3")
        ax.errorbar(x, y, xerr=err(m, "hits_at_10"), yerr=err(m, "polarity_auroc"), fmt="o", color=c, alpha=.85, capsize=2)
        dx, dy = OFFS.get(m, (6, 5))
        ax.annotate(LABEL[m], (x, y), textcoords="offset points", xytext=(dx, dy), fontsize=10)
    ax.axhline(.5, ls="--", c="k", lw=.8)
    ax.set_xlabel("Hits@10 (benefit recovery)")
    ax.set_ylabel("Polarity AUROC (benefit vs Tier 1 harm)")
    ax.set_title("Retrieval vs polarity, Tier 1, test split")
    fig.tight_layout(); fig.savefig(R / "figures/fig_hits_vs_polarity.png", dpi=200); plt.close(fig)

    # Fig 2: Harm@10 and matched-pair accuracy
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, k, ttl in [(axs[0], "harm_at_10", "Harm@10 (lower is better)"), (axs[1], "matched_pair_acc", "Matched-pair accuracy (chance 0.5)")]:
        order = sorted(models, key=lambda m: t[(m, k)][0])
        ax.barh([LABEL[m] for m in order], [t[(m, k)][0] for m in order],
                xerr=[[t[(m, k)][0] - t[(m, k)][1] for m in order], [t[(m, k)][2] - t[(m, k)][0] for m in order]],
                color=[COL.get(LABEL[m], "#2471a3") for m in order], capsize=2)
        ax.set_title(ttl)
        if k == "matched_pair_acc":
            ax.axvline(.5, ls="--", c="k", lw=.8)
    fig.tight_layout(); fig.savefig(R / "figures/fig_harm_and_matched_acc.png", dpi=200); plt.close(fig)

    # Fig 3: KGE loss curves
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for mode in ["blind", "undirected", "typed", "harm_aware"]:
        f = R / f"kge/kge_curves_{mode}.json"
        if f.exists():
            ax.plot(range(1, 21), json.loads(f.read_text())["42"], label=mode)
    ax.set_yscale("log"); ax.set_xlabel("epoch"); ax.set_ylabel("training loss"); ax.legend()
    ax.set_title("KGE training loss (20 epochs, seed 42)")
    fig.tight_layout(); fig.savefig(R / "figures/fig_kge_loss.png", dpi=200); plt.close(fig)

    # DEC-015 with / without flagged pairs
    a, b = t, table(R / "eval_all_tier1_no_flagged.csv")
    L = ["# DEC-015 part 2: Tier 1 with vs without flagged pairs", "",
         "Flagged = `path_after_mask` in `data/phenotype_path_flags_v1.parquet` (a drug-phenotype-disease path survives the exact-name mask). Source: `results/eval_all_tier1.csv` and `results/eval_all_tier1_no_flagged.csv`.", "",
         "| model | polarity AUROC (all) | polarity AUROC (no flagged) | matched acc (all) | matched acc (no flagged) | Harm@10 (all) | Harm@10 (no flagged) |", "|---|---|---|---|---|---|---|"]
    for m in models:
        L.append(f"| {LABEL[m]} | " + " | ".join(f"{x[(m, k)][0]:.3f}" for k in ["polarity_auroc", "matched_pair_acc", "harm_at_10"] for x in (a, b)) + " |")
    (R / "dec015_with_without.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
