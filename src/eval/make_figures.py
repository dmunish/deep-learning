"""M16 figures and the DEC-015 with/without table, from results/*.csv|json only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import polars as pl

from src.config import add_config_arg, get_config, load_config

LABEL: dict[str, str] = {
    "degree_prior": "Degree prior",
    "network_proximity": "Network proximity",
    "pathcount_2hop": "Path count",
    "kge_blind_s42": "KGE blind",
    "kge_undirected_s42": "KGE undirected",
    "kge_typed_s42": "KGE typed",
    "kge_harm_aware_s42": "KGE harm-aware",
    "txgnn_explorer_full_graph": "TxGNN (contaminated)",
}
OFFS: dict[str, tuple[int, int]] = {
    "kge_blind_s42": (8, 12),
    "kge_typed_s42": (-62, -22),
    "kge_undirected_s42": (8, -20),
    "degree_prior": (8, -14),
}
COL: dict[str, str] = {
    "Degree prior": "#888",
    "Network proximity": "#888",
    "Path count": "#888",
    "TxGNN (contaminated)": "#c0392b",
}


def table(path: Path) -> dict[tuple[str, str], tuple[float, float, float]]:
    """Load overall normalized-recovery metrics keyed by ``(model, metric)``."""
    d = pl.read_csv(path).filter(
        (pl.col("breakdown") == "overall") & (pl.col("scope") == "normalized_recovery")
    )
    return {
        (str(r["model"]), str(r["metric"])): (float(r["mean"]), float(r["ci_lo"]), float(r["ci_hi"]))
        for r in d.iter_rows(named=True)
    }


def generate_figures(
    results_dir: Path = Path("results"),
    out_dir: Path | None = None,
    *,
    dpi: int | None = None,
    kge_modes: Sequence[str] | None = None,
) -> str:
    """Generate Tier 1 figures and the DEC-015 with/without summary markdown."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11})

    fig_cfg = get_config().figures
    save_dpi = dpi if dpi is not None else fig_cfg.dpi
    modes = kge_modes if kge_modes is not None else fig_cfg.kge_modes
    fig_dir = out_dir or (results_dir / "figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    t = table(results_dir / "eval_all_tier1.csv")
    models = [m for m in LABEL if (m, "hits_at_10") in t]

    def err(m: str, k: str) -> list[list[float]]:
        v, lo, hi = t[(m, k)]
        return [[v - lo], [hi - v]]

    # Fig 1: Hits@10 vs polarity AUROC
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    for m in models:
        x, y = t[(m, "hits_at_10")][0], t[(m, "polarity_auroc")][0]
        c = COL.get(LABEL[m], "#2471a3")
        ax.errorbar(
            x,
            y,
            xerr=err(m, "hits_at_10"),
            yerr=err(m, "polarity_auroc"),
            fmt="o",
            color=c,
            alpha=0.85,
            capsize=2,
        )
        dx, dy = OFFS.get(m, (6, 5))
        ax.annotate(LABEL[m], (x, y), textcoords="offset points", xytext=(dx, dy), fontsize=10)
    ax.axhline(0.5, ls="--", c="k", lw=0.8)
    ax.set_xlabel("Hits@10 (benefit recovery)")
    ax.set_ylabel("Polarity AUROC (benefit vs Tier 1 harm)")
    ax.set_title("Retrieval vs polarity, Tier 1, test split")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_hits_vs_polarity.png", dpi=save_dpi)
    plt.close(fig)

    # Fig 2: Harm@10 and matched-pair accuracy
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, k, ttl in [
        (axs[0], "harm_at_10", "Harm@10 (lower is better)"),
        (axs[1], "matched_pair_acc", "Matched-pair accuracy (chance 0.5)"),
    ]:
        order = sorted(models, key=lambda m: t[(m, k)][0])
        ax.barh(
            [LABEL[m] for m in order],
            [t[(m, k)][0] for m in order],
            xerr=[
                [t[(m, k)][0] - t[(m, k)][1] for m in order],
                [t[(m, k)][2] - t[(m, k)][0] for m in order],
            ],
            color=[COL.get(LABEL[m], "#2471a3") for m in order],
            capsize=2,
        )
        ax.set_title(ttl)
        if k == "matched_pair_acc":
            ax.axvline(0.5, ls="--", c="k", lw=0.8)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_harm_and_matched_acc.png", dpi=save_dpi)
    plt.close(fig)

    # Fig 3: KGE loss curves (dynamic epoch count across available curves)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    max_epochs = 0
    for mode in modes:
        f = results_dir / f"kge/kge_curves_{mode}.json"
        if not f.exists():
            continue
        payload = json.loads(f.read_text(encoding="utf-8"))
        losses = payload.get("42") or next(iter(payload.values()), [])
        if losses:
            max_epochs = max(max_epochs, len(losses))
            ax.plot(range(1, len(losses) + 1), losses, label=mode)
    ax.set_yscale("log")
    ax.set_xlabel("epoch")
    ax.set_ylabel("training loss")
    if max_epochs > 0:
        ax.legend()
    ax.set_title(f"KGE training loss ({max_epochs or 20} epochs, seed 42)")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_kge_loss.png", dpi=save_dpi)
    plt.close(fig)

    # DEC-015 with / without flagged pairs
    no_flagged_csv = results_dir / "eval_all_tier1_no_flagged.csv"
    if not no_flagged_csv.exists():
        return ""
    b = table(no_flagged_csv)
    lines = [
        "# DEC-015 part 2: Tier 1 with vs without flagged pairs",
        "",
        "Flagged = `path_after_mask` in `data/phenotype_path_flags_v1.parquet` "
        "(a drug-phenotype-disease path survives the exact-name mask). "
        "Source: `results/eval_all_tier1.csv` and `results/eval_all_tier1_no_flagged.csv`.",
        "",
        "| model | polarity AUROC (all) | polarity AUROC (no flagged) | matched acc (all) | "
        "matched acc (no flagged) | Harm@10 (all) | Harm@10 (no flagged) |",
        "|---|---|---|---|---|---|---|",
    ]
    for m in models:
        cells = " | ".join(
            f"{x[(m, k)][0]:.3f}"
            for k in ["polarity_auroc", "matched_pair_acc", "harm_at_10"]
            for x in (t, b)
        )
        lines.append(f"| {LABEL[m]} | {cells} |")
    markdown = "\n".join(lines) + "\n"
    (results_dir / "dec015_with_without.md").write_text(markdown, encoding="utf-8")
    return markdown


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    add_config_arg(p)
    p.add_argument("--results-dir", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=None, help="Output directory for PNGs (defaults to <results-dir>/figures).")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    app_cfg = load_config(args.config) if args.config else get_config()
    res_dir = args.results_dir or app_cfg.paths.results_dir
    out_dir = args.out_dir or (res_dir / "figures")
    md = generate_figures(
        results_dir=res_dir,
        out_dir=out_dir,
        dpi=app_cfg.figures.dpi,
        kge_modes=app_cfg.figures.kge_modes,
    )
    if md:
        print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
