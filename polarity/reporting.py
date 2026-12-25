"""Tables and camera-ready figures from locked CSV/JSON results (M4.1).

All figure inputs are produced by pure ``*_data`` functions (tested without matplotlib); the
``plot_*`` functions only draw. Run ``python -m polarity.reporting --results results --out results/pilot/figures``.

Figures: (1) Hits@10 vs polarity-AUROC Pareto front, (2) negative-sampling heatmap (alpha x strategy,
global vs ``L_IND``-only), (3) per-relation loss curves + contra-count diagnostic, (4) LLM masked vs
unmasked paired forest plot, (5) degree-stratified AUROC diagnostic.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from polarity.core import paths
from polarity.models.kge.grid import pareto_front


def read_csv(path: Path | str) -> list[dict[str, Any]]:
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    for r in rows:
        for k, v in list(r.items()):
            if v in ("", None):
                r[k] = None
                continue
            try:
                r[k] = float(v)
            except ValueError:
                pass
    return rows


# ----------------------------------------------------------------------------- data prep


def pareto_data(rows: Sequence[Mapping[str, Any]], metric_x: str = "hits_at_10", metric_y: str = "polarity_auroc") -> dict[str, Any]:
    pts = [r for r in rows if r.get(metric_x) is not None and r.get(metric_y) is not None]
    front = {r["cell"] for r in pareto_front(pts, metric_x, metric_y)}
    return {"points": [{"cell": r["cell"], "x": r[metric_x], "y": r[metric_y], "front": r["cell"] in front} for r in pts],
            "x": metric_x, "y": metric_y}


def heatmap_data(rows: Sequence[Mapping[str, Any]], metric: str = "polarity_auroc") -> dict[str, Any]:
    """Cells keyed ``(strategy/scope row, alpha column)``; scope is ``global`` (joint) or ``L_IND-only`` (decoupled)."""
    cells: dict[tuple[str, float], list[float]] = {}
    for r in rows:
        if r.get(metric) is None or r["strategy"] == "uniform":
            continue
        scope = "global" if r["stream_mode"] == "joint" else "L_IND-only"
        row = f"{r['strategy']} / {scope}" + (f" / {r['resample']}" if r["strategy"] == "contra" else "")
        cells.setdefault((row, float(r["alpha"])), []).append(float(r[metric]))
    labels = sorted({k[0] for k in cells})
    alphas = sorted({k[1] for k in cells})
    grid = [[(sum(cells[(l, a)]) / len(cells[(l, a)])) if (l, a) in cells else None for a in alphas] for l in labels]
    return {"rows": labels, "alphas": alphas, "values": grid, "metric": metric}


def forest_data(analysis: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Paired differences (a - b) with CIs, one row per model/comparison, masked-vs-unmasked first."""
    out = []
    for model, comps in analysis.get("paired", {}).items():
        for c in comps:
            out.append({"model": model, "label": f"{c['a']} - {c['b']}", "diff": c["diff"], "lo": c["lo"], "hi": c["hi"],
                        "p_bh": c.get("p_bh"), "masked": "name_masked" in (c["a"], c["b"])})
    return sorted(out, key=lambda r: (not r["masked"], r["model"], r["label"]))


def main_table_rows(grid_rows: Sequence[Mapping[str, Any]], seed_summary: Sequence[Mapping[str, Any]] = ()) -> list[dict[str, Any]]:
    """One row per cell for the paper's main table; seed mean+/-SD when several seeds exist."""
    by_cell = {r["cell"]: r for r in seed_summary}
    rows = []
    for r in grid_rows:
        if r["cell"] in {x["cell"] for x in rows}:
            continue
        s = by_cell.get(r["cell"], {})
        rows.append({"cell": r["cell"], "model": r.get("model"), "hits_at_10": s.get("hits_at_10_mean", r.get("hits_at_10")),
                     "hits_sd": s.get("hits_at_10_sd"), "polarity_auroc": s.get("polarity_auroc_mean", r.get("polarity_auroc")),
                     "auroc_sd": s.get("polarity_auroc_sd"), "n_seeds": s.get("n_seeds", 1)})
    return sorted(rows, key=lambda r: -(r["hits_at_10"] or 0) - (r["polarity_auroc"] or 0))


def to_markdown(rows: Sequence[Mapping[str, Any]]) -> str:
    if not rows:
        return ""
    cols = list(rows[0])
    fmt = lambda v: "" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))  # noqa: E731
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] +
                     ["| " + " | ".join(fmt(r[c]) for c in cols) + " |" for r in rows]) + "\n"


# ----------------------------------------------------------------------------- drawing


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def plot_pareto(data: Mapping[str, Any], path: Path) -> None:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for p in data["points"]:
        ax.scatter(p["x"], p["y"], c="#1b6ca8" if p["front"] else "#b0b7bd", s=30 if p["front"] else 18, zorder=3 if p["front"] else 2)
    f = sorted((p for p in data["points"] if p["front"]), key=lambda p: p["x"])
    ax.plot([p["x"] for p in f], [p["y"] for p in f], c="#1b6ca8", lw=1, zorder=1)
    ax.axhline(0.5, c="#888", ls=":", lw=1)
    ax.set_xlabel("Hits@10 (validation-selected, test)")
    ax.set_ylabel("Polarity AUROC")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_heatmap(data: Mapping[str, Any], path: Path) -> None:
    import numpy as np

    plt = _plt()
    vals = np.array([[np.nan if v is None else v for v in row] for row in data["values"]], dtype=float)
    fig, ax = plt.subplots(figsize=(1.2 * max(3, len(data["alphas"])) + 3, 0.45 * max(3, len(data["rows"])) + 1.5))
    im = ax.imshow(vals, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(data["alphas"])), [f"{a:g}" for a in data["alphas"]])
    ax.set_yticks(range(len(data["rows"])), data["rows"])
    ax.set_xlabel("hard-negative fraction alpha")
    fig.colorbar(im, ax=ax, label=data["metric"])
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_loss_curves(curves: Mapping[str, Sequence[float]], path: Path) -> None:
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for k in ("L_BG", "L_IND", "L_CONTRA"):
        axes[0].plot(curves["epoch"], curves[k], label=k)
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss")
    axes[0].legend()
    for k in ("gn_BG", "gn_IND", "gn_CONTRA"):
        axes[1].plot(curves["epoch"], curves[k], label=k)
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("entity-embedding gradient norm")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_forest(rows: Sequence[Mapping[str, Any]], path: Path) -> None:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6, 0.32 * max(4, len(rows)) + 1))
    for i, r in enumerate(rows):
        ax.errorbar(r["diff"], i, xerr=[[r["diff"] - r["lo"]], [r["hi"] - r["diff"]]], fmt="o",
                    c="#c0392b" if r["masked"] else "#1b6ca8", capsize=2)
    ax.axvline(0, c="#888", lw=1)
    ax.set_yticks(range(len(rows)), [f"{r['model']}: {r['label']}" for r in rows])
    ax.set_xlabel("difference in matched-pair accuracy (95% CI)")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_degree_diagnostic(rows: Sequence[Mapping[str, Any]], path: Path) -> None:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6, 3.6))
    names = [r["model"] for r in rows]
    x = range(len(names))
    ax.bar([i - 0.2 for i in x], [r["unmatched_auroc"] or 0 for r in rows], 0.4, label="unmatched")
    ax.bar([i + 0.2 for i in x], [r["degree_stratified_auroc"] or 0 for r in rows], 0.4, label="within degree strata")
    ax.axhline(0.5, c="#888", ls=":")
    ax.set_xticks(list(x), names, rotation=30, ha="right")
    ax.set_ylabel("polarity AUROC")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def mechanism_series(table: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, list[float]]]:
    """``{panel: {arm: [value per rho]}}`` for overall / degree-matched / oracle-matched polarity; ``rho`` under ``_rho``."""
    rhos = sorted({float(r["rho"]) for r in table})
    panels = {"overall": "polarity_auroc", "degree-matched": "degree_matched_polarity_auroc",
              "oracle-matched": "activity_matched_polarity_auroc"}
    out: dict[str, dict[str, list[float]]] = {"_rho": {"rho": rhos}}
    for name, key in panels.items():
        out[name] = {}
        for arm in sorted({r["arm"] for r in table}):
            by = {float(r["rho"]): r[key] for r in table if r["arm"] == arm}
            out[name][arm] = [by.get(x, float("nan")) if by.get(x) is not None else float("nan") for x in rhos]
    return out


def plot_mechanism(series: Mapping[str, Mapping[str, Sequence[float]]], path: Path) -> None:
    plt = _plt()
    rho = series["_rho"]["rho"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), sharey=True)
    for ax, panel in zip(axes, ("overall", "degree-matched", "oracle-matched")):
        for arm, ys in series[panel].items():
            ax.plot(rho, ys, marker="o", label=arm.replace("_", " "))
        ax.axhline(0.5, color="grey", lw=0.8, ls="--")
        ax.set_title(panel + " polarity AUROC")
        ax.set_xlabel("confound strength rho")
    axes[0].set_ylabel("AUROC (0.5 = blind)")
    axes[-1].legend(fontsize=7, loc="best")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def build_all(results: Path, out: Path) -> list[str]:
    """Draw every figure whose input exists; returns the files written (missing inputs are skipped)."""
    out.mkdir(parents=True, exist_ok=True)
    made: list[str] = []
    mech = results / "mechanism" / "synthetic_sweep_v2.json"
    if mech.exists():
        plot_mechanism(mechanism_series(json.loads(mech.read_text(encoding="utf-8"))["table"]), out / "fig0_mechanism.png")
        made.append("fig0_mechanism.png")
    g1 = results / "neg_sampling_grid" / "stage1" / "grid_results.csv"
    if g1.exists():
        rows = read_csv(g1)
        plot_pareto(pareto_data(rows), out / "fig1_pareto.png"); made.append("fig1_pareto.png")
        plot_heatmap(heatmap_data(rows), out / "fig2_neg_sampling_heatmap.png"); made.append("fig2_neg_sampling_heatmap.png")
    hist = next(iter(sorted((results / "neg_sampling_grid").glob("**/history.csv"))), None)
    if hist:
        from polarity.models.kge.diagnostics import loss_curves

        h = read_csv(hist)
        plot_loss_curves(loss_curves(h), out / "fig3_loss_curves.png"); made.append("fig3_loss_curves.png")
    ana = results / "llm_probe" / "analysis.json"
    if ana.exists():
        plot_forest(forest_data(json.loads(ana.read_text(encoding="utf-8"))), out / "fig4_llm_forest.png"); made.append("fig4_llm_forest.png")
    deg = results / "phase1_diagnostics" / "degree_stratified_auroc.csv"
    if deg.exists():
        plot_degree_diagnostic(read_csv(deg), out / "fig5_degree_diagnostic.png"); made.append("fig5_degree_diagnostic.png")
    return made


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default=str(paths.results_dir() / "figures"))
    a = ap.parse_args(argv)
    made = build_all(Path(a.results), Path(a.out))
    print("wrote:", ", ".join(made) or "nothing (no inputs found)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
