"""Diagnostics plots for the KGE runs (task X7).  CPU only; it reads files that every run already wrote.

    python -m polarity.experiments.diagnostics_report                     # results/<release>/neg_sampling_grid -> results/<release>/diagnostics

Every run keeps a ``diagnostics.json`` (the model is not kept), a ``history.csv`` (loss per stream per epoch) and a ``result.json``.
This script reads them, writes one table row per run (``summary.csv``) and four figures:

* ``x7_loss_streams.png``    the three training losses (background, indication, contraindication) per epoch, for the two cells the decision gate compared
* ``x7_norm_vs_degree.png``  mean embedding norm of drugs against how many training edges they have (does the model mostly learn "popular drug")
* ``x7_score_vs_contra.png`` does a drug's score follow how many contraindications it has in training (only defined where test drugs were seen in training)
* ``x7_polarity_drift.png``  how far apart the indication and contraindication relations end up, against how alike their scores are

The two cells compared are read from ``decision_gate.json`` (the baseline and the candidate it chose), so the figures follow the gate.
Nothing here is tuned on results; it only draws what the runs recorded.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

from polarity import reporting as RP
from polarity.core import paths

STAGE = re.compile(r"^(?P<kind>stage1|stage2|proposed)(?:_(?P<split>.+))?$")
RUN = re.compile(r"^(?P<cell>.+)_s(?P<seed>\d+)$")
MAIN_SPLIT = "cold_drug_tanimoto"
REFERENCE = "uniform_joint"  # the old standard (indication positives against random negatives plus contraindications), in stage 1
COLORS = {"reference": "#7f8c8d", "baseline": "#1b6ca8", "candidate": "#d35400", "other": "#cfd4d8"}


def find_runs(grid: Path) -> list[dict[str, Any]]:
    """One record per run folder that has a diagnostics.json: its stage, split, cell, seed and the three files' contents."""
    runs = []
    for stage in sorted(p for p in grid.iterdir() if p.is_dir()):
        m = STAGE.match(stage.name)
        if not m:
            continue
        for d in sorted(p for p in stage.iterdir() if p.is_dir() and (p / "diagnostics.json").exists()):
            r = RUN.match(d.name)
            if not r:
                continue
            res = json.loads((d / "result.json").read_text(encoding="utf-8")) if (d / "result.json").exists() else {}
            runs.append({"kind": m["kind"], "split": m["split"] or MAIN_SPLIT, "cell": r["cell"], "seed": int(r["seed"]), "dir": d,
                         "diag": json.loads((d / "diagnostics.json").read_text(encoding="utf-8")),
                         "epochs_run": res.get("epochs_run"), "best_epoch": (res.get("best") or {}).get("epoch")})
    return runs


def summary_rows(runs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for r in runs:
        nd, sc, dr = r["diag"]["norm_vs_degree"], r["diag"]["score_vs_contra_count"], r["diag"]["polarity_drift"]
        out.append({"stage": r["kind"], "split": r["split"], "cell": r["cell"], "seed": r["seed"], "epochs_run": r["epochs_run"], "best_epoch": r["best_epoch"],
                    "norm_degree_spearman_all": nd.get("spearman_all"), "norm_degree_spearman_drugs": nd.get("spearman_drugs"),
                    "score_contra_spearman": sc.get("mean_spearman"), "score_contra_n_diseases": sc.get("n_diseases"),
                    "relation_angle": dr.get("relation_angle"), "head_correlation": dr.get("head_correlation")})
    return out


def gate_cells(release_results: Path) -> tuple[str, str]:
    """The baseline and candidate cells the decision gate compared (fallback: the cells it chose on the pilot)."""
    f = release_results / "decision_gate.json"
    if f.exists():
        g = json.loads(f.read_text(encoding="utf-8"))
        if g.get("baseline_cell") and g.get("candidate_cell"):
            return g["baseline_cell"], g["candidate_cell"]
    return "contra_global_static_a0.50", "proposed_a0.25_lc0.5"


def _pick(runs: Sequence[Mapping[str, Any]], cell: str, split: str = MAIN_SPLIT) -> list[Mapping[str, Any]]:
    """The runs of one cell on one split. Stage 1 ran every cell once; the cells that went on are drawn from their stage-2 / proposed runs
    (the ones the decision gate used), so only the reference cell, which exists nowhere else, is taken from stage 1."""
    return [r for r in runs if r["cell"] == cell and r["split"] == split and (r["kind"] != "stage1" or cell == REFERENCE)]


def _role(r: Mapping[str, Any], baseline: str, candidate: str) -> str:
    if r["kind"] == "stage1":
        return "reference" if r["cell"] == REFERENCE else "other"
    return "baseline" if r["cell"] == baseline else "candidate" if r["cell"] == candidate else "other"


def _history(run: Mapping[str, Any]) -> list[dict[str, Any]]:
    return RP.read_csv(Path(run["dir"]) / "history.csv")


def plot_loss_streams(runs: Sequence[Mapping[str, Any]], baseline: str, candidate: str, path: Path) -> None:
    plt = RP._plt()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    streams = {"L_BG": "#7f8c8d", "L_IND": "#1b6ca8", "L_CONTRA": "#c0392b"}
    for ax, cell, title in zip(axes, (baseline, candidate), ("baseline", "candidate")):
        for r in _pick(runs, cell):
            h = _history(r)
            for k, c in streams.items():
                ax.plot([x["epoch"] for x in h], [x.get(k) for x in h], c=c, lw=1, alpha=0.6)
        ax.set_title(f"{title}: {cell}", fontsize=9)
        ax.set_xlabel("epoch")
    axes[0].set_ylabel("training loss (one line per seed)")
    axes[1].legend(handles=[plt.Line2D([], [], c=c, label=k) for k, c in streams.items()], fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_norm_vs_degree(runs: Sequence[Mapping[str, Any]], baseline: str, candidate: str, path: Path) -> None:
    plt = RP._plt()
    fig, ax = plt.subplots(figsize=(6, 4))
    for cell, color, label in ((REFERENCE, COLORS["reference"], "reference"), (baseline, COLORS["baseline"], "baseline"), (candidate, COLORS["candidate"], "candidate")):
        picked = _pick(runs, cell)
        for i, r in enumerate(picked):
            bins = r["diag"]["norm_vs_degree"]["bins_drugs"]
            ax.plot([(b["degree_min"] + b["degree_max"]) / 2 for b in bins], [b["mean_norm"] for b in bins], c=color, lw=1, alpha=0.7,
                    label=f"{label}: {cell}" if i == 0 else None)
    ax.set_xscale("log")
    ax.set_xlabel("training degree of the drug (edges in the training graph)")
    ax.set_ylabel("mean embedding norm of drugs")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_score_vs_contra(runs: Sequence[Mapping[str, Any]], path: Path) -> None:
    plt = RP._plt()
    rows = [r for r in runs if r["diag"]["score_vs_contra_count"].get("mean_spearman") is not None]
    cells = sorted({r["cell"] for r in rows})
    fig, ax = plt.subplots(figsize=(6, 0.4 * max(3, len(cells)) + 1.2))
    for r in rows:
        ax.scatter(r["diag"]["score_vs_contra_count"]["mean_spearman"], cells.index(r["cell"]), c="#1b6ca8", s=22, zorder=3)
    ax.axvline(0, c="#888", lw=1)
    ax.set_yticks(range(len(cells)), cells, fontsize=8)
    ax.set_xlabel("Spearman: drug score vs its training contraindication count")
    ax.set_title(f"warm split, {len(rows)} runs\n(cold splits: held-out drugs have no training contraindications)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_polarity_drift(runs: Sequence[Mapping[str, Any]], baseline: str, candidate: str, path: Path) -> None:
    plt = RP._plt()
    fig, ax = plt.subplots(figsize=(5.6, 4))
    for r in (r for r in runs if r["split"] == MAIN_SPLIT):
        d = r["diag"]["polarity_drift"]
        if d.get("head_correlation") is None:
            continue
        role = _role(r, baseline, candidate)
        ax.scatter(d["relation_angle"], d["head_correlation"], c=COLORS[role], s=26 if role != "other" else 16, zorder=3 if role != "other" else 2)
    ax.legend(handles=[plt.Line2D([], [], marker="o", ls="", c=COLORS[k], label=v) for k, v in
                       (("reference", REFERENCE), ("baseline", baseline), ("candidate", candidate), ("other", "other cells"))], fontsize=8)
    ax.set_xlabel("distance between the two relations (radians)")
    ax.set_ylabel("correlation of the two heads' scores")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def build(release_results: Path, out: Path) -> list[str]:
    runs = find_runs(release_results / "neg_sampling_grid")
    if not runs:
        raise SystemExit(f"no run with a diagnostics.json under {release_results / 'neg_sampling_grid'}")
    baseline, candidate = gate_cells(release_results)
    out.mkdir(parents=True, exist_ok=True)
    rows = summary_rows(runs)
    with (out / "summary.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    plot_loss_streams(runs, baseline, candidate, out / "x7_loss_streams.png")
    plot_norm_vs_degree(runs, baseline, candidate, out / "x7_norm_vs_degree.png")
    plot_score_vs_contra(runs, out / "x7_score_vs_contra.png")
    plot_polarity_drift(runs, baseline, candidate, out / "x7_polarity_drift.png")
    return ["summary.csv", "x7_loss_streams.png", "x7_norm_vs_degree.png", "x7_score_vs_contra.png", "x7_polarity_drift.png"]


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--release", default=None, help="release folder under results/ (default: the current one)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    results = paths.results_dir(a.release) if a.release else paths.results_dir()
    made = build(results, Path(a.out) if a.out else results / "diagnostics")
    print("wrote:", ", ".join(made))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
