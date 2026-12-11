"""Training log and loss-curve persistence utilities for PyKEEN KGE (M8).

Generates `results/kge_training_log.csv` and `results/kge_loss_curves.json` from
`train_and_score_seed()` summaries and PyKEEN training loss sequences.
"""

from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path
from typing import Any, Mapping, Sequence


LOG_FIELDNAMES: tuple[str, ...] = (
    "seed",
    "model",
    "embedding_dim",
    "epochs_run",
    "final_loss",
    "covered_diseases",
    "total_diseases",
    "disease_coverage_pct",
    "covered_drugs",
    "total_drugs",
    "drug_coverage_pct",
    "rows_written",
    "out_jsonl",
)


def _pct(part: int, total: int) -> float:
    return round((100.0 * part / total), 2) if total > 0 else 0.0


def build_kge_log_row(
    seed_summary: Mapping[str, Any],
    losses: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Normalize a `train_and_score_seed()` summary + optional loss list into a CSV row."""
    loss_vals = [float(x) for x in (losses or ())]
    cov_dis = int(seed_summary.get("covered_diseases", 0))
    tot_dis = int(seed_summary.get("total_diseases", 0))
    cov_drg = int(seed_summary.get("covered_drugs", 0))
    tot_drg = int(seed_summary.get("total_drugs", 0))

    return {
        "seed": int(seed_summary["seed"]),
        "model": str(seed_summary["model"]),
        "embedding_dim": int(seed_summary["embedding_dim"]),
        "epochs_run": len(loss_vals) if loss_vals else int(seed_summary.get("epochs_run", 0)),
        "final_loss": round(loss_vals[-1], 6) if loss_vals else "",
        "covered_diseases": cov_dis,
        "total_diseases": tot_dis,
        "disease_coverage_pct": _pct(cov_dis, tot_dis),
        "covered_drugs": cov_drg,
        "total_drugs": tot_drg,
        "drug_coverage_pct": _pct(cov_drg, tot_drg),
        "rows_written": int(seed_summary.get("rows_written", 0)),
        "out_jsonl": str(seed_summary.get("out_jsonl", "")),
    }


def write_kge_training_log(
    rows: Sequence[Mapping[str, Any]],
    out_csv: Path = Path("results/kge_training_log.csv"),
) -> None:
    """Write per-seed KGE coverage and loss metadata to `results/kge_training_log.csv`."""
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(LOG_FIELDNAMES))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in LOG_FIELDNAMES})


def write_kge_loss_curves(
    losses_by_seed: Mapping[int, Sequence[float]],
    out_json: Path = Path("results/kge_loss_curves.json"),
) -> None:
    """Persist per-epoch training losses per seed as JSON for reproducibility."""
    out_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        str(seed): [round(float(val), 6) for val in seq]
        for seed, seq in sorted(losses_by_seed.items())
    }
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def summarize_seed_spread(values: Sequence[float]) -> dict[str, float]:
    """Compute mean, sample std, min, and max across multiple KGE seeds."""
    if not values:
        raise ValueError("values must contain at least one seed metric.")
    nums = [float(v) for v in values]
    std = statistics.stdev(nums) if len(nums) > 1 else 0.0
    return {
        "n_seeds": float(len(nums)),
        "mean": round(statistics.mean(nums), 6),
        "std": round(std, 6),
        "min": round(min(nums), 6),
        "max": round(max(nums), 6),
    }
