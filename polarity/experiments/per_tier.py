"""X14: does the answer depend on what kind of harm the pair is about?

A "harmful" drug in the benchmark comes from one of four kinds of label (the harm tier): a contraindication that rules the
drug out for the disease, a softer (relative) contraindication, a drug that was withdrawn from the market, or a drug with a
boxed warning. The last two are drug-level flags attached to a disease through shared targets, so they are the weakest labels.
This script splits the matched pairs of one test partition by the kind of harm and scores every saved model and every
disease-blind rule on each part, with the same per-disease matched-pair accuracy as everywhere else (the share of pairs where
the helpful drug is scored above the harmful one, ties counting half, averaged over diseases), and a bootstrap over diseases.

Run from the repository root::

    python -m polarity.experiments.per_tier --bench data/releases/1.0 --out results/1.0/per_tier

CPU only, reads the saved ``preds_test.jsonl.gz`` files. Seen drugs have one run for each embedding model (single seed).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import polars as pl

from polarity.core import paths, provenance
from polarity.eval import shortcut as S
from polarity.experiments import drug_level
from polarity.experiments import llm_vs_models as L

SPLITS = ("warm", "cold_drug_tanimoto")
TIERS = ("contraindication_abs", "contraindication_rel", "withdrawn", "warning_boxed")
SEEDS = L.SEEDS
KGE_WARM = {"uniform_joint": [("neg_sampling_grid_baselines/stage2_warm", "uniform_joint")],
            "contra_a050": [("neg_sampling_grid/stage2_warm", "contra_global_static_a0.50")],
            "proposed": [("neg_sampling_grid/proposed_warm", "proposed_a0.25_lc0.5")]}


def families(split: str) -> dict[str, list[tuple[str, str]]]:
    """Where the saved test predictions of each model family live, for this split (folder, run name before ``_s<seed>``)."""
    if split == "cold_drug_tanimoto":
        return L.FAMILIES
    kge = {k: v for k, v in KGE_WARM.items()}
    tt = {f"tt_{v}": [("twotower", f"{v}_{split}")] for v in ("ind_only", "joint_contra", "decoupled")}
    return {**kge, **tt}


def seeds_of(split: str, folder: str) -> tuple[int, ...]:
    """The embedding models on seen drugs were run once (seed 42); everything else three times."""
    return (42,) if (split == "warm" and not folder.startswith("twotower")) else SEEDS


def run(bench: Path, results_root: Path, splits: Sequence[str] = SPLITS) -> dict:
    matched = pl.read_parquet(bench / "matched_pairs.parquet")
    counts = drug_level.target_counts(bench)
    res: dict = {"tiers": list(TIERS), "splits": {}}
    for split in splits:
        test = matched.filter((pl.col("split_name") == split) & (pl.col("split_partition") == "test")).sort("pair_id")
        cov = S.covariates_from_bench(bench, split)
        rules = {"degree": {d: v["degree"] for d, v in cov.items()}, "ind_count": {d: v["n_ind"] for d, v in cov.items()},
                 "no_targets": {d: float(counts.get(d, 0) == 0) for d in counts}, "few_targets": {d: -float(counts.get(d, 0)) for d in counts}}
        wins: dict[str, np.ndarray] = {}  # scorer -> win per test pair (mean over seeds for the trained models)
        for fam, sources in families(split).items():
            per_run = []
            for folder, cell in sources:
                for seed in seeds_of(split, folder):
                    f = results_root / folder / f"{cell}_s{seed}" / "preds_test.jsonl.gz"
                    if f.exists():
                        per_run.append(L.model_wins(f, test))
            if per_run:
                wins[fam] = np.mean(per_run, axis=0)  # nan where a drug has no score; the mean keeps nan, those pairs are dropped below
        for name, val in rules.items():
            wins[f"rule_{name}"] = L.prior_wins(test, val)
        out: dict = {}
        for tier in (*TIERS, "all"):
            part = test if tier == "all" else test.filter(pl.col("harm_tier") == tier)
            idx = np.arange(test.height) if tier == "all" else np.flatnonzero((test["harm_tier"] == tier).to_numpy())
            row = {"pairs": int(part.height), "diseases": int(part["disease_id"].n_unique()), "scorers": {}}
            for name, w in wins.items():
                row["scorers"][name] = L.interval(L.per_disease(part, w[idx])) if part.height else None
            out[tier] = row
        res["splits"][split] = out
    return res


def to_markdown(res: dict) -> str:
    lines = []
    for split, rows in res["splits"].items():
        lines += [f"### Matched-pair accuracy by kind of harm ({split}, test partition)", "",
                  "| scorer | " + " | ".join(f"{t} ({rows[t]['pairs']} pairs, {rows[t]['diseases']} diseases)" for t in (*TIERS, "all")) + " |",
                  "|---|" + "---|" * (len(TIERS) + 1)]
        for name in rows["all"]["scorers"]:
            cells = []
            for t in (*TIERS, "all"):
                v = rows[t]["scorers"].get(name)
                cells.append("-" if v is None else f"{v['mean']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}]")
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", type=Path, default=paths.release_dir())
    ap.add_argument("--results", type=Path, default=paths.results_dir())
    ap.add_argument("--out", type=Path, default=paths.results_dir() / "per_tier")
    a = ap.parse_args(argv)
    provenance.stamp(a.out, a.bench, command="polarity.experiments.per_tier", splits=list(SPLITS))
    a.out.mkdir(parents=True, exist_ok=True)
    res = run(a.bench, a.results)
    (a.out / "summary.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    md = to_markdown(res)
    (a.out / "table.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
