"""X12: language models and trained models on the same matched pairs.

The language-model probe scores a slice of 600 matched pairs (``results/<release>/llm_probe/slice.parquet``): balanced
across the four strata of "reachable but invalid" x "rare disease", so it leans towards hard pairs and rare diseases. Every
other matched-pair accuracy in the paper is over all 5,258 cold-drug test pairs. The formula is the same (per disease, the
share of pairs where the helpful drug is scored above the harmful one, ties counting half, then the mean over diseases:
``scoring.per_disease_pair_accuracy`` and ``harness.per_disease_metrics`` agree), but the pairs are not, so the two numbers
cannot be put side by side. This script scores the saved test predictions of the embeddings and the two-tower models, and the
disease-blind rules, on exactly the slice, with the same disease bootstrap as the language-model analysis, next to each
model's accuracy over all test pairs.

Run from the repository root::

    python -m polarity.experiments.llm_vs_models --bench data/releases/1.0 --out results/1.0/llm_vs_models

CPU only, reads the saved ``preds_test.jsonl.gz`` files; the language-model numbers are copied from ``llm_probe/analysis.json``.
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import polars as pl

from polarity.core import paths, provenance
from polarity.eval import shortcut as S
from polarity.eval import stats
from polarity.experiments import drug_level

SPLIT = "cold_drug_tanimoto"
SEEDS = (42, 43, 44)
FAMILIES: dict[str, list[tuple[str, str]]] = {  # name -> (folder under results/, run name before _s<seed>)
    "uniform_joint": [("neg_sampling_grid/stage1", "uniform_joint"), ("neg_sampling_grid_baselines/stage2", "uniform_joint")],
    "contra_a050": [("neg_sampling_grid/stage2", "contra_global_static_a0.50")],
    "proposed": [("neg_sampling_grid/proposed", "proposed_a0.25_lc0.5")],
    "tt_ind_only": [("twotower", f"ind_only_{SPLIT}")],
    "tt_joint_contra": [("twotower", f"joint_contra_{SPLIT}")],
    "tt_decoupled": [("twotower", f"decoupled_{SPLIT}")],
}


def pair_wins(b: np.ndarray, h: np.ndarray) -> np.ndarray:
    """1 where the helpful drug scores above the harmful one, one half on a tie, 0 below; ``nan`` if either score is missing."""
    return np.where(np.isnan(b) | np.isnan(h), np.nan, (b > h) + 0.5 * (b == h))


def per_disease(slice_df: pl.DataFrame, wins: np.ndarray) -> dict[str, float]:
    """Mean win per disease, over the pairs that were scored (``nan`` wins are dropped)."""
    df = pl.DataFrame({"disease_id": slice_df["disease_id"], "w": wins}).filter(pl.col("w").is_not_nan())
    return dict(sorted(df.group_by("disease_id").agg(pl.col("w").mean()).iter_rows()))  # sorted: the bootstrap depends on the order


def model_wins(path: Path, slice_df: pl.DataFrame) -> np.ndarray:
    """Win of each slice pair for the scores in one ``preds_test.jsonl.gz`` (``nan`` where a drug was not scored)."""
    with gzip.open(path, "rb") as f:
        raw = f.read()
    preds = pl.read_ndjson(io.BytesIO(raw)).select("disease_id", "drug_id", "score")
    pairs = slice_df.select("disease_id", "benefit_drug_id", "harm_drug_id").with_row_index("i")
    b = pairs.join(preds.rename({"drug_id": "benefit_drug_id", "score": "b"}), on=["disease_id", "benefit_drug_id"], how="left")
    h = pairs.join(preds.rename({"drug_id": "harm_drug_id", "score": "h"}), on=["disease_id", "harm_drug_id"], how="left")
    j = b.select("i", "b").join(h.select("i", "h"), on="i", how="inner").sort("i")
    bb, hh = j["b"].to_numpy().astype(float), j["h"].to_numpy().astype(float)
    return pair_wins(bb, hh)


def prior_wins(slice_df: pl.DataFrame, value: Mapping[str, float]) -> np.ndarray:
    b = np.array([value.get(d, 0.0) for d in slice_df["benefit_drug_id"].to_list()], dtype=float)
    h = np.array([value.get(d, 0.0) for d in slice_df["harm_drug_id"].to_list()], dtype=float)
    return pair_wins(b, h)


def interval(acc: Mapping[str, float]) -> dict[str, float]:
    mean, lo, hi = stats.bootstrap_ci(acc)
    return {"mean": mean, "lo": lo, "hi": hi, "n_diseases": len(acc)}


def run(bench: Path, results_root: Path, split: str = SPLIT) -> dict:
    slice_df = pl.read_parquet(results_root / "llm_probe" / "slice.parquet")
    matched = pl.read_parquet(bench / "matched_pairs.parquet")
    test = matched.filter((pl.col("split_name") == split) & (pl.col("split_partition") == "test"))
    key = ["disease_id", "benefit_drug_id", "harm_drug_id"]
    if slice_df.select(key).join(test.select(key), on=key, how="anti").height:
        raise SystemExit("the language-model slice has pairs outside the test partition of this split")
    res: dict = {"split": split, "slice_pairs": slice_df.height, "slice_diseases": slice_df["disease_id"].n_unique(),
                 "test_pairs": test.height, "test_diseases": test["disease_id"].n_unique(),
                 "slice_strata": {f"reachable_but_invalid={a}, rare_disease={b}": int(slice_df.filter((pl.col("is_reachable_but_invalid") == a) & (pl.col("is_rare_disease") == b)).height)
                                  for a in (False, True) for b in (False, True)},
                 "test_share": {"reachable_but_invalid": float(test["is_reachable_but_invalid"].mean()), "rare_disease": float(test["is_rare_disease"].mean())},
                 "slice_share": {"reachable_but_invalid": float(slice_df["is_reachable_but_invalid"].mean()), "rare_disease": float(slice_df["is_rare_disease"].mean())},
                 "models": {}, "priors": {}, "llm": {}}
    # trained models
    for fam, sources in FAMILIES.items():
        accs, fulls, seeds = [], [], []
        for folder, cell in sources:
            for seed in SEEDS:
                run_dir = results_root / folder / f"{cell}_s{seed}"
                if not (run_dir / "preds_test.jsonl.gz").exists():
                    continue
                accs.append(per_disease(slice_df, model_wins(run_dir / "preds_test.jsonl.gz", slice_df)))
                fulls.append(json.loads((run_dir / "result.json").read_text(encoding="utf-8"))["metrics"]["test"]["matched_pair_acc"])
                seeds.append(seed)
        if not accs:
            raise SystemExit(f"no saved test predictions for {fam}")
        diseases = sorted(set.intersection(*(set(a) for a in accs)))
        pooled = {d: float(np.mean([a[d] for a in accs])) for d in diseases}  # mean over seeds, then over diseases
        res["models"][fam] = {"seeds": seeds, "slice": interval(pooled), "slice_per_seed": [float(np.mean(list(a.values()))) for a in accs],
                              "full_test": float(np.mean(fulls))}
    # disease-blind rules on the slice and on the whole test partition
    counts = drug_level.target_counts(bench)
    cov = S.covariates_from_bench(bench, split)
    rules = {"degree": {d: v["degree"] for d, v in cov.items()}, "ind_count": {d: v["n_ind"] for d, v in cov.items()},
             "no_targets": {d: float(counts.get(d, 0) == 0) for d in counts}, "few_targets": {d: -float(counts.get(d, 0)) for d in counts}}
    for name, val in rules.items():
        res["priors"][name] = {"slice": interval(per_disease(slice_df, prior_wins(slice_df, val))), "full_test": interval(per_disease(test, prior_wins(test, val)))["mean"]}
    # language models, as analysed in llm_probe/analysis.json
    acc = json.loads((results_root / "llm_probe" / "analysis.json").read_text(encoding="utf-8"))["accuracy"]
    for model, regimes in acc.items():
        if model.endswith(("_t1", "_t2")):
            continue
        res["llm"][model] = {r: v for r, v in regimes.items()}
    return res


def to_markdown(res: dict) -> str:
    def cell(v):
        return f"{v['mean']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}]"

    lines = [f"### Matched-pair accuracy on the language-model slice ({res['slice_pairs']} pairs, {res['slice_diseases']} diseases) and on all {res['test_pairs']} test pairs ({res['test_diseases']} diseases), {res['split']}", "",
             f"The slice is balanced across the four strata of reachable-but-invalid x rare disease: {res['slice_share']['reachable_but_invalid']:.1%} of its pairs are reachable-but-invalid and "
             f"{res['slice_share']['rare_disease']:.1%} are in rare diseases, against {res['test_share']['reachable_but_invalid']:.1%} and {res['test_share']['rare_disease']:.1%} of all test pairs.", "",
             "| scorer | on the slice (95% CI over diseases) | on all test pairs |", "|---|---|---|"]
    for name, d in res["models"].items():
        lines.append(f"| {name} ({len(d['seeds'])} seeds) | {cell(d['slice'])} | {d['full_test']:.3f} |")
    for name, d in res["priors"].items():
        lines.append(f"| prior: {name} | {cell(d['slice'])} | {d['full_test']:.3f} |")
    for model, regimes in res["llm"].items():
        for regime in ("zeroshot", "signed", "name_masked"):
            if regime in regimes:
                lines.append(f"| LLM {model}, {regime} | {cell(regimes[regime])} | not scored |")
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", type=Path, default=paths.release_dir())
    ap.add_argument("--results", type=Path, default=paths.results_dir())
    ap.add_argument("--out", type=Path, default=paths.results_dir() / "llm_vs_models")
    a = ap.parse_args(argv)
    provenance.stamp(a.out, a.bench, command="polarity.experiments.llm_vs_models", split=SPLIT)
    a.out.mkdir(parents=True, exist_ok=True)
    res = run(a.bench, a.results)
    (a.out / "summary.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    md = to_markdown(res)
    (a.out / "table.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
