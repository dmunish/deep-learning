"""X11: is a model's cold-drug polarity about the disease, or only about the drug?

The decoupled two-tower reaches polarity AUROC 0.72 to 0.75 on unseen drugs (cold_drug_tanimoto) while its
Hits@10 is near zero. This script asks where that number comes from, using the saved test predictions
(no training, CPU only):

* **drug part / disease part.** Each score is split into the drug's average score over every disease it was
  scored on (the part that does not look at the disease) and the rest. The polarity AUROC of each part says
  how much of the headline is the drug alone.
* **has-target shortcut.** Benefit drugs often have no known target and harm drugs almost never do (harm drugs
  were picked for sharing targets with indicated drugs). A rule that ignores the disease and prefers drugs with
  no or few targets is scored on the same pairs, on the headline metric and on the matched pairs.
* **both drugs have targets.** The same AUROC restricted to rows where the drug has at least one target.

Run from the repository root::

    python -m polarity.experiments.drug_level --bench data/releases/1.0 --out results/1.0/drug_level

Only the splits for which two-tower predictions exist can be analysed; the default is cold_drug_tanimoto.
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
from polarity.eval import harness as H
from polarity.eval import shortcut as S

DEFAULT_SPLIT = "cold_drug_tanimoto"
RUN_KEYS = ("polarity_auroc", "hits_at_10", "matched_pair_acc", "sc_matched_degree", "sc_within_drug")
PART_KEYS = ("drug_only_auroc", "disease_part_auroc", "both_have_targets_auroc", "corr_drug_score_has_target")


def target_counts(bench: Path) -> dict[str, int]:
    """Number of known targets per drug (0 when the drug has none)."""
    df = pl.read_parquet(bench / "drug_features.parquet", columns=["drug_id", "target_action_indices"])
    return {d: len(ix or []) for d, ix in zip(df["drug_id"].to_list(), df["target_action_indices"].to_list())}


def eval_frame(ev: H.EvalSet, counts: Mapping[str, int], degree: Mapping[str, float]) -> pl.DataFrame:
    """One row per (disease, drug) in the eval set: ``benefit`` is 1 for an indication and 0 for a harm drug."""
    rows = []
    for dis in ev.diseases:
        rows += [(dis, d, 1) for d in sorted(ev.benefit[dis])]
        rows += [(dis, d, 0) for d in sorted(ev.harm[dis])]
    df = pl.DataFrame(rows, schema=["disease_id", "drug_id", "benefit"], orient="row")
    drugs = df["drug_id"].unique().to_list()
    lookup = pl.DataFrame({"drug_id": drugs, "n_targets": [int(counts.get(d, 0)) for d in drugs],
                           "degree": [float(degree.get(d, 0.0)) for d in drugs]})
    return df.join(lookup, on="drug_id", how="left").with_columns(has_target=(pl.col("n_targets") > 0))


def read_scores(path: Path) -> pl.DataFrame:
    with gzip.open(path, "rb") as f:
        raw = f.read()
    return pl.read_ndjson(io.BytesIO(raw)).select("disease_id", "drug_id", "score")


def split_parts(scores: pl.DataFrame) -> pl.DataFrame:
    """Add ``drug_part`` (the drug's mean score over all diseases) and ``disease_part`` (score minus it)."""
    return (scores.with_columns(drug_part=pl.col("score").mean().over("drug_id"))
            .with_columns(disease_part=pl.col("score") - pl.col("drug_part")))


def macro_auroc(frame: pl.DataFrame, col: str) -> tuple[float | None, int]:
    """Mean over diseases of AUROC(benefit above harm) on ``col``; also the number of diseases that count."""
    vals = []
    for _, g in frame.group_by("disease_id", maintain_order=True):
        pos = g.filter(pl.col("benefit") == 1)[col].to_numpy()
        neg = g.filter(pl.col("benefit") == 0)[col].to_numpy()
        if len(pos) and len(neg):
            a = H.auroc(pos, neg)
            if a is not None:
                vals.append(a)
    return (float(np.mean(vals)) if vals else None), len(vals)


def analyse(frame: pl.DataFrame, scores: pl.DataFrame) -> dict:
    """Drug-part, disease-part and both-have-targets AUROC of one run's test scores."""
    joined = frame.join(split_parts(scores), on=["disease_id", "drug_id"], how="inner")
    out: dict = {"drug_only_auroc": macro_auroc(joined, "drug_part")[0],
                 "disease_part_auroc": macro_auroc(joined, "disease_part")[0]}
    both = joined.filter(pl.col("has_target"))
    out["both_have_targets_auroc"], out["n_diseases_both_have_targets"] = macro_auroc(both, "score")
    per_drug = joined.group_by("drug_id").agg(pl.col("drug_part").first(), pl.col("has_target").first()).sort("drug_id")  # sorted: float sums repeat exactly
    x, y = per_drug["drug_part"].to_numpy(), per_drug["has_target"].cast(pl.Float64).to_numpy()
    out["corr_drug_score_has_target"] = None if x.std() == 0 or y.std() == 0 else float(np.corrcoef(x, y)[0, 1])
    return out


def prior_rows(frame: pl.DataFrame) -> dict[str, dict]:
    """Disease-blind rules scored on the same drugs: no targets, few targets, high graph degree."""
    f = frame.with_columns(no_targets=(pl.col("n_targets") == 0).cast(pl.Float64), few_targets=-pl.col("n_targets").cast(pl.Float64))
    both = f.filter(pl.col("has_target"))
    out = {}
    for name in ("no_targets", "few_targets", "degree"):
        a, n = macro_auroc(f, name)
        b, nb = macro_auroc(both, name)
        out[f"{name}_prior"] = {"polarity_auroc": a, "n_diseases": n, "both_have_targets_auroc": b, "n_diseases_both_have_targets": nb}
    return out


def pair_asymmetry(matched: pl.DataFrame, counts: Mapping[str, int]) -> dict:
    """Share of matched pairs whose benefit / harm drug has no target, and what the target rules score on them."""
    b = np.array([counts.get(d, 0) for d in matched["benefit_drug_id"].to_list()], dtype=float)
    h = np.array([counts.get(d, 0) for d in matched["harm_drug_id"].to_list()], dtype=float)

    def acc(sb: np.ndarray, sh: np.ndarray) -> float:
        return float(np.mean((sb > sh) + 0.5 * (sb == sh)))

    return {"pairs": int(len(b)),
            "benefit_drug_no_targets": float(np.mean(b == 0)), "harm_drug_no_targets": float(np.mean(h == 0)),
            "exactly_one_no_targets": float(np.mean((b == 0) != (h == 0))),
            "no_targets_prior_matched_pair_acc": acc((b == 0).astype(float), (h == 0).astype(float)),
            "few_targets_prior_matched_pair_acc": acc(-b, -h)}


def _mean_over_seeds(rows: Sequence[Mapping]) -> dict:
    out = {}
    for k in (*RUN_KEYS, *PART_KEYS):
        vals = [r[k] for r in rows if r.get(k) is not None]
        out[k] = {"mean": float(np.mean(vals)), "min": float(np.min(vals)), "max": float(np.max(vals))} if vals else None
    return out


def run(bench: Path, results_root: Path, split: str = DEFAULT_SPLIT) -> dict:
    labels = pl.read_parquet(bench / "labels_safety.parquet")
    matched = pl.read_parquet(bench / "matched_pairs.parquet")
    ev = H.make_eval_set(labels, matched, split, "test")
    counts = target_counts(bench)
    degree = {d: v["degree"] for d, v in S.covariates_from_bench(bench, split).items()}
    frame = eval_frame(ev, counts, degree)
    res: dict = {"split": split, "partition": "test", "diseases": len(ev.diseases), "pairs": ev.n_pairs,
                 "pair_asymmetry": pair_asymmetry(ev.matched, counts), "priors": prior_rows(frame), "runs": {}}
    for run_dir in sorted((results_root / "twotower").glob(f"*_{split}_s*")):
        pred, result = run_dir / "preds_test.jsonl.gz", run_dir / "result.json"
        if not (pred.exists() and result.exists()):
            continue
        info = json.loads(result.read_text(encoding="utf-8"))
        seed = int(run_dir.name.rsplit("_s", 1)[1])
        variant = run_dir.name[: -len(f"_{split}_s{seed}")]
        test = info["metrics"]["test"]
        row = {"variant": variant, "seed": seed, "best_epoch": info["best"]["epoch"], **{k: test.get(k) for k in RUN_KEYS},
               **analyse(frame, read_scores(pred))}
        res["runs"][run_dir.name] = row
    by_variant: dict[str, list] = {}
    for r in res["runs"].values():
        by_variant.setdefault(r["variant"], []).append(r)
    res["variants"] = {v: {"seeds": len(rs), **_mean_over_seeds(rs)} for v, rs in sorted(by_variant.items())}
    return res


def to_markdown(res: dict) -> str:
    def f(v):
        return "-" if v is None else f"{v:.3f}"

    pa = res["pair_asymmetry"]
    lines = [f"### {res['split']} (test): polarity AUROC averaged over {res['diseases']} diseases that have both a helpful and a harmful drug; {res['pairs']} matched pairs", "",
             f"No known target: {pa['benefit_drug_no_targets']:.1%} of the benefit drugs and {pa['harm_drug_no_targets']:.1%} of the harm drugs "
             f"in the matched pairs; exactly one drug of the pair has none in {pa['exactly_one_no_targets']:.1%}. A disease-blind rule "
             f"scores {pa['no_targets_prior_matched_pair_acc']:.3f} (no targets means benefit) or "
             f"{pa['few_targets_prior_matched_pair_acc']:.3f} (fewer targets means benefit) matched-pair accuracy.", "",
             "Means over seeds, [min, max] in brackets. `drug only` scores every drug by its average over all diseases; `disease part` is "
             "what is left; `both have targets` keeps only drugs with at least one target.", "",
             "| model | seeds | polarity AUROC | Hits@10 | matched-pair acc | degree-matched | within-drug | drug only | disease part | both have targets | corr(drug score, has target) |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]

    def cell(d, k):
        v = d.get(k)
        return "-" if v is None else f"{v['mean']:.3f} [{v['min']:.3f}, {v['max']:.3f}]"

    for name, d in res["variants"].items():
        lines.append(f"| {name} | {d['seeds']} | " + " | ".join(cell(d, k) for k in (*RUN_KEYS, *PART_KEYS)) + " |")
    lines += ["", "| disease-blind rule | polarity AUROC | both have targets |", "|---|---|---|"]
    for name, d in res["priors"].items():
        lines.append(f"| {name} | {f(d['polarity_auroc'])} | {f(d['both_have_targets_auroc'])} ({d['n_diseases_both_have_targets']} diseases) |")
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", type=Path, default=paths.release_dir())
    ap.add_argument("--results", type=Path, default=paths.results_dir(), help="folder that holds twotower/")
    ap.add_argument("--out", type=Path, default=paths.results_dir() / "drug_level")
    ap.add_argument("--split", default=DEFAULT_SPLIT)
    a = ap.parse_args(argv)
    provenance.stamp(a.out, a.bench, command="polarity.experiments.drug_level", split=a.split)
    a.out.mkdir(parents=True, exist_ok=True)
    res = run(a.bench, a.results, a.split)
    (a.out / "summary.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    md = to_markdown(res)
    (a.out / "table.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
