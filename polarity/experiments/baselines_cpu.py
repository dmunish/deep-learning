"""CPU-only baselines on the real the benchmark: disease-blind priors and the tabular GBDT check.

These need no GPU. They answer, before any deep model is trained: how much of the headline polarity
metrics can a model that never looks at the disease achieve (degree prior, contra-count prior), and does a
tabular model trained on indications-vs-unknown show polarity blindness that contraindication negatives remove?

    python -m polarity.experiments.baselines_cpu --bench data/releases/pilot --out results/pilot/cpu_baselines
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from polarity.core import paths, provenance
import polars as pl

from polarity.models import twotower
from polarity.eval import harness as H
from polarity.eval import shortcut as S
from polarity.core.schemas import SPLIT_NAMES

COLS = ("hits_at_10", "harm_at_10", "polarity_auroc", "matched_pair_acc", "sc_matched_degree", "sc_matched_n_contra",
        "sc_matched_n_ind", "sc_within_drug", "n_diseases")


GBDT_VARIANTS = {"ind_only": dict(contra_as_negative=False, include_ncon=False),
                 "contra_neg": dict(contra_as_negative=True, include_ncon=False),
                 "contra_neg+ncon_feature(leaky)": dict(contra_as_negative=True, include_ncon=True)}


def run(bench: Path, out: Path, gbdt_splits=("warm", "cold_drug_tanimoto"), max_diseases=150, max_pool=1500,
        seeds=(42, 43, 44)) -> dict:
    labels = pl.read_parquet(bench / "labels_safety.parquet")
    matched = pl.read_parquet(bench / "matched_pairs.parquet")
    res: dict = {"priors": {}, "gbdt": {}, "seeds": list(seeds)}
    for split in SPLIT_NAMES:
        ev = H.make_eval_set(labels, matched, split, "test")
        cov = S.covariates_from_bench(bench, split)
        res["priors"][split] = S.prior_report(ev, cov)
        for m in res["priors"][split].values():
            m["n_diseases"] = len(ev.diseases)
        res["priors"][split]["_n"] = {"diseases": len(ev.diseases), "matched_pairs": ev.n_pairs}
    for split in gbdt_splits:
        for name, kw in GBDT_VARIANTS.items():
            runs = [twotower.gbdt_baseline(bench, split, seed, parts=("test",), max_diseases=max_diseases,
                                           max_pool=max_pool, **kw)["test"] for seed in seeds]
            res["gbdt"][f"{split}|{name}"] = {"per_seed": runs, **_mean_sd(runs)}
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    (out / "table.md").write_text(to_markdown(res), encoding="utf-8")
    return res


def _mean_sd(runs: list[dict]) -> dict:
    out: dict = {}
    for c in COLS:
        v = [r[c] for r in runs if isinstance(r.get(c), (int, float))]
        out[c] = float(np.mean(v)) if v else None
        out[c + "_sd"] = float(np.std(v)) if len(v) > 1 else None
    return out


def _f(v, sd=None) -> str:
    if v is None:
        return "n/a"
    s = f"{v:.3f}" if isinstance(v, float) else str(v)
    return s if sd is None else f"{s}±{sd:.3f}"


def to_markdown(res: dict) -> str:
    head = "| split | model | " + " | ".join(COLS) + " |\n|" + "---|" * (len(COLS) + 2) + "\n"
    rows = []
    for split, models in res["priors"].items():
        for name, m in models.items():
            if name.startswith("_"):
                continue
            rows.append(f"| {split} | {name} | " + " | ".join(_f(m.get(c)) for c in COLS) + " |")
    for key, m in res["gbdt"].items():
        split, name = key.split("|")
        rows.append(f"| {split} | gbdt_{name} | " + " | ".join(_f(m.get(c), m.get(c + "_sd")) for c in COLS) + " |")
    seeds = len(res.get("seeds", [])) or 1
    return (f"Test partition, macro over diseases. GBDT rows: mean±sd over {seeds} seeds on a 150-disease / 1,500-drug subsample. "
            "`sc_*` are shortcut-robust (see eval/shortcut.py).\n\n" + head + "\n".join(rows) + "\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", type=Path, default=paths.release_dir())
    ap.add_argument("--out", type=Path, default=paths.results_dir() / "cpu_baselines")
    ap.add_argument("--max-diseases", type=int, default=150)
    ap.add_argument("--max-pool", type=int, default=1500)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    a = ap.parse_args(argv)
    provenance.stamp(a.out, a.bench, command="polarity.experiments.baselines_cpu", seeds=a.seeds,
                     max_diseases=a.max_diseases, max_pool=a.max_pool)
    print(to_markdown(run(a.bench, a.out, max_diseases=a.max_diseases, max_pool=a.max_pool, seeds=tuple(a.seeds))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
