"""CPU-only baselines on the real Benchmark v2: disease-blind priors and the tabular GBDT check.

These need no GPU. They answer, before any deep model is trained: how much of the headline polarity
metrics can a model that never looks at the disease achieve (degree prior, contra-count prior), and does a
tabular model trained on indications-vs-unknown show polarity blindness that contraindication negatives remove?

    python -m src.v2.baselines_cpu --bench data/benchmark_v2 --out results/v2_cpu_baselines
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

from src.v2 import twotower
from src.v2.eval import harness as H
from src.v2.eval import shortcut as S
from src.v2.schemas import SPLIT_NAMES

COLS = ("hits_at_10", "harm_at_10", "polarity_auroc", "matched_pair_acc", "sc_matched_degree", "sc_matched_n_contra",
        "sc_matched_n_ind", "sc_within_drug", "n_diseases")


def run(bench: Path, out: Path, gbdt_splits=("warm", "cold_drug_tanimoto"), max_diseases=150, max_pool=1500) -> dict:
    labels = pl.read_parquet(bench / "labels_safety.parquet")
    matched = pl.read_parquet(bench / "matched_pairs.parquet")
    res: dict = {"priors": {}, "gbdt": {}}
    for split in SPLIT_NAMES:
        ev = H.make_eval_set(labels, matched, split, "test")
        cov = S.covariates_from_bench(bench, split)
        res["priors"][split] = S.prior_report(ev, cov)
        for m in res["priors"][split].values():
            m["n_diseases"] = len(ev.diseases)
        res["priors"][split]["_n"] = {"diseases": len(ev.diseases), "matched_pairs": ev.n_pairs}
    for split in gbdt_splits:
        for flag in (False, True):
            r = twotower.gbdt_baseline(bench, split, contra_as_negative=flag, parts=("test",),
                                       max_diseases=max_diseases, max_pool=max_pool)
            res["gbdt"][f"{split}|{'contra_neg' if flag else 'ind_only'}"] = r["test"] | {"subsample": r["subsample"]}
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    (out / "table.md").write_text(to_markdown(res), encoding="utf-8")
    return res


def _f(v) -> str:
    return "n/a" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))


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
        rows.append(f"| {split} | gbdt_{name} | " + " | ".join(_f(m.get(c)) for c in COLS) + " |")
    return "Test partition, macro over diseases. `sc_*` are shortcut-robust (see eval/shortcut.py).\n\n" + head + "\n".join(rows) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", type=Path, default=Path("data/benchmark_v2"))
    ap.add_argument("--out", type=Path, default=Path("results/v2_cpu_baselines"))
    ap.add_argument("--max-diseases", type=int, default=150)
    ap.add_argument("--max-pool", type=int, default=1500)
    a = ap.parse_args(argv)
    print(to_markdown(run(a.bench, a.out, max_diseases=a.max_diseases, max_pool=a.max_pool)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
