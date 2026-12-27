"""Score any predictions JSONL (TxGNN export, KGE files from Drive, LLM probe output) on the benchmark.

    python -m polarity.eval.cli --bench data/releases/pilot --split cold_drug_tanimoto --partition test \
        --preds results/preds/txgnn.jsonl --name txgnn_reference --out results/pilot/external_models/txgnn.json

Predictions are ``{"disease_id", "drug_id", "score"}`` lines. Pairs the model did not score are omitted,
never treated as zero (coverage is reported). A TxGNN run is a *reference* row only: its PrimeKG training
graph already contains most benchmark indications, so it is not a leakage-free comparison.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Sequence

from polarity.core import paths
import polars as pl

from polarity.eval import harness as H
from polarity.eval.predictions import open_text
from polarity.eval import shortcut as S


def read_scores(paths: Sequence[Path | str]) -> H.Scores:
    scores: dict[str, dict[str, float]] = defaultdict(dict)
    for p in paths:
        with open_text(Path(p)) as fh:  # compressed (.gz) or plain
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    scores[str(r["disease_id"])][str(r["drug_id"])] = float(r["score"])
    return dict(scores)


def evaluate_file(bench: Path, split: str, partition: str, preds: Sequence[Path | str], cal_preds: Sequence[Path | str] | None = None) -> dict:
    labels = pl.read_parquet(bench / "labels_safety.parquet")
    matched = pl.read_parquet(bench / "matched_pairs.parquet")
    ev = H.make_eval_set(labels, matched, split, partition)
    scores = read_scores(preds)
    thr = {}
    if cal_preds:
        thr = H.fit_thresholds(read_scores(cal_preds), H.make_eval_set(labels, matched, split, "cal"))
    res = H.evaluate(scores, ev, thresholds=thr, covariates=S.covariates_from_bench(bench, split))
    res.pop("per_disease", None)
    res["matched_pair_breakdown"] = H.matched_pair_breakdown(scores, ev)
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", type=Path, default=paths.release_dir())
    ap.add_argument("--split", default="cold_drug_tanimoto")
    ap.add_argument("--partition", default="test", choices=["val", "cal", "test"])
    ap.add_argument("--preds", nargs="+", required=True)
    ap.add_argument("--cal-preds", nargs="+", default=None)
    ap.add_argument("--name", default="model")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    res = {"name": a.name, "split": a.split, "partition": a.partition, **evaluate_file(a.bench, a.split, a.partition, a.preds, a.cal_preds)}
    text = json.dumps(res, indent=1, default=float)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
