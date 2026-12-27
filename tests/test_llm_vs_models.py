"""The same-pairs comparison scores a trained model on the language-model slice with the language-model formula."""

from __future__ import annotations

import gzip
import json

import numpy as np
import polars as pl
import pytest

from polarity.experiments import llm_vs_models as L
from polarity.models.llm import scoring as LS


def _slice():
    return pl.DataFrame({
        "disease_id": ["d1", "d1", "d2", "d3"],
        "benefit_drug_id": ["A", "B", "A", "C"],
        "harm_drug_id": ["X", "Y", "Y", "X"],
    })


def _preds(tmp_path, scores):
    p = tmp_path / "preds_test.jsonl.gz"
    with gzip.open(p, "wt", encoding="utf-8") as f:
        for (dis, drug), v in scores.items():
            f.write(json.dumps({"disease_id": dis, "drug_id": drug, "score": v, "model_name": "m", "split_id": "s"}) + "\n")
    return p


def test_a_tie_counts_half_and_a_missing_score_is_left_out():
    w = L.pair_wins(np.array([1.0, 1.0, 0.0, np.nan]), np.array([0.0, 1.0, 1.0, 1.0]))
    assert w[:3].tolist() == [1.0, 0.5, 0.0] and np.isnan(w[3])
    acc = L.per_disease(_slice(), np.array([1.0, 0.0, np.nan, 0.5]))
    assert acc == {"d1": 0.5, "d3": 0.5} and "d2" not in acc  # d2 had nothing scored, so it does not count
    shuffled = _slice().sample(fraction=1.0, seed=3)
    assert list(L.per_disease(shuffled, np.ones(4))) == ["d1", "d2", "d3"]  # sorted, so the bootstrap interval repeats exactly


def test_scores_on_the_slice_agree_with_the_language_model_analysis(tmp_path):
    scores = {("d1", "A"): 0.9, ("d1", "B"): 0.2, ("d1", "X"): 0.5, ("d1", "Y"): 0.2, ("d2", "A"): 0.1, ("d2", "Y"): 0.7, ("d3", "C"): 0.3, ("d3", "X"): 0.3, ("d3", "Z"): 5.0}
    sl = _slice()
    mine = L.per_disease(sl, L.model_wins(_preds(tmp_path, scores), sl))
    rows = [{"disease_id": d, "drug_id": k, "score": v} for (d, k), v in scores.items()]
    assert mine == LS.per_disease_pair_accuracy(rows, sl) == {"d1": 0.75, "d2": 0.0, "d3": 0.5}


def test_a_rule_is_scored_like_a_model_and_unknown_drugs_get_zero():
    assert L.prior_wins(_slice(), {"A": 2.0, "B": 0.0, "X": 1.0, "Y": 0.0, "C": 1.0}).tolist() == [1.0, 0.5, 1.0, 0.5]


def test_the_interval_is_the_disease_bootstrap_of_the_language_model_analysis():
    from polarity.eval import stats

    acc = {"d1": 1.0, "d2": 0.0, "d3": 0.5, "d4": 1.0}
    got = L.interval(acc)
    assert (got["mean"], got["lo"], got["hi"]) == stats.bootstrap_ci(acc) and got["n_diseases"] == 4
    assert got["lo"] <= got["mean"] <= got["hi"]


def test_the_slice_of_the_release_lies_inside_the_cold_test_partition():
    from pathlib import Path

    repo = Path(__file__).resolve().parents[1]
    sl_path, m_path = repo / "results/1.0/llm_probe/slice.parquet", repo / "data/releases/1.0/matched_pairs.parquet"
    if not (sl_path.exists() and m_path.exists()):
        pytest.skip("release files not present")
    sl, m = pl.read_parquet(sl_path), pl.read_parquet(m_path)
    test = m.filter((pl.col("split_name") == "cold_drug_tanimoto") & (pl.col("split_partition") == "test"))
    key = ["disease_id", "benefit_drug_id", "harm_drug_id"]
    assert sl.select(key).join(test.select(key), on=key, how="anti").height == 0
