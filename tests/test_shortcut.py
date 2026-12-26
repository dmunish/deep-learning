"""Shortcut-robust polarity metrics (eval/shortcut.py) and the two-tower CLI."""

from __future__ import annotations

import json

import numpy as np
import pytest

from polarity.eval import harness as H
from polarity.eval import shortcut as S
from polarity.data.mock import build_mock_benchmark
from polarity.models import twotower


@pytest.fixture(scope="module")
def bench(tmp_path_factory):
    d = tmp_path_factory.mktemp("sc_mock")
    build_mock_benchmark(d)
    return d


def _ev(bench, split="warm", part="test"):
    import polars as pl

    labels = pl.read_parquet(bench / "labels_safety.parquet")
    matched = pl.read_parquet(bench / "matched_pairs.parquet")
    return H.make_eval_set(labels, matched, split, part)


def test_stratified_auroc_removes_key_signal():
    rng = np.random.default_rng(0)
    kp, kn = rng.normal(1, 1, 600), rng.normal(0, 1, 600)
    assert H.auroc(kp, kn) > 0.7
    assert abs(S.stratified_auroc(kp, kn, kp, kn, bins=10) - 0.5) < 0.06
    assert S.stratified_auroc(kp + 2, kn, kp, kn, bins=10) > 0.8
    assert S.stratified_auroc(kp, kn, np.zeros(600), np.zeros(600), bins=5) is None


def test_degree_prior_matched_is_near_chance_and_contra_prior_is_none_on_cold(bench):
    cov = S.covariates_from_bench(bench, "warm")
    ev = _ev(bench)
    assert ev.diseases, "mock warm test has no evaluable disease"
    sc = S.prior_scores(ev, cov, "degree")
    m = S.shortcut_metrics(sc, ev, cov)
    # a disease-blind drug-level score has no within-drug signal and no matched signal
    assert m["sc_within_drug"] is None or abs(m["sc_within_drug"] - 0.5) < 1e-9
    if m["sc_matched_degree"] is not None:
        assert abs(m["sc_matched_degree"] - 0.5) < 0.2
    cold = S.covariates_from_bench(bench, "cold_drug_tanimoto")
    evc = _ev(bench, "cold_drug_tanimoto")
    assert all(cold[d]["n_contra"] == 0 for d in evc.pool)
    assert S.matched_polarity(S.prior_scores(evc, cold, "n_contra", -1), evc, cold, "n_contra") is None


def test_within_drug_detects_disease_specific_scores():
    ev = H.EvalSet(benefit={"A": {"d"}, "B": set()}, harm={"A": {}, "B": {"d": "contraindication_abs"}},
                   pool={"d", "e"}, split_name="x", partition="test", matched=__import__("polars").DataFrame(), diseases=["A", "B"])
    good = {"A": {"d": 0.9, "e": 0.1}, "B": {"d": 0.1, "e": 0.9}}
    blind = {"A": {"d": 0.9, "e": 0.1}, "B": {"d": 0.9, "e": 0.1}}
    assert S.within_drug_polarity(good, ev)["sc_within_drug"] == 1.0
    assert S.within_drug_polarity(blind, ev)["sc_within_drug"] == 0.5


def test_evaluate_includes_sc_keys_only_when_covariates_given(bench):
    ev = _ev(bench)
    cov = S.covariates_from_bench(bench, "warm")
    sc = S.prior_scores(ev, cov, "degree")
    assert "sc_matched_degree" not in H.evaluate(sc, ev)
    assert "sc_matched_degree" in H.evaluate(sc, ev, covariates=cov)
    rep = S.prior_report(ev, cov)
    assert set(rep) == {"degree_prior", "low_degree_prior", "contra_count_prior", "ind_count_prior"}


def test_twotower_cli_gbdt_and_train(bench, tmp_path, capsys):
    assert twotower.main(["gbdt", "--bench", str(bench), "--split", "warm", "--out", str(tmp_path)]) == 0
    assert (tmp_path / "gbdt_contra_neg_warm.json").exists()
    rc = twotower.main(["train", "--bench", str(bench), "--split", "cold_drug_tanimoto", "--variant", "decoupled",
                        "--epochs", "2", "--max-steps", "2", "--out", str(tmp_path)])
    assert rc == 0
    cell = tmp_path / "decoupled_cold_drug_tanimoto_s42"
    res = json.loads((cell / "result.json").read_text())
    assert "sc_within_drug" in res["metrics"]["test"] and (cell / "preds_test.jsonl.gz").exists()
