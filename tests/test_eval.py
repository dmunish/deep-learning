"""Eval harness (M3.1) and statistics (M3.2) on hand-computed cases."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from polarity.eval import harness as H
from polarity.eval import stats as S


def _labels(rows):
    return pl.DataFrame(rows, schema=["drug_id", "disease_id", "tier", "split_warm"], orient="row")


def _matched(rows):
    return pl.DataFrame(
        rows, schema=["disease_id", "benefit_drug_id", "harm_drug_id"], orient="row"
    ).with_columns(pl.lit("warm").alias("split_name"), pl.lit("test").alias("split_partition"))


def _ev():
    labels = _labels(
        [("B1", "D", "indication", "test"), ("B2", "D", "indication", "test"),
         ("H1", "D", "contraindication_abs", "test"), ("H2", "D", "adr_signal", "test"),
         ("X", "D", "dual_polarity_overlap", "test"), ("N1", "D", "withdrawn", "test")]
    )
    return H.make_eval_set(labels, _matched([("D", "B1", "H1"), ("D", "B2", "N1")]), "warm", "test")


def test_auroc_known_values_and_ties():
    assert H.auroc(np.array([3.0, 4.0]), np.array([1.0, 2.0])) == 1.0
    assert H.auroc(np.array([1.0]), np.array([2.0])) == 0.0
    assert H.auroc(np.array([1.0, 1.0]), np.array([1.0])) == 0.5
    assert H.auroc(np.array([]), np.array([1.0])) is None


def test_auprc_perfect_and_worst():
    y = np.array([1, 1, 0, 0])
    assert H.auprc(y, np.array([4.0, 3.0, 2.0, 1.0])) == 1.0
    assert H.auprc(y, np.array([1.0, 2.0, 3.0, 4.0])) == pytest.approx((1 / 3 + 2 / 4) / 2)
    assert H.auprc(np.zeros(3), np.arange(3.0)) is None


def test_eval_set_excludes_dual_and_aux_tiers_by_default():
    ev = _ev()
    assert ev.harm["D"] == {"H1": "contraindication_abs", "N1": "withdrawn"}  # no adr_signal, no dual
    assert "X" not in ev.benefit["D"]


def test_metrics_on_known_ranking():
    ev = _ev()
    scores = {"D": {"B1": 5.0, "H1": 4.0, "B2": 3.0, "N1": 2.0, "H2": 9.0, "X": 8.0}}
    pdm = H.per_disease_metrics(scores, ev, seed=0)
    # H2 (aux) and X (dual) are scored above everything but only benefit/headline harm define AUROC
    assert pdm["polarity_auroc"]["D"] == pytest.approx(0.75)  # B1>H1, B1>N1, B2<H1, B2>N1 -> 3 of 4
    # matched pairs: (B1>H1) win, (B2>N1) win
    assert pdm["matched_pair_acc"]["D"] == 1.0
    # filtered hits: B1 rank among all candidates is 3rd (H2,X above); both within top-10
    assert pdm["hits_at_10"]["D"] == 1.0
    # filtered MRR: B1 rank 3 (H2, X ahead) -> 1/3 ; B2 rank 5, minus other benefit drug B1 above -> 4 -> 1/4
    assert pdm["mrr"]["D"] == pytest.approx((1 / 3 + 1 / 4) / 2)
    # top-10 holds all 6 candidates; harm among them: H1 (abs=3) and N1 (withdrawn=3)
    assert pdm["harm_at_10"]["D"] == pytest.approx(2 / 6)
    assert pdm["ordinal_harm_penalty_at_10"]["D"] == pytest.approx((3 + 3) / (3.0 * 6))


def test_missing_scores_are_coverage_not_zero():
    ev = _ev()
    scores = {"D": {"B1": 1.0, "H1": 0.0}}  # B2 / N1 not scored
    res = H.evaluate(scores, ev)
    assert res["polarity_auroc"] == 1.0
    assert res["matched_pair_acc"] == 1.0  # the pair with unscored drugs is dropped, not counted as a loss
    assert res["drug_coverage"] < 1.0 and res["disease_coverage"] == 1.0
    assert H.evaluate({}, ev)["disease_coverage"] == 0.0


def test_thresholds_fit_on_cal_and_applied_to_test():
    ev = _ev()
    cal_scores = {"D": {"B1": 5.0, "B2": 4.0, "H1": 1.0, "N1": 0.5}}
    thr = H.fit_thresholds(cal_scores, ev)
    assert thr["contraindication_abs"] > 1.0 and thr["withdrawn"] > 0.5
    test_scores = {"D": {"B1": 5.0, "B2": 0.0, "H1": 1.0, "N1": 0.0}}
    tm = H.tier_metrics(test_scores, ev, thr)
    c = tm["per_tier"]["contraindication_abs"]["confusion"]
    assert c == {"tp": 1, "fp": 0, "fn": 1, "tn": 1}
    assert tm["macro_f1"] is not None and tm["macro_auprc"] is not None


def test_common_support_intersects_cells():
    a = {"D1": {"x": 1, "y": 2}, "D2": {"x": 1}}
    b = {"D1": {"y": 5, "z": 6}, "D3": {"x": 1}}
    ra, rb = H.common_support(a, b)
    assert ra == {"D1": {"y": 2}} and rb == {"D1": {"y": 5}}


def test_matched_pair_breakdown_groups():
    ev = _ev()
    ev.matched = ev.matched.with_columns(
        pl.Series("degree_bin", ["low", "high"]), pl.Series("is_reachable_but_invalid", [True, False]),
        pl.Series("is_rare_disease", [False, False]), pl.Series("harm_tier", ["contraindication_abs", "withdrawn"]),
    )
    out = H.matched_pair_breakdown({"D": {"B1": 2, "H1": 1, "B2": 0, "N1": 1}}, ev)
    assert out["degree_bin"] == {"low": 1.0, "high": 0.0}


# ----------------------------------------------------------------------------- statistics


def test_bootstrap_ci_contains_mean_and_shrinks_with_n():
    rng = np.random.default_rng(0)
    small = {str(i): float(v) for i, v in enumerate(rng.random(20))}
    big = {str(i): float(v) for i, v in enumerate(rng.random(400))}
    m, lo, hi = S.bootstrap_ci(small)
    assert lo <= m <= hi
    _, lo2, hi2 = S.bootstrap_ci(big)
    assert (hi2 - lo2) < (hi - lo)


def test_paired_diff_and_permutation_detect_real_effect_not_noise():
    rng = np.random.default_rng(0)
    base = rng.random(60)
    a = {str(i): float(v + 0.2) for i, v in enumerate(base)}
    b = {str(i): float(v) for i, v in enumerate(base)}
    d = S.paired_bootstrap_diff(a, b)
    assert d["diff"] == pytest.approx(0.2) and d["lo"] > 0
    assert S.paired_permutation_pvalue(a, b, n_perm=2000) < 0.01
    noise = {str(i): float(v) for i, v in enumerate(rng.random(60))}
    assert S.paired_permutation_pvalue(noise, b, n_perm=2000) > 0.05


def test_permutation_exact_for_tiny_n():
    a = {"1": 1.0, "2": 1.0, "3": 1.0}
    b = {"1": 0.0, "2": 0.0, "3": 0.0}
    assert S.paired_permutation_pvalue(a, b) == pytest.approx(2 / 8)  # all-plus and all-minus


def test_benjamini_hochberg_monotone_and_known():
    p = [0.01, 0.04, 0.03, 0.005]
    adj = S.benjamini_hochberg(p)
    assert adj == pytest.approx([0.02, 0.04, 0.04, 0.02])
    assert all(0 <= x <= 1 for x in adj)


def test_compare_models_adds_bh_column():
    rng = np.random.default_rng(1)
    m = {n: {str(i): float(v) for i, v in enumerate(rng.random(30) + o)} for n, o in [("a", 0.3), ("b", 0.0), ("c", 0.0)]}
    rows = S.compare_models(m, [("a", "b"), ("c", "b")], n_boot=200, n_perm=500)
    assert {"p", "p_bh", "diff"} <= set(rows[0])
    assert rows[0]["p_bh"] >= rows[0]["p"]


def test_seed_summary_does_not_bootstrap():
    r = S.seed_summary({1: 0.1, 2: 0.2, 3: 0.3})
    assert r["mean"] == pytest.approx(0.2) and r["sd"] == pytest.approx(0.1) and r["n_seeds"] == 3
    assert np.isnan(S.seed_summary({1: 0.5})["sd"])
