"""The drug-level check splits a model's score into a part that ignores the disease and a part that does not."""

from __future__ import annotations

import gzip
import json

import polars as pl
import pytest

from polarity.eval import harness as H
from polarity.experiments import drug_level as D


def _ev(benefit, harm, matched=None):
    diseases = sorted(set(benefit) & set(harm))
    pool = {d for v in benefit.values() for d in v} | {d for v in harm.values() for d in v}
    return H.EvalSet({k: set(v) for k, v in benefit.items()}, {k: {d: "contraindication_abs" for d in v} for k, v in harm.items()},
                     pool, "s", "test", matched if matched is not None else pl.DataFrame(), diseases)


def _scores(rows):
    return pl.DataFrame(rows, schema=["disease_id", "drug_id", "score"], orient="row")


COUNTS = {"A": 2, "B": 0, "C": 3, "D": 1}


def test_a_score_that_depends_only_on_the_drug_is_all_drug_part():
    ev = _ev({"d1": ["A", "B"], "d2": ["A", "B"]}, {"d1": ["C", "D"], "d2": ["C", "D"]})
    frame = D.eval_frame(ev, COUNTS, {})
    s = _scores([(dis, d, v) for dis in ("d1", "d2") for d, v in {"A": 1.0, "B": 2.0, "C": 0.0, "D": 0.5}.items()])
    out = D.analyse(frame, s)
    assert out["drug_only_auroc"] == pytest.approx(1.0)
    assert out["disease_part_auroc"] == pytest.approx(0.5)  # nothing is left once the drug average is removed


def test_a_score_that_flips_with_the_disease_is_all_disease_part():
    # the same two drugs help in one disease and harm in the other, so no per-drug score can separate them
    ev = _ev({"d1": ["A"], "d2": ["C"]}, {"d1": ["C"], "d2": ["A"]})
    frame = D.eval_frame(ev, COUNTS, {})
    s = _scores([("d1", "A", 1.0), ("d1", "C", 0.0), ("d2", "C", 1.0), ("d2", "A", 0.0)])
    out = D.analyse(frame, s)
    assert out["drug_only_auroc"] == pytest.approx(0.5)
    assert out["disease_part_auroc"] == pytest.approx(1.0)


def test_both_have_targets_drops_the_drugs_without_targets_and_the_correlation_sees_the_shortcut():
    # B has no target and is the best-scored benefit drug; without it only A (2 targets) vs C (3) and D (1) remain
    ev = _ev({"d1": ["A", "B"]}, {"d1": ["C", "D"]})
    frame = D.eval_frame(ev, COUNTS, {})
    s = _scores([("d1", "A", 0.2), ("d1", "B", 0.9), ("d1", "C", 0.1), ("d1", "D", 0.3)])
    out = D.analyse(frame, s)
    assert out["both_have_targets_auroc"] == pytest.approx(0.5)  # A beats C but not D
    assert out["n_diseases_both_have_targets"] == 1
    assert out["corr_drug_score_has_target"] < 0  # the only drug without a target has the top score


def test_the_target_rules_are_scored_on_the_same_rows():
    ev = _ev({"d1": ["A", "B"]}, {"d1": ["C", "D"]})
    pr = D.prior_rows(D.eval_frame(ev, COUNTS, {"A": 1, "B": 1, "C": 9, "D": 9}))
    assert pr["no_targets_prior"]["polarity_auroc"] == pytest.approx(0.75)  # B beats both harm drugs, A ties with both
    assert pr["few_targets_prior"]["polarity_auroc"] == pytest.approx(0.75)  # B beats C and D; A beats C only
    assert pr["no_targets_prior"]["both_have_targets_auroc"] == pytest.approx(0.5)  # constant once B is gone
    assert pr["degree_prior"]["polarity_auroc"] == pytest.approx(0.0)  # the harm drugs have the higher degree


def test_pair_asymmetry_counts_drugs_without_targets_on_each_side():
    m = pl.DataFrame({"benefit_drug_id": ["B", "A", "B", "A"], "harm_drug_id": ["C", "D", "D", "C"]})
    a = D.pair_asymmetry(m, COUNTS)
    assert a["pairs"] == 4
    assert a["benefit_drug_no_targets"] == 0.5 and a["harm_drug_no_targets"] == 0.0
    assert a["exactly_one_no_targets"] == 0.5
    assert a["no_targets_prior_matched_pair_acc"] == pytest.approx(0.75)  # decided on the two B pairs, tied on the other two
    assert a["few_targets_prior_matched_pair_acc"] == pytest.approx(0.75)  # B wins both; A beats C, loses to D


def test_scores_read_back_from_the_gzipped_prediction_file(tmp_path):
    p = tmp_path / "preds_test.jsonl.gz"
    with gzip.open(p, "wt", encoding="utf-8") as f:
        f.write(json.dumps({"disease_id": "d1", "drug_id": "A", "score": 1.5, "model_name": "m", "split_id": "s"}) + "\n")
        f.write(json.dumps({"disease_id": "d1", "drug_id": "C", "score": -0.5, "model_name": "m", "split_id": "s"}) + "\n")
    got = D.read_scores(p)
    assert got.columns == ["disease_id", "drug_id", "score"] and got["score"].to_list() == [1.5, -0.5]
