import numpy as np
import polars as pl

from polarity.experiments import prospective as P
from polarity.eval import cli as ecli

COV = {f"d{i}": {"degree": float(2 ** (i % 5)), "n_ind": 1.0, "n_contra": float(i % 3)} for i in range(60)}


def labels(pairs):
    return pl.DataFrame({"drug_id": [a for a, _ in pairs], "disease_id": [b for _, b in pairs]})


def test_controls_are_unlabeled_and_degree_close():
    delta = pl.DataFrame({"drug_id": ["d1", "d2"], "disease_id": ["X", "X"], "tier": ["withdrawn"] * 2})
    known = labels([("d3", "X"), ("d1", "X"), ("d2", "X")])
    q = P.build_queries(delta, known, COV, n_controls=4, seed=1)
    ctl = q.filter(pl.col("is_future_harm") == 0)
    assert q.filter(pl.col("is_future_harm") == 1).height == 2 and ctl.height > 0
    assert ("d3", "X") not in set(ctl.select("drug_id", "disease_id").iter_rows())
    for g, d, in q.filter(pl.col("is_future_harm") == 1).select("group", "drug_id").iter_rows():
        for c in ctl.filter(pl.col("group") == g)["drug_id"]:
            assert abs(np.log2(1 + COV[c]["degree"]) - np.log2(1 + COV[d]["degree"])) <= 1.0


def test_flagging_model_beats_blind_model():
    delta = pl.DataFrame({"drug_id": [f"d{i}" for i in range(20)], "disease_id": [f"D{i % 4}" for i in range(20)], "tier": ["withdrawn"] * 20})
    q = P.build_queries(delta, labels([]), COV, n_controls=5, seed=0)
    fut = set(q.filter(pl.col("is_future_harm") == 1).select("drug_id", "disease_id").iter_rows())
    flag, blind = {}, {}
    for d, s in q.select("drug_id", "disease_id").iter_rows():
        flag.setdefault(s, {})[d] = -1.0 if (d, s) in fut else 1.0
        blind.setdefault(s, {})[d] = 0.0
    a, b = P.evaluate_prospective(q, flag, COV), P.evaluate_prospective(q, blind, COV)
    assert a["harm_auroc"] > 0.95 and a["paired_acc"] > 0.95 and a["future_percentile"] < 0.2
    assert abs(b["harm_auroc"] - 0.5) < 1e-9 and abs(b["future_percentile"] - 0.5) < 1e-9
    assert set(P.evaluate_with_priors(q, {"m": flag}, COV)) == {"m", "degree_prior", "contra_count_prior"}


def test_external_prediction_reader(tmp_path):
    f = tmp_path / "p.jsonl"
    f.write_text('{"disease_id":"A","drug_id":"x","score":0.5}\n{"disease_id":"A","drug_id":"y","score":1}\n')
    assert ecli.read_scores([f]) == {"A": {"x": 0.5, "y": 1.0}}


def test_propagate_flags_excludes_labeled_and_needs_shared_target(tmp_path):
    drugs = pl.DataFrame({"drug_id": ["ben", "new", "none"], "target_action_indices": [[1, 2], [2], [9]]})
    drugs.write_parquet(tmp_path / "drug_features.parquet")
    labels = pl.DataFrame({"drug_id": ["ben", "new"], "disease_id": ["D1", "D2"], "tier": ["indication", "withdrawn"]})
    out = P.propagate_flags({"withdrawn": {"new", "none"}}, tmp_path, labels)
    assert out.rows() == [("new", "D1", "withdrawn")]  # D1 shares target 2; (new, D2) is already labeled; "none" shares nothing


def test_eligible_restricts_controls_to_plausible_drugs():
    delta = pl.DataFrame({"drug_id": ["d1"], "disease_id": ["X"], "tier": ["withdrawn"]})
    q = P.build_queries(delta, labels([]), COV, n_controls=50, seed=0, eligible={"X": {"d2", "d3", "d1"}}, exclude_drugs={"d3"})
    assert set(q.filter(pl.col("is_future_harm") == 0)["drug_id"]) <= {"d2"}


def test_cluster_bootstrap_ci_brackets_a_perfect_and_a_blind_model():
    delta = pl.DataFrame({"drug_id": [f"d{i}" for i in range(30)], "disease_id": [f"D{i % 5}" for i in range(30)], "tier": ["withdrawn"] * 30})
    q = P.build_queries(delta, labels([]), COV, n_controls=4, seed=0)
    fut = set(q.filter(pl.col("is_future_harm") == 1).select("drug_id", "disease_id").iter_rows())
    perfect, blind = {}, {}
    for d, s in q.select("drug_id", "disease_id").iter_rows():
        perfect.setdefault(s, {})[d] = -1.0 if (d, s) in fut else 1.0
        blind.setdefault(s, {})[d] = 0.0
    assert P.cluster_bootstrap_auroc(q, perfect)["ci95"][0] > 0.9
    lo, hi = P.cluster_bootstrap_auroc(q, blind)["ci95"]
    assert lo <= 0.5 <= hi
