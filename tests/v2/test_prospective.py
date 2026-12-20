import numpy as np
import polars as pl

from src.v2 import prospective as P
from src.v2.eval import cli as ecli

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
