"""The leak check recomputes Open Targets' overall score without drug evidence, fetches it, and removes the edges that depended on it."""

from __future__ import annotations

import json
import math

import numpy as np
import polars as pl
import pytest

from polarity.experiments import gene_leakage as G
from polarity.experiments import proximity as P


def test_the_overall_score_is_a_harmonic_sum_scaled_to_one_and_a_source_can_be_left_out():
    assert G.overall_score({"a": 1.0}) == pytest.approx(1 / (math.pi ** 2 / 6))
    both = G.overall_score({"a": 1.0, "clinical_precedence": 1.0})
    assert both == pytest.approx((1 + 1 / 4) / (math.pi ** 2 / 6))
    assert G.overall_score({"a": 1.0, "clinical_precedence": 1.0}, skip=G.DRUG_SOURCES) == pytest.approx(G.overall_score({"a": 1.0}))
    assert G.overall_score({"europepmc": 1.0}) == pytest.approx(0.2 * G.overall_score({"a": 1.0}))  # literature mining counts one fifth


class FakeOT:
    """Answers the two queries the fetcher sends: a disease's targets, sorted by score, page by page, and a name search."""

    def __init__(self, diseases, names=None):
        self.diseases, self.names, self.calls = diseases, names or {}, 0

    def __call__(self, body: bytes) -> dict:
        self.calls += 1
        q = json.loads(body)
        if "search" in q["query"]:
            hits = [{"id": i, "name": n} for i, n in self.names.items() if n.lower().startswith(q["variables"]["q"].lower()[:3])]
            return {"data": {"search": {"hits": hits}}}
        v = q["variables"]
        rows = self.diseases.get(v["id"])
        meta = {"dataVersion": {"year": "26", "month": "09"}}
        if rows is None:
            return {"data": {"disease": None, "meta": meta}}
        page = rows[v["i"] * v["n"]: (v["i"] + 1) * v["n"]]
        return {"data": {"disease": {"associatedTargets": {"rows": [{"target": {"id": g}, "score": s, "datasourceScores": [{"id": k, "score": x} for k, x in ds.items()]}
                                                                      for g, s, ds in page]}}, "meta": meta}}


def _score(ds):
    return G.overall_score(ds)


# one disease: g1 is supported by genetics and by a drug, g2 by genetics only, g3 is below the cutoff
OT = {"D": [("g1", _score({"gwas": 0.4, "clinical_precedence": 0.95}), {"gwas": 0.4, "clinical_precedence": 0.95}),
            ("g2", _score({"gwas": 0.7}), {"gwas": 0.7}),
            ("g3", 0.1, {"gwas": 0.15})]}


def test_rows_stop_at_the_cutoff_and_record_the_score_without_drug_evidence():
    rows, version = G.fetch_disease(FakeOT(OT), "D", cutoff=0.3, page=2)
    assert version == "26.09" and [r["gene_id"] for r in rows] == ["g1", "g2"]  # g3 is below the cutoff; the second page was needed for g3 only
    g1 = rows[0]
    assert g1["score"] >= 0.3 and g1["score_without_drugs"] == pytest.approx(_score({"gwas": 0.4})) and g1["score_without_drugs"] < 0.3
    assert g1["drug_score"] == 0.95 and rows[1]["drug_score"] == 0.0 and rows[1]["score_without_drugs"] == pytest.approx(rows[1]["score"])


def test_an_unknown_disease_comes_back_empty_and_a_retired_id_is_found_by_its_exact_name(tmp_path):
    assert G.fetch_disease(FakeOT(OT), "nope")[0] is None
    ot = FakeOT({"D": OT["D"], "NEW": OT["D"]}, names={"NEW": "kidney disease", "OTHER": "kidney stones"})
    info = G.fetch_all(["D", "OLD", "GONE"], tmp_path / "ot.csv", send=ot, workers=1, names={"OLD": "Kidney disease", "GONE": "no such thing"})
    assert info["diseases_unknown"] == ["GONE"] and info["diseases_found_by_name"] == ["OLD"] and info["open_targets_release"] == ["26.09"]
    df = pl.read_csv(tmp_path / "ot.csv")
    assert sorted(df["disease_id"].unique().to_list()) == ["D", "OLD"] and df.filter(pl.col("disease_id") == "OLD")["ot_id"].unique().to_list() == ["NEW"]
    assert G.find_by_name(FakeOT({}, names={"X": "kidney disease"}), "kidney") is None  # a partial match is not a match


def test_edges_that_clear_the_cutoff_only_because_of_a_drug_are_the_ones_dropped():
    ot = pl.DataFrame({"disease_id": ["D", "D", "E"], "gene_id": ["g1", "g2", "g1"], "score": [0.5, 0.5, 0.4], "score_without_drugs": [0.1, 0.5, 0.35]})
    assert G.drug_dependent_genes(ot) == {"D": {"g1"}}


def test_removal_drops_genes_and_diseases_left_empty_and_the_control_removes_as_many_at_random():
    genes = {"D": np.array([1, 2, 3]), "E": np.array([4]), "F": np.array([5, 6])}
    assert {d: g.tolist() for d, g in G.remove(None, genes, {"D": {2}, "E": {4}}).items()} == {"D": [1, 3], "F": [5, 6]}
    drop = {"D": {2}, "E": {4}}
    ctrl = G.random_drop(genes, drop, seed=0)
    assert {d: len(s) for d, s in ctrl.items()} == {"D": 1, "E": 1} and ctrl["E"] == {4} and ctrl["D"] <= {1, 2, 3}
    assert G.random_drop(genes, drop, seed=0) == ctrl  # the same seed gives the same genes


def test_genes_of_helpful_drugs_come_from_the_indication_labels_only(tmp_path):
    pl.DataFrame({"drug_id": ["a", "b", "c"], "disease_id": ["D", "D", "D"], "tier": ["indication", "withdrawn", "indication"]}).write_parquet(tmp_path / "labels_safety.parquet")
    net = P.Network(["g0", "g1", "g2"], None, None, {}, {"a": np.array([0, 1]), "b": np.array([2])})  # c has no known target
    assert G.helpful_drug_targets(tmp_path, net, ["D"]) == {"D": {0, 1}}
