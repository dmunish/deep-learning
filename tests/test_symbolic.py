"""KEGG signed-path symbolic baseline (M3.3)."""

from __future__ import annotations

import pytest

from polarity.models import symbolic as S
from polarity.eval import harness as H
import polars as pl

KGML = """<pathway name="path:hsa04010">
  <entry id="1" name="hsa:1 hsa:2" type="gene"/>
  <entry id="2" name="hsa:3" type="gene"/>
  <entry id="3" name="hsa:4" type="gene"/>
  <entry id="4" name="cpd:C00001" type="compound"/>
  <relation entry1="1" entry2="2" type="PPrel"><subtype name="activation" value="--&gt;"/></relation>
  <relation entry1="2" entry2="3" type="PPrel"><subtype name="inhibition" value="--|"/></relation>
  <relation entry1="1" entry2="3" type="PPrel"><subtype name="binding/association" value="---"/></relation>
  <relation entry1="3" entry2="4" type="PCrel"><subtype name="activation" value="--&gt;"/></relation>
</pathway>"""
MAP = {"hsa:1": ["A1"], "hsa:2": ["A2"], "hsa:3": ["B"], "hsa:4": ["C"]}


def test_parse_kgml_signed_edges_cross_product_and_skips_unsigned():
    edges = S.parse_kgml(KGML, MAP)
    assert edges == [("A1", "B", 1), ("A2", "B", 1), ("B", "C", -1)]  # binding and compound relations dropped


def test_reach_composes_signs_and_decays():
    sc = S.SignedPathScorer([("A", "B", 1), ("B", "C", -1)], max_len=3, decay=0.5)
    r = sc.reach("A")
    assert r["A"] == 1.0 and r["B"] == pytest.approx(0.5) and r["C"] == pytest.approx(-0.25)


def test_inhibiting_an_activator_of_a_disease_gene_is_therapeutic_and_activating_is_harmful():
    sc = S.SignedPathScorer([("T", "D", 1)], max_len=2, decay=0.5)
    inhibitor = sc.effect({"T": -1}, {"D": 1.0})
    activator = sc.effect({"T": +1}, {"D": 1.0})
    assert -inhibitor > -activator and -inhibitor > 0 > -activator
    # a double negative is positive: inhibiting an inhibitor of a pathogenic gene activates it (harmful)
    neg = S.SignedPathScorer([("T", "D", -1)], max_len=2, decay=0.5)
    assert -neg.effect({"T": -1}, {"D": 1.0}) < 0


def test_no_path_means_omitted_not_zero():
    sc = S.SignedPathScorer([("A", "B", 1)])
    assert sc.effect({"X": -1}, {"B": 1.0}) is None  # target not in the pathway graph
    assert sc.effect({"A": -1}, {"Z": 1.0}) is None  # no path to any disease gene
    assert sc.covered(["A"]) and not sc.covered(["X"])


def test_bad_sign_rejected():
    with pytest.raises(ValueError):
        S.SignedPathScorer([("A", "B", 2)])


def test_score_eval_set_separates_benefit_from_harm():
    sc = S.SignedPathScorer([("T", "D", 1)], max_len=2)
    labels = pl.DataFrame(
        [("B", "dz", "indication", "test"), ("H", "dz", "contraindication_abs", "test"), ("U", "dz", "withdrawn", "test")],
        schema=["drug_id", "disease_id", "tier", "split_warm"], orient="row",
    )
    ev = H.make_eval_set(labels, pl.DataFrame(schema={"split_name": pl.Utf8, "split_partition": pl.Utf8}), "warm", "test")
    scores = S.score_eval_set(sc, ev, {"B": {"T": -1}, "H": {"T": 1}}, {"dz": {"D": 1.0}})
    assert scores["dz"]["B"] > scores["dz"]["H"] and "U" not in scores["dz"]  # U has no targets -> omitted
    assert H.evaluate(scores, ev)["drug_coverage"] < 1.0


def test_mock_benchmark_roundtrip(tmp_path):
    from polarity.data.mock import build_mock_benchmark

    build_mock_benchmark(tmp_path)
    dt, dg = S.load_benchmark_graph(tmp_path)
    assert dt and dg and any(v < 0 for t in dt.values() for v in t.values())
    genes = sorted({g for t in dt.values() for g in t})
    # a pathway where every disease gene is its own node: inhibitors of disease genes score highest
    sc = S.SignedPathScorer([(genes[0], genes[1], 1)], max_len=1)
    assert sc.covered(genes)
