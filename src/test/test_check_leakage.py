"""Tests for the M7 leakage report (src/data/check_leakage.py).

The report must PASS for any assignment produced by build_splits (guarantee by construction) and
must FAIL for each deliberately planted leak.
"""

from __future__ import annotations

import json

import polars as pl
import pytest

from src.data import build_splits as bs
from src.data import check_leakage as cl
from src.test import _m7_fixtures as fx


def _manual_splits(assign: dict[str, str]) -> pl.DataFrame:
    """Hand-made split table whose cluster ids come from the real grouping (so clusters are whole)."""
    _, smiles = bs.load_drug_smiles(fx.nodes_df())
    ids, fps, _ = bs.morgan_fingerprints(smiles)
    pairs = [(ids[i], ids[j]) for i, j in bs.similar_pairs(fps, fx.THRESHOLD)]
    par = bs.parent_pairs(fx.edges_df(), set(fx.ALL_DRUGS))
    cluster_of, _ = bs.group_drugs(fx.ALL_DRUGS, pairs, par, [], "singleton")
    return pl.DataFrame(
        {
            "drug_id": fx.ALL_DRUGS,
            "split": [assign.get(d, "train") for d in fx.ALL_DRUGS],
            "cluster_id": [cluster_of[d] for d in fx.ALL_DRUGS],
            "seed": [42] * len(fx.ALL_DRUGS),
            "has_smiles": [d in fx.SMILES for d in fx.ALL_DRUGS],
            "forced_train": [False] * len(fx.ALL_DRUGS),
        }
    )


def _report(splits: pl.DataFrame, extra_train_edges=None, drop_label: str | None = None):
    nodes, train_edges = bs.build_train_subgraph(fx.nodes_df(), fx.edges_df(), splits)
    if extra_train_edges:
        extra = pl.DataFrame(extra_train_edges, schema=["from", "to", "label", "relation"], orient="row")
        train_edges = pl.concat([train_edges, extra])
    if drop_label:
        train_edges = train_edges.filter(pl.col("label") != drop_label)
    return cl.check_leakage(splits, nodes, train_edges, full_edges_df=fx.edges_df(), threshold=fx.THRESHOLD)


GOOD = {
    "DRG:nicotine": "test",  # nicotine + triethylamine are one cluster (PARENT), keep them together
    "DRG:triethylamine": "test",
    "DRG:cyclohexane": "cal",
    "DRG:caffeine": "cal",  # chain 2 entirely in cal
    "DRG:theophylline": "cal",
    "DRG:theobromine": "cal",
}


def test_report_passes_on_a_clean_split():
    report = _report(_manual_splits(GOOD))
    assert report["passed"], json.dumps(report["checks"], indent=2)
    assert report["checks"]["max_tanimoto"]["test_vs_train"]["max_similarity"] < fx.THRESHOLD
    assert report["checks"]["parent_edges_do_not_bridge"]["n_parent_edges_total"] == 1
    assert report["n_drugs"]["test"] == 2 and report["n_drugs"]["cal"] == 4


@pytest.mark.parametrize("seed", [1, 2, 3, 42])
def test_report_passes_for_every_build_splits_output(seed):
    splits, _ = bs.build_splits(fx.nodes_df(), fx.edges_df(), threshold=fx.THRESHOLD, seed=seed)
    nodes, train_edges = bs.build_train_subgraph(fx.nodes_df(), fx.edges_df(), splits)
    report = cl.check_leakage(splits, nodes, train_edges, full_edges_df=fx.edges_df(), threshold=fx.THRESHOLD)
    assert report["passed"], json.dumps(report["checks"], indent=2)


def test_report_fails_when_look_alikes_are_split():
    # methyl salicylate in test while salicylic acid (similarity 0.54) stays in train
    assign = {**GOOD, "DRG:methylsal": "test"}
    report = _report(_manual_splits(assign))
    c = report["checks"]
    assert not report["passed"]
    assert not c["max_tanimoto"]["passed"]
    assert c["max_tanimoto"]["test_vs_train"]["max_similarity"] >= fx.THRESHOLD
    assert not c["clusters_not_split"]["passed"]  # the chain now spans two splits


def test_report_fails_when_a_heldout_drug_keeps_a_drg_dis_edge():
    report = _report(_manual_splits(GOOD), extra_train_edges=[("DRG:cyclohexane", "DIS:d1", "DRG-DIS", "INDICATION")])
    assert not report["checks"]["no_drg_dis_for_heldout"]["passed"]
    assert report["checks"]["no_drg_dis_for_heldout"]["n_leaking_edges"] == 1
    assert not report["passed"]


def test_report_fails_when_a_parent_edge_bridges_train_and_heldout():
    assign = {**GOOD, "DRG:triethylamine": "train"}  # parent of nicotine (test) is now in train
    report = _report(_manual_splits(assign))
    assert not report["checks"]["parent_edges_do_not_bridge"]["passed"]
    assert report["checks"]["parent_edges_do_not_bridge"]["n_parent_edges_bridging_train_and_heldout"] == 1


def test_report_fails_when_something_other_than_drg_dis_was_stripped():
    report = _report(_manual_splits(GOOD), drop_label="DRG-GEN")
    c = report["checks"]["only_drg_dis_removed"]
    assert not c["passed"]
    assert "DRG-GEN" in c["edges_removed_by_label"]


def test_relation_types_on_heldout_edges_are_reported():
    report = _report(_manual_splits(GOOD))
    rel = report["relation_types_on_edges_touching_heldout_drugs"]
    assert "DRG-GEN:TARGETS" in rel and "DRG-DRG:PARENT" in rel
    assert not any(k.startswith("DRG-DIS") for k in rel)  # all stripped for held-out drugs


def test_cli_writes_report_and_sets_exit_code(tmp_path):
    splits = _manual_splits(GOOD)
    nodes, train_edges = bs.build_train_subgraph(fx.nodes_df(), fx.edges_df(), splits)
    (tmp_path / "train").mkdir()
    (tmp_path / "full").mkdir()
    splits.write_parquet(tmp_path / "splits.parquet")
    nodes.write_parquet(tmp_path / "train" / "nodes.parquet")
    train_edges.write_parquet(tmp_path / "train" / "edges.parquet")
    fx.nodes_df().write_parquet(tmp_path / "full" / "nodes.parquet")
    fx.edges_df().write_parquet(tmp_path / "full" / "edges.parquet")
    out = tmp_path / "report.json"
    argv = [
        "--splits", str(tmp_path / "splits.parquet"),
        "--train-subgraph", str(tmp_path / "train"),
        "--subgraph-dir", str(tmp_path / "full"),
        "--threshold", str(fx.THRESHOLD),
        "--out-json", str(out),
    ]
    assert cl.main(argv) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["passed"] is True

    bad = _manual_splits({**GOOD, "DRG:methylsal": "test"})
    bad.write_parquet(tmp_path / "splits.parquet")
    assert cl.main(argv) == 1


def test_dec013_flags_surviving_heldout_indication_phe_bpo_and_accidental_contra_drop():
    splits = _manual_splits(GOOD)
    leak_report = _report(splits, extra_train_edges=[("DRG:cyclohexane", "HP:1", "DRG-PHE", "INDICATION")])
    assert not leak_report["passed"]
    assert not leak_report["checks"]["no_extra_indication_for_heldout"]["passed"]
    assert leak_report["checks"]["no_extra_indication_for_heldout"]["leaking_relations"] == {"DRG-PHE:INDICATION": 1}

    # Accidentally dropping DRG-PHE:CONTRAINDICATION from train_subgraph must fail only_drg_dis_removed
    extra = pl.DataFrame(
        [("DRG:cyclohexane", "HP:2", "DRG-PHE", "CONTRAINDICATION")],
        schema=["from", "to", "label", "relation"],
        orient="row",
    ).with_columns(pl.lit(False).alias("undirected"), pl.lit("{}").alias("properties"))
    full = pl.concat([fx.edges_df(), extra.select(fx.edges_df().columns)])
    nodes, clean_train = bs.build_train_subgraph(fx.nodes_df(), full, splits)
    bad_train = clean_train.filter(~((pl.col("label") == "DRG-PHE") & (pl.col("relation") == "CONTRAINDICATION")))
    rep = cl.check_leakage(splits, nodes, bad_train, full_edges_df=full, threshold=fx.THRESHOLD)
    assert not rep["passed"]
    assert not rep["checks"]["only_drg_dis_removed"]["passed"]
