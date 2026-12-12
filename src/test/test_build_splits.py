"""Tests for M7 splits (src/data/build_splits.py) on a small synthetic graph."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import polars as pl
import pytest

from src.data import build_splits as bs
from src.test import _m7_fixtures as fx


def _cluster_members(splits_df: pl.DataFrame) -> dict[str, set[str]]:
    out: dict[str, set[str]] = defaultdict(set)
    for d, c in splits_df.select(["drug_id", "cluster_id"]).iter_rows():
        out[c].add(d)
    return dict(out)


def _build(policy: str = "train_only", seed: int = 42, edges: pl.DataFrame | None = None):
    return bs.build_splits(
        fx.nodes_df(),
        fx.edges_df() if edges is None else edges,
        threshold=fx.THRESHOLD,
        seed=seed,
        no_smiles_policy=policy,
    )


def test_fixture_similarities_match_the_assumptions():
    """The chain really is A~B, B~C, A not~C (guards the other tests against silent drift)."""
    from rdkit import DataStructs

    _, smiles = bs.load_drug_smiles(fx.nodes_df())
    ids, fps, _ = bs.morgan_fingerprints(smiles)
    fp = dict(zip(ids, fps))
    sim = lambda a, b: DataStructs.TanimotoSimilarity(fp[a], fp[b])  # noqa: E731
    a, b, c = fx.CHAIN_1
    assert sim(a, b) >= fx.THRESHOLD and sim(b, c) >= fx.THRESHOLD and sim(a, c) < fx.THRESHOLD
    a, b, c = fx.CHAIN_2
    assert sim(a, b) >= fx.THRESHOLD and sim(b, c) >= fx.THRESHOLD and sim(a, c) < fx.THRESHOLD


def test_similarity_chain_is_one_cluster_and_unrelated_drugs_are_singletons():
    splits, stats = _build()
    clusters = _cluster_members(splits)
    by_drug = dict(splits.select(["drug_id", "cluster_id"]).iter_rows())
    assert len({by_drug[d] for d in fx.CHAIN_1}) == 1  # ends are not similar, still together
    assert len({by_drug[d] for d in fx.CHAIN_2}) == 1
    assert by_drug[fx.CHAIN_1[0]] != by_drug[fx.CHAIN_2[0]]
    assert clusters[by_drug["DRG:cyclohexane"]] == {"DRG:cyclohexane"}  # dissimilar to everything: a singleton
    assert clusters[by_drug[fx.CHAIN_1[0]]] == set(fx.CHAIN_1)
    assert stats["n_unparsable_smiles"] == 1


def test_parent_edge_merges_chemically_unrelated_drugs():
    splits, _ = _build()
    by_drug = dict(splits.select(["drug_id", "cluster_id"]).iter_rows())
    assert by_drug["DRG:nicotine"] == by_drug["DRG:triethylamine"]  # linked only by PARENT
    # a non-PARENT drug-drug relation does not merge anything
    assert by_drug["DRG:cyclohexane"] != by_drug["DRG:caffeine"]


def test_whole_clusters_never_span_splits():
    for seed in (1, 2, 3, 42):
        splits, _ = _build(seed=seed)
        spans = splits.group_by("cluster_id").agg(pl.col("split").n_unique().alias("n")).filter(pl.col("n") > 1)
        assert spans.height == 0


def test_no_smiles_policy_train_only():
    # biologic1 is a "salt" (PARENT child) of cyclohexane, which has a structure: they travel together
    extra = [("DRG:biologic1", "DRG:cyclohexane", "DRG-DRG", "PARENT")]
    for seed in range(8):
        splits = bs.build_splits(
            fx.nodes_df(), fx.edges_df(extra), threshold=fx.THRESHOLD, seed=seed, no_smiles_policy="train_only"
        )[0]
        d = {r["drug_id"]: r for r in splits.iter_rows(named=True)}
        assert d["DRG:biologic1"]["split"] == d["DRG:cyclohexane"]["split"]
        assert not d["DRG:biologic1"]["forced_train"] and not d["DRG:cyclohexane"]["forced_train"]
        # structure-less drugs with no structured relative can only ever be train, whatever the seed
        for drug in ("DRG:biologic2", fx.BAD_SMILES_DRUG):
            assert d[drug]["split"] == "train" and d[drug]["forced_train"] and not d[drug]["has_smiles"]
    _, stats = _build("train_only", edges=fx.edges_df(extra))
    assert stats["n_drugs_without_smiles"] == 3
    assert stats["n_forced_train_drugs"] == 2  # only the two isolated structure-less drugs


def test_no_smiles_policy_singleton_lets_them_be_assigned():
    splits, _ = _build("singleton")
    assert not splits["forced_train"].any()
    # across a few seeds at least one structure-less drug ends up held out
    held = {
        r["drug_id"]
        for seed in range(10)
        for r in _build("singleton", seed=seed)[0].iter_rows(named=True)
        if r["split"] != "train" and not r["has_smiles"]
    }
    assert held


def test_unknown_policy_raises():
    with pytest.raises(ValueError, match="no_smiles_policy"):
        bs.group_drugs(["a"], [], [], [], no_smiles_policy="nope")


def test_group_drugs_pure_union_find():
    cluster_of, forced = bs.group_drugs(
        ["a", "b", "c", "d", "e"],
        similar_id_pairs=[("a", "b"), ("b", "c")],
        linked_id_pairs=[("d", "e")],
        no_smiles_ids=["e"],
    )
    assert cluster_of["a"] == cluster_of["b"] == cluster_of["c"] != cluster_of["d"]
    assert cluster_of["d"] == cluster_of["e"]
    assert forced == set()  # d has a structure, so the {d, e} cluster is assignable
    assert cluster_of["a"] == "C00000"  # ordered by smallest member id
    _, forced = bs.group_drugs(["f", "g", "h"], [], [("f", "g")], no_smiles_ids=["f", "g"])
    assert forced == {"f", "g"}  # a cluster with no structured member is train-only
    assert "h" not in forced


def test_assign_splits_balance_determinism_and_forced():
    rng = np.random.default_rng(0)
    sizes = {f"C{i:03d}": int(rng.integers(1, 6)) for i in range(300)}
    forced = {"C000", "C001", "C002"}
    out = bs.assign_splits(sizes, forced, seed=42)
    assert all(out[c] == "train" for c in forced)
    assignable_total = sum(v for c, v in sizes.items() if c not in forced)
    for split, frac in zip(bs.SPLIT_NAMES, bs.DEFAULT_FRACTIONS):
        got = sum(v for c, v in sizes.items() if c not in forced and out[c] == split)
        assert abs(got / assignable_total - frac) < 0.02
    assert out == bs.assign_splits(sizes, forced, seed=42)  # deterministic
    assert out != bs.assign_splits(sizes, forced, seed=7)  # the seed matters


def test_assign_splits_rejects_bad_fractions():
    with pytest.raises(ValueError):
        bs.assign_splits({"C0": 1}, fractions=(0.5, 0.5, 0.5))
    with pytest.raises(ValueError):
        bs.assign_splits({"C0": 1}, fractions=(0.8, 0.2, 0.0))


def test_train_subgraph_strips_only_drg_dis_edges_of_heldout_drugs():
    splits, _ = _build()
    nodes, train_edges = bs.build_train_subgraph(fx.nodes_df(), fx.edges_df(), splits)
    held = set(splits.filter(pl.col("split").is_in(["cal", "test"]))["drug_id"].to_list())
    assert held, "fixture should put at least one drug in cal/test with seed 42"
    drg_dis = train_edges.filter(pl.col("label") == "DRG-DIS")
    assert not (set(drg_dis["from"].to_list()) & held)  # no held-out drug keeps a DRG-DIS edge
    train_drugs = set(splits.filter(pl.col("split") == "train")["drug_id"].to_list())
    assert set(drg_dis["from"].to_list()) == train_drugs  # train drugs keep all of theirs
    full = fx.edges_df()
    for label in ("DRG-GEN", "DRG-DRG"):  # nothing else is touched
        assert train_edges.filter(pl.col("label") == label).height == full.filter(pl.col("label") == label).height
    assert nodes.height == fx.nodes_df().height


def test_splits_table_schema_and_determinism():
    s1, st1 = _build()
    s2, st2 = _build()
    assert s1.columns == ["drug_id", "split", "cluster_id", "seed", "has_smiles", "forced_train"]
    assert s1.height == len(fx.ALL_DRUGS) and s1["drug_id"].n_unique() == s1.height
    assert set(s1["split"].to_list()) <= set(bs.SPLIT_NAMES)
    assert s1.equals(s2) and st1["splits_content_sha256"] == st2["splits_content_sha256"]
    # the seed matters: this tiny fixture has few clusters, so compare several seeds, not one pair
    hashes = {_build(seed=s)[1]["splits_content_sha256"] for s in range(1, 9)}
    assert len(hashes) > 1


def test_eligible_disease_counts():
    sets = pl.DataFrame(
        [
            ("X", "a", "benefit", 0), ("X", "b", "harm", 1), ("X", "c", "benefit", 0), ("X", "d", "harm", 1),
            ("Y", "a", "benefit", 0), ("Y", "e", "harm", 2),
        ],
        schema=["disease_id", "drug_id", "label", "tier"],
        orient="row",
    )
    drugs = {"a", "b", "c", "d", "e"}
    assert bs.eligible_diseases(sets, drugs, tier=1) == 1  # only X has tier-1 harm
    assert bs.eligible_diseases(sets, drugs, tier=2) == 1  # only Y has tier-2 harm
    assert bs.eligible_diseases(sets, drugs, tier=1, min_each=2) == 1
    assert bs.eligible_diseases(sets, {"a", "b"}, tier=1) == 1
    assert bs.eligible_diseases(sets, {"a", "b"}, tier=1, min_each=2) == 0


def test_dec013_strips_heldout_indication_like_edges_keeps_train_and_harm_phe():
    splits, _ = _build()
    held = sorted(splits.filter(pl.col("split").is_in(["cal", "test"]))["drug_id"].to_list())
    train_drugs = sorted(splits.filter(pl.col("split") == "train")["drug_id"].to_list())
    held_d, train_d = held[0], train_drugs[0]

    extra = pl.DataFrame(
        [
            {"from": held_d, "to": "HP_1", "label": "DRG-PHE", "relation": "INDICATION", "undirected": False, "properties": "{}"},
            {"from": held_d, "to": "HP_2", "label": "DRG-PHE", "relation": "OFF_LABEL_USE", "undirected": False, "properties": "{}"},
            {"from": held_d, "to": "GO_1", "label": "DRG-BPO", "relation": "INDICATION", "undirected": False, "properties": "{}"},
            {"from": held_d, "to": "HP_3", "label": "DRG-PHE", "relation": "CONTRAINDICATION", "undirected": False, "properties": "{}"},
            {"from": held_d, "to": "HP_4", "label": "DRG-PHE", "relation": "ASSOCIATED_WITH", "undirected": False, "properties": "{}"},
            {"from": train_d, "to": "HP_5", "label": "DRG-PHE", "relation": "INDICATION", "undirected": False, "properties": "{}"},
            {"from": train_d, "to": "GO_2", "label": "DRG-BPO", "relation": "INDICATION", "undirected": False, "properties": "{}"},
        ]
    )
    full_edges = pl.concat([fx.edges_df(), extra.select(fx.edges_df().columns)])
    _, train_edges = bs.build_train_subgraph(fx.nodes_df(), full_edges, splits)

    kept_tuples = set(train_edges.select(["from", "to", "label", "relation"]).iter_rows())
    assert (held_d, "HP_1", "DRG-PHE", "INDICATION") not in kept_tuples
    assert (held_d, "HP_2", "DRG-PHE", "OFF_LABEL_USE") not in kept_tuples
    assert (held_d, "GO_1", "DRG-BPO", "INDICATION") not in kept_tuples
    assert (held_d, "HP_3", "DRG-PHE", "CONTRAINDICATION") in kept_tuples
    assert (held_d, "HP_4", "DRG-PHE", "ASSOCIATED_WITH") in kept_tuples
    assert (train_d, "HP_5", "DRG-PHE", "INDICATION") in kept_tuples
    assert (train_d, "GO_2", "DRG-BPO", "INDICATION") in kept_tuples
