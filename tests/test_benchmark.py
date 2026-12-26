"""the benchmark: contract, precedence rule, external mapping, splits, matching and leakage checks."""

from __future__ import annotations

import json
import shutil

import numpy as np
import polars as pl
import pytest

from polarity.core import schemas
from polarity.data import build, features, inputs, leakage, matching, splits
from polarity.data.mock import build_mock_benchmark, make_mock_raw


@pytest.fixture(scope="module")
def mock_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("mock")
    build_mock_benchmark(d)
    return d


# ----------------------------------------------------------------------------- precedence


@pytest.mark.parametrize(
    "tiers,expected",
    [
        ({"indication"}, "indication"),
        ({"indication", "contraindication_abs"}, "dual_polarity_overlap"),
        ({"indication", "withdrawn"}, "dual_polarity_overlap"),
        ({"indication", "warning_boxed"}, "dual_polarity_overlap"),
        ({"indication", "adr_signal"}, "indication"),  # auxiliary signal never overrides
        ({"contraindication_rel", "contraindication_abs"}, "contraindication_abs"),
        ({"withdrawn", "contraindication_rel"}, "withdrawn"),
        ({"warning_boxed", "adr_signal"}, "warning_boxed"),
        ({"adr_signal"}, "adr_signal"),
        (set(), "unknown"),
        ({"unknown"}, "unknown"),
    ],
)
def test_resolve_tier(tiers, expected):
    assert schemas.resolve_tier(tiers) == expected


def test_resolve_label_rows_merges_sources():
    rows = pl.DataFrame(
        {"drug_id": ["D1", "D1", "D2"], "disease_id": ["X", "X", "X"],
         "tier": ["indication", "withdrawn", "contraindication_rel"], "source": ["A", "B", "C"]}
    )
    out = inputs.resolve_label_rows(rows).sort("drug_id")
    assert out["tier"].to_list() == ["dual_polarity_overlap", "contraindication_rel"]
    assert out["source"].to_list()[0] == "A|B"


# ----------------------------------------------------------------------------- external mapping


def test_map_external_labels_by_id_name_inchikey_and_xref():
    nodes = pl.DataFrame(
        {
            "id": ["CHEMBL1", "CHEMBL2", "MONDO_1", "MONDO_2"],
            "label": ["DRG", "DRG", "DIS", "DIS"],
            "properties": [
                json.dumps({"name": "Aspirin", "inchi_key": "AAA"}),
                json.dumps({"name": "Warfarin", "synonyms": ["Coumadin"]}),
                json.dumps({"name": "Gout", "xrefs": ["UMLS:C0018099"]}),
                json.dumps({"name": "Asthma"}),
            ],
        }
    )
    raw = pl.DataFrame(
        {
            "drug_name": ["aspirin", "COUMADIN", "nonexistent", None, None],
            "drug_inchikey": [None, None, None, "aaa", None],
            "drug_chembl": [None, None, None, None, "CHEMBL1"],
            "disease_name": ["asthma", "Gout", "Gout", None, "Asthma"],
            "disease_cui": [None, None, None, "C0018099", None],
        }
    )
    out, stats = inputs.map_external_labels(raw, nodes, source="T", tier="contraindication_rel")
    got = {(r["drug_id"], r["disease_id"]) for r in out.iter_rows(named=True)}
    assert got == {("CHEMBL1", "MONDO_2"), ("CHEMBL2", "MONDO_1"), ("CHEMBL1", "MONDO_1")}
    assert stats["unmapped_drug"] == 1 and stats["mapped"] == 4
    assert set(out["tier"]) == {"contraindication_rel"}


def test_map_external_labels_rejects_unknown_tier():
    with pytest.raises(ValueError):
        inputs.map_external_labels(pl.DataFrame({"drug_id": ["a"]}), pl.DataFrame(
            {"id": [], "label": [], "properties": []}, schema={"id": pl.Utf8, "label": pl.Utf8, "properties": pl.Utf8}),
            source="x", tier="nonsense")


# ----------------------------------------------------------------------------- built benchmark


def test_mock_has_200_nodes_and_valid_contract(mock_dir):
    counts = schemas.validate_benchmark_dir(mock_dir)
    assert counts["nodes.parquet"] == 200
    assert all(n > 0 for n in counts.values())


def test_manifest_hashes_verify_and_detect_tampering(mock_dir, tmp_path):
    assert all(build.verify_manifest(mock_dir).values())
    copy = tmp_path / "copy"
    shutil.copytree(mock_dir, copy)
    labels = pl.read_parquet(copy / "labels_safety.parquet").head(10)
    labels.write_parquet(copy / "labels_safety.parquet")
    assert not build.verify_manifest(copy)["labels_safety.parquet"]


def test_build_is_deterministic(mock_dir, tmp_path):
    other = tmp_path / "again"
    build_mock_benchmark(other)
    a = json.loads((mock_dir / "manifest.json").read_text())["files"]
    b = json.loads((other / "manifest.json").read_text())["files"]
    for f in ("labels_safety.parquet", "matched_pairs.parquet", "nodes.parquet"):
        assert a[f]["sha256"] == b[f]["sha256"]


def test_all_leakage_checks_pass(mock_dir):
    res = leakage.check_benchmark_dir(mock_dir)
    leakage.assert_all_pass(res)
    assert "cold_drug_tanimoto_drug_disjoint" in res and "double_cold_unseen_drugs_and_diseases" in res


def test_triples_policy(mock_dir):
    t = pl.read_parquet(mock_dir / "triples.parquet")
    assert not set(t["relation"]) & {"INDICATION", "CONTRAINDICATION"}
    assert t.filter(pl.col("is_drug_drug")).height > 0
    # symmetric GEN-GEN edges were stored both ways: exactly one orientation is flagged inverse
    gg = t.filter(pl.col("relation") == "INTERACTS_WITH")
    assert gg.filter(pl.col("is_inverse")).height > 0
    assert gg.filter(pl.col("is_inverse") & (pl.col("head_id") < pl.col("tail_id"))).height == 0
    assert set(t.filter(pl.col("relation") == "INHIBITOR")["edge_polarity"]) == {-1}
    assert set(t.filter(pl.col("relation") == "AGONIST")["edge_polarity"]) == {1}


def test_dual_polarity_pairs_stay_out_of_matched_pairs(mock_dir):
    labels = pl.read_parquet(mock_dir / "labels_safety.parquet")
    matched = pl.read_parquet(mock_dir / "matched_pairs.parquet")
    dual = set(
        labels.filter(pl.col("tier") == "dual_polarity_overlap").select("drug_id", "disease_id").iter_rows()
    )
    assert dual
    used = set(matched.select("harm_drug_id", "disease_id").iter_rows()) | set(
        matched.select("benefit_drug_id", "disease_id").iter_rows()
    )
    assert not dual & used


def test_matched_pairs_respect_caliper_and_partition(mock_dir):
    manifest = json.loads((mock_dir / "manifest.json").read_text())
    m = pl.read_parquet(mock_dir / "matched_pairs.parquet")
    assert m.height > 0
    for name, info in manifest["matching"].items():
        cal = info["caliper_used"]["degree"]
        sub = m.filter(pl.col("split_name") == name)
        if sub.height:
            assert sub["train_degree_diff"].max() <= cal + 1e-9
    assert set(m["split_partition"]) <= {"val", "cal", "test"}
    assert set(m["degree_bin"]) <= {"low", "mid", "high"}
    # no pair uses a benefit drug twice for the same disease/partition/split
    assert m.group_by("split_name", "split_partition", "disease_id", "benefit_drug_id").len()["len"].max() == 1


def test_rare_disease_flag_matches_definition(mock_dir):
    labels = pl.read_parquet(mock_dir / "labels_safety.parquet")
    feats = pl.read_parquet(mock_dir / "disease_features.parquet")
    n_ind = dict(labels.filter(pl.col("tier") == "indication").group_by("disease_id").len().iter_rows())
    for d, rare in feats.select("disease_id", "is_rare_disease").iter_rows():
        assert rare == (n_ind.get(d, 0) < schemas.RARE_DISEASE_MAX_INDICATIONS)


def test_feature_tables(mock_dir):
    d = pl.read_parquet(mock_dir / "drug_features.parquet")
    assert d.filter(pl.col("has_structure")).height == d.height
    fp = features.unpack_fp_b64(d["morgan_fp_1024_b64"][0])
    assert fp.shape == (1024,) and set(np.unique(fp)) <= {0, 1}
    assert d["target_action_indices"].list.len().min() >= 1
    vocab = json.loads((mock_dir / "target_vocab.json").read_text())
    assert d["target_action_indices"].list.max().max() < len(vocab)
    assert set(d["atc_l2"].drop_nulls()) and all(len(a) == 3 for a in d["atc_l2"].drop_nulls())


def test_leakage_check_catches_injected_overlap(mock_dir, tmp_path):
    bad = tmp_path / "bad"
    shutil.copytree(mock_dir, bad)
    labels = pl.read_parquet(bad / "labels_safety.parquet")
    drug = labels.filter(pl.col("split_cold_drug_tanimoto") == "test")["drug_id"][0]
    # put one train-partition row for a drug that is also held out -> cold-start leak
    leaked = labels.filter(pl.col("drug_id") == drug).head(1).with_columns(
        pl.lit("train").alias("split_cold_drug_tanimoto"), pl.lit("MONDO_LEAK").alias("disease_id")
    )
    pl.concat([labels, leaked]).write_parquet(bad / "labels_safety.parquet")
    res = leakage.check_benchmark_dir(bad)
    assert not res["cold_drug_tanimoto_drug_disjoint"]["pass"]
    with pytest.raises(AssertionError):
        leakage.assert_all_pass(res)


# ----------------------------------------------------------------------------- split primitives


def test_tanimoto_pairs_match_bruteforce():
    rng = np.random.default_rng(1)
    base = (rng.random((6, 64)) < 0.3).astype(np.uint8)
    bits = np.vstack([base, base[:2] ^ (rng.random((2, 64)) < 0.05).astype(np.uint8)])
    got = set(splits.tanimoto_pairs(bits, 0.6))
    want = set()
    for i in range(len(bits)):
        for j in range(i + 1, len(bits)):
            inter = int((bits[i] & bits[j]).sum())
            union = int((bits[i] | bits[j]).sum())
            if union and inter / union >= 0.6:
                want.add((i, j))
    assert got == want and want  # non-trivial


def test_assign_groups_never_splits_a_group_and_balances():
    group_of = {f"d{i}": f"g{i % 25}" for i in range(500)}
    part = splits.assign_groups(group_of, {}, seed=3)
    for g in set(group_of.values()):
        assert len({part[d] for d, gg in group_of.items() if gg == g}) == 1
    frac = {p: sum(1 for v in part.values() if v == p) / 500 for p in schemas.PARTITIONS}
    for p, f in schemas.PARTITION_FRACTIONS.items():
        assert abs(frac[p] - f) < 0.08, (p, frac)


def test_assign_groups_forces_listed_items_to_train():
    part = splits.assign_groups({"a": "g1", "b": "g1", "c": "g2"}, {}, seed=0, forced_train=["b"])
    assert part["b"] == "train"


def test_warm_partition_fractions_and_determinism():
    pairs = [(f"d{i}", f"x{i % 7}") for i in range(1000)]
    a = splits.warm_partition(pairs, seed=1)
    assert a == splits.warm_partition(pairs, seed=1)
    assert a != splits.warm_partition(pairs, seed=2)
    counts = {p: sum(1 for v in a.values() if v == p) for p in schemas.PARTITIONS}
    assert counts == {"train": 600, "val": 100, "cal": 100, "test": 200}


def test_tanimoto_groups_tighten_when_one_component_dominates():
    rng = np.random.default_rng(0)
    proto = (rng.random(256) < 0.3).astype(np.uint8)
    ids = [f"d{i}" for i in range(40)]
    bits = np.vstack([proto ^ (rng.random(256) < (0.02 + 0.02 * (i % 6))).astype(np.uint8) for i in range(40)])
    groups, info = splits.tanimoto_groups(ids, bits, set(ids), threshold=0.6)
    assert info["max_component_fraction"] < splits.MAX_COMPONENT_FRACTION
    assert info["threshold_used"] > 0.6


def test_target_atc_falls_back_to_primary_target_without_atc():
    ids = [f"d{i}" for i in range(8)]
    targets = {d: {f"g{i % 4}": 1} for i, d in enumerate(ids)}
    groups, info = splits.target_atc_groups(ids, {}, targets)
    assert info["grouping_source"] == "primary_target"
    assert groups["d0"] == groups["d4"] != groups["d1"]


# ----------------------------------------------------------------------------- matching


def test_matching_yield_fallback_relaxes_target_then_degree():
    rows = []
    for k in range(20):
        rows.append((f"B{k}", "D1", "indication", "test"))
        rows.append((f"H{k}", "D1", "withdrawn", "test"))
    labels = pl.DataFrame(rows, schema=["drug_id", "disease_id", "tier", "split_cold_drug_tanimoto"], orient="row")
    # strict calipers admit nothing: degrees differ a lot and target counts differ by 9
    degree = {**{f"B{k}": 100 for k in range(20)}, **{f"H{k}": 2 for k in range(20)}}
    tcount = {**{f"B{k}": 10 for k in range(20)}, **{f"H{k}": 1 for k in range(20)}}
    m, info = matching.build_matched_pairs_for_split(
        labels, split_name="cold_drug_tanimoto", degree=degree, target_counts=tcount,
        drug_targets={}, disease_genes={}, rare_diseases=set(), deg_caliper=0.5, target_caliper=2,
        min_test_pairs=5,
    )
    assert len(info["fallbacks"]) == 2 and info["caliper_used"]["degree"] == 1.0 and info["caliper_used"]["target_count"] is None
    assert m.height == 0 and not info["yield_ok"]  # even relaxed calipers cannot match 100 vs 2


def test_matching_prefers_closest_degree_and_flags_reachability():
    labels = pl.DataFrame(
        [("B1", "D", "indication", "test"), ("B2", "D", "indication", "test"), ("H", "D", "contraindication_abs", "test")],
        schema=["drug_id", "disease_id", "tier", "split_warm"], orient="row",
    )
    m, _ = matching.build_matched_pairs_for_split(
        labels, split_name="warm", degree={"B1": 3, "B2": 30, "H": 31}, target_counts={},
        drug_targets={"H": {1, 2}}, disease_genes={"D": {2, 9}}, rare_diseases={"D"},
        deg_caliper=2.0, target_caliper=None, min_test_pairs=1,
    )
    assert m.height == 1
    row = m.row(0, named=True)
    assert row["benefit_drug_id"] == "B2" and row["is_reachable_but_invalid"] and row["is_rare_disease"]


def test_split_local_degree_counts_only_train_labels():
    labels = pl.DataFrame(
        [("A", "D1", "indication", "train"), ("A", "D2", "contraindication_abs", "test"),
         ("B", "D1", "indication", "test")],
        schema=["drug_id", "disease_id", "tier", "split_warm"], orient="row",
    )
    deg = matching.split_local_degree({"A": 5, "B": 2}, labels, "split_warm")
    assert deg == {"A": 6, "B": 2}


def test_mock_raw_is_reproducible():
    a, b = make_mock_raw(5), make_mock_raw(5)
    assert a.edges.equals(b.edges) and a.nodes.equals(b.nodes)


def test_a_file_missing_from_the_release_counts_as_not_matching(mock_dir, tmp_path):
    copy = tmp_path / "copy"
    shutil.copytree(mock_dir, copy)
    (copy / "labels_safety.parquet").unlink()
    res = build.verify_manifest(copy)
    assert res["labels_safety.parquet"] is False and res["nodes.parquet"] is True
