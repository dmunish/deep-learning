"""Tests for ``src/data/build_matched_pairs.py`` (M7 matched-pair probe)."""

from __future__ import annotations

import json

import polars as pl
import pytest

from src.data import build_matched_pairs as bmp
from src.eval.run import drug_degrees_from_edges, matched_pairs_for_tier

DEG = {"h": 100, "b_near": 90, "b_far": 1, "b_half": 199, "b_over": 202}


def tgt(**kw: set[str]) -> dict[str, frozenset[str]]:
    return {k: frozenset(v) for k, v in kw.items()}


# ----------------------------------------------------------------------- match_disease


def test_picks_benefit_drug_with_similar_degree():
    pairs, unmatched = bmp.match_disease("D", ["b_near", "b_far"], ["h"], DEG, {}, {})
    assert unmatched == []
    assert [(p["benefit_drug_id"], p["harm_drug_id"]) for p in pairs] == [("b_near", "h")]
    assert pairs[0]["log2_degree_gap"] < 1.0


def test_harm_drug_without_a_close_benefit_drug_stays_unmatched():
    pairs, unmatched = bmp.match_disease("D", ["b_far"], ["h"], DEG, {}, {})
    assert pairs == []
    assert unmatched == ["h"]


def test_gap_limit_is_inclusive_at_exactly_a_factor_of_two():
    # (1 + 199) / (1 + 100) = 1.98 is inside the factor of 2; (1 + 202) / (1 + 100) = 2.01 is outside
    assert bmp.match_disease("D", ["b_half"], ["h"], DEG, {}, {}, max_log2_gap=1.0)[0]
    assert not bmp.match_disease("D", ["b_over"], ["h"], DEG, {}, {}, max_log2_gap=1.0)[0]
    exact = {"h": 9, "b": 19}  # (1 + 19) / (1 + 9) == 2.0 exactly
    assert bmp.match_disease("D", ["b"], ["h"], exact, {}, {}, max_log2_gap=1.0)[0]


def test_shared_pharmacological_target_beats_a_closer_degree():
    degrees = {"h": 100, "b_close": 100, "b_target": 150}
    targets = tgt(h={"G1"}, b_target={"G1", "G2"})
    pairs, _ = bmp.match_disease("D", ["b_close", "b_target"], ["h"], degrees, targets, {})
    assert pairs[0]["benefit_drug_id"] == "b_target"
    assert pairs[0]["match_level"] == "target"
    assert pairs[0]["n_shared_targets"] == 1
    assert pairs[0]["target_jaccard"] == pytest.approx(1 / 2)


def test_no_shared_target_is_labelled_degree_level():
    pairs, _ = bmp.match_disease("D", ["b_near"], ["h"], DEG, tgt(h={"G1"}, b_near={"G2"}), {})
    assert pairs[0]["match_level"] == "degree"
    assert pairs[0]["n_shared_targets"] == 0
    assert pairs[0]["target_jaccard"] == 0.0


def test_higher_target_overlap_wins_between_two_target_matches():
    degrees = {"h": 50, "b1": 50, "b2": 50}
    targets = tgt(h={"G1", "G2"}, b1={"G1", "G9", "G8", "G7"}, b2={"G1", "G2"})
    pairs, _ = bmp.match_disease("D", ["b1", "b2"], ["h"], degrees, targets, {})
    assert pairs[0]["benefit_drug_id"] == "b2"


def test_same_drug_type_is_preferred_when_everything_else_is_equal():
    degrees = {"h": 50, "b_protein": 50, "b_small": 50}
    types = {"h": "Small molecule", "b_protein": "Protein", "b_small": "Small molecule"}
    pairs, _ = bmp.match_disease("D", ["b_protein", "b_small"], ["h"], degrees, {}, types)
    assert pairs[0]["benefit_drug_id"] == "b_small"
    assert pairs[0]["same_drug_type"] is True


def test_benefit_drug_is_not_reused_when_another_one_fits():
    degrees = {"h1": 50, "h2": 50, "b1": 50, "b2": 50}
    pairs, _ = bmp.match_disease("D", ["b1", "b2"], ["h1", "h2"], degrees, {}, {})
    assert {p["benefit_drug_id"] for p in pairs} == {"b1", "b2"}
    assert not any(p["benefit_reused"] for p in pairs)


def test_reuse_is_allowed_but_flagged_when_there_is_no_other_choice():
    degrees = {"h1": 50, "h2": 50, "b1": 50}
    pairs, _ = bmp.match_disease("D", ["b1"], ["h1", "h2"], degrees, {}, {})
    assert [p["benefit_drug_id"] for p in pairs] == ["b1", "b1"]
    assert sorted(p["benefit_reused"] for p in pairs) == [False, True]


def test_harm_drug_with_fewest_options_is_matched_first():
    # h_scarce (degree 8) can only use b1 (12); b2 (24) is more than 2x away. h_many (17) can use
    # either, and b1 is its closer one. Matching h_many first would take b1 and force h_scarce into
    # a reuse; matching the scarce one first leaves b2 for h_many.
    degrees = {"h_scarce": 8, "h_many": 17, "b1": 12, "b2": 24}
    pairs, unmatched = bmp.match_disease("D", ["b1", "b2"], ["h_scarce", "h_many"], degrees, {}, {})
    got = {p["harm_drug_id"]: p["benefit_drug_id"] for p in pairs}
    assert got == {"h_scarce": "b1", "h_many": "b2"}
    assert unmatched == []
    assert not any(p["benefit_reused"] for p in pairs)


def test_a_shared_target_is_worth_more_than_avoiding_a_reuse():
    # h1 (10) can only use b_t (12), so b_t is taken first. h2 (17) shares a target with b_t and
    # could also use the unused b_free (24). Target match comes first: h2 reuses b_t, flagged.
    degrees = {"h1": 10, "h2": 17, "b_t": 12, "b_free": 24}
    targets = tgt(h2={"G1"}, b_t={"G1"})
    pairs, _ = bmp.match_disease("D", ["b_t", "b_free"], ["h1", "h2"], degrees, targets, {})
    got = {p["harm_drug_id"]: (p["benefit_drug_id"], p["match_level"], p["benefit_reused"]) for p in pairs}
    assert got == {"h1": ("b_t", "degree", False), "h2": ("b_t", "target", True)}


def test_same_inputs_give_the_same_pairs_and_the_seed_breaks_ties():
    degrees = {"h": 50, **{f"b{i}": 50 for i in range(8)}}
    benefits = [f"b{i}" for i in range(8)]
    run = lambda seed: bmp.match_disease("D", benefits, ["h"], degrees, {}, {}, seed=seed)[0][0]["benefit_drug_id"]
    assert run(42) == run(42)
    assert len({run(s) for s in range(1, 20)}) > 1


def test_a_drug_is_never_paired_with_itself():
    pairs, unmatched = bmp.match_disease("D", ["x"], ["x"], {"x": 5}, {}, {})
    assert pairs == [] and unmatched == ["x"]


# ----------------------------------------------------------------------- targets / types


def edges_for(degree: dict[str, int], gen: list[tuple[str, str, str]] = ()) -> pl.DataFrame:
    rows = []
    for drug, n in degree.items():
        rows += [{"from": drug, "to": f"PHE_{drug}_{i}", "label": "DRG-PHE", "relation": "X"} for i in range(n)]
    rows += [{"from": d, "to": g, "label": "DRG-GEN", "relation": rel} for d, g, rel in gen]
    return pl.DataFrame(rows, schema={"from": pl.Utf8, "to": pl.Utf8, "label": pl.Utf8, "relation": pl.Utf8})


def test_metabolism_and_transport_relations_are_not_targets():
    e = edges_for(
        {},
        gen=[
            ("d1", "G_target", "INHIBITOR"),
            ("d1", "G_cyp", "ENZYME"),
            ("d1", "G_pump", "TRANSPORTER"),
            ("d1", "G_carrier", "CARRIER"),
            ("d2", "G_x", "ANTAGONIST"),
            ("outside", "G_y", "TARGET"),
        ],
    )
    got = bmp.pharmacological_targets(e, {"d1", "d2"})
    assert got == {"d1": frozenset({"G_target"}), "d2": frozenset({"G_x"})}


def test_drug_types_reads_the_type_property_and_skips_missing():
    nodes = pl.DataFrame(
        {
            "id": ["a", "b", "c", "dis"],
            "label": ["DRG", "DRG", "DRG", "DIS"],
            "properties": [json.dumps({"type": "Small molecule"}), json.dumps({"name": "x"}), json.dumps({"type": "Protein"}), "{}"],
        }
    )
    assert bmp.drug_types(nodes) == {"a": "Small molecule", "c": "Protein"}


# ----------------------------------------------------------------------- end to end (synthetic)

# Disease D1 (tier-1 harm h1, h2 in test; benefit drugs b1..b3 in test, b_train in train).
# Disease D2 has harm but no benefit drug in test -> skipped. Disease D3 has benefit only -> skipped.
SPLIT = {"h1": "test", "h2": "test", "h_hub": "test", "b1": "test", "b2": "test", "b3": "test", "b_train": "train", "h_train": "train", "t2": "test"}
DEGREES = {"h1": 20, "h2": 400, "h_hub": 5000, "b1": 22, "b2": 380, "b3": 5, "b_train": 20, "h_train": 20, "t2": 20}
GEN = [("h1", "G1", "INHIBITOR"), ("b1", "G1", "ANTAGONIST"), ("h2", "G2", "ENZYME"), ("b2", "G2", "ENZYME")]


def synthetic():
    sets = pl.DataFrame(
        [
            ("D1", "b1", "benefit", 0), ("D1", "b2", "benefit", 0), ("D1", "b3", "benefit", 0), ("D1", "b_train", "benefit", 0),
            ("D1", "h1", "harm", 1), ("D1", "h2", "harm", 1), ("D1", "h_hub", "harm", 1), ("D1", "h_train", "harm", 1), ("D1", "t2", "harm", 2),
            ("D2", "h1", "harm", 1),
            ("D3", "b1", "benefit", 0),
        ],
        schema={"disease_id": pl.Utf8, "drug_id": pl.Utf8, "label": pl.Utf8, "tier": pl.Int8},
        orient="row",
    )
    splits = pl.DataFrame({"drug_id": list(SPLIT), "split": list(SPLIT.values())})
    edges = edges_for({k: max(v - sum(1 for g in GEN if g[0] == k), 0) for k, v in DEGREES.items()}, GEN)
    nodes = pl.DataFrame(
        {
            "id": ["D1", "D2", "D3", "G1", "G2", "h1", "b1"],
            "label": ["DIS", "DIS", "DIS", "GEN", "GEN", "DRG", "DRG"],
            "properties": [json.dumps({"name": n}) for n in ("Disease one", "Disease two", "Disease three")]
            + [json.dumps({"symbol": "GENE1"}), json.dumps({"symbol": "GENE2"})]
            + [json.dumps({"name": "HARMFUL", "type": "Small molecule"}), json.dumps({"name": "HELPFUL", "type": "Small molecule"})],
        }
    )
    return sets, splits, edges, nodes


def test_synthetic_fixture_has_the_degrees_the_tests_assume():
    _, splits, edges, _ = synthetic()
    assert drug_degrees_from_edges(edges, set(SPLIT)) == DEGREES


def test_end_to_end_pairs_stay_inside_the_split_and_the_tier():
    sets, splits, edges, nodes = synthetic()
    pairs, stats = bmp.build_matched_pairs(sets, splits, edges, nodes, split="test", tiers=(1,))
    got = {(r["harm_drug_id"], r["benefit_drug_id"]) for r in pairs.iter_rows(named=True)}
    assert got == {("h1", "b1"), ("h2", "b2")}  # h_hub has no benefit drug within 2x of degree 5000
    assert "b_train" not in pairs["benefit_drug_id"].to_list()
    assert "t2" not in pairs["harm_drug_id"].to_list() and "h_train" not in pairs["harm_drug_id"].to_list()
    assert set(pairs["tier"].to_list()) == {1} and set(pairs["split"].to_list()) == {"test"}
    assert stats["n_pairs"] == 2
    assert stats["n_harm_pairs_total"] == 3  # h1, h2, h_hub in D1; D2 has no benefit drug in test
    assert stats["n_unmatched_harm_pairs"] == 1
    assert stats["coverage"] == pytest.approx(2 / 3)
    # degrees before matching: harm h1=20, h2=400, h_hub=5000 / benefit b1=22, b2=380, b3=5 (b_train is outside the split)
    assert stats["median_degree_harm_all"] == 400.0 and stats["median_degree_benefit_all"] == 22.0
    assert stats["median_degree_harm_unmatched"] == 5000.0
    assert stats["n_diseases_with_pairs"] == 1 and stats["n_diseases_eligible"] == 1


def test_end_to_end_match_levels_use_pharmacological_targets_only():
    sets, splits, edges, nodes = synthetic()
    pairs, stats = bmp.build_matched_pairs(sets, splits, edges, nodes)
    level = {r["harm_drug_id"]: r["match_level"] for r in pairs.iter_rows(named=True)}
    assert level == {"h1": "target", "h2": "degree"}  # h2/b2 share only an ENZYME gene
    assert stats["n_pairs_target_level"] == 1 and stats["n_pairs_degree_level"] == 1


def test_tier_two_pairs_are_built_only_when_asked():
    sets, splits, edges, nodes = synthetic()
    p2, _ = bmp.build_matched_pairs(sets, splits, edges, nodes, tiers=(2,))
    assert p2["harm_drug_id"].to_list() == ["t2"] and p2["tier"].to_list() == [2]
    both, _ = bmp.build_matched_pairs(sets, splits, edges, nodes, tiers=(1, 2))
    assert sorted(set(both["tier"].to_list())) == [1, 2]


def test_output_is_what_the_m5_cli_reads():
    sets, splits, edges, nodes = synthetic()
    pairs, _ = bmp.build_matched_pairs(sets, splits, edges, nodes)
    pool = {d for d, s in SPLIT.items() if s == "test"}
    assert matched_pairs_for_tier(pairs, pool, 1) == {"D1": [("b1", "h1"), ("b2", "h2")]}
    assert matched_pairs_for_tier(pairs, pool, 2) is None
    assert list(pairs.columns) == list(bmp.PAIR_COLUMNS)


def test_build_is_deterministic():
    a = bmp.build_matched_pairs(*synthetic())[0]
    b = bmp.build_matched_pairs(*synthetic())[0]
    assert a.equals(b)
    assert bmp.content_sha256(a) == bmp.content_sha256(b)


def test_unknown_or_empty_split_raises():
    sets, splits, edges, nodes = synthetic()
    with pytest.raises(ValueError):
        bmp.build_matched_pairs(sets, splits, edges, nodes, split="nope")


def test_degree_only_accuracy_is_reported_and_close_to_one_half_for_matched_pairs():
    sets, splits, edges, nodes = synthetic()
    _, stats = bmp.build_matched_pairs(sets, splits, edges, nodes)
    # (h1=20, b1=22) benefit higher -> 1;  (h2=400, b2=380) harm higher -> 0
    assert stats["degree_only_accuracy"] == pytest.approx(0.5)
    assert stats["max_log2_degree_gap"] <= 1.0


def test_stats_have_no_pairs_when_nothing_matches():
    sets, splits, edges, nodes = synthetic()
    pairs, stats = bmp.build_matched_pairs(sets, splits, edges, nodes, max_log2_gap=0.0)
    assert pairs.height == 0
    assert stats["n_pairs"] == 0 and stats["coverage"] == 0.0
    assert stats["degree_only_accuracy"] is None and stats["matched_pairs_content_sha256"] is None


# ----------------------------------------------------------------------- review sample + CLI


def test_review_sample_has_names_shared_targets_and_blank_verdicts():
    sets, splits, edges, nodes = synthetic()
    pairs, _ = bmp.build_matched_pairs(sets, splits, edges, nodes)
    r = bmp.review_sample(pairs, nodes, edges, n=30)
    assert r.height == 2  # fewer pairs than n: everything is returned, none invented
    assert set(r["verdict"].to_list()) == {""} and set(r["note"].to_list()) == {""}
    row = r.filter(pl.col("harm_drug_id") == "h1").row(0, named=True)
    assert row["disease_name"] == "Disease one" and row["harm_drug_name"] == "HARMFUL" and row["benefit_drug_name"] == "HELPFUL"
    assert row["shared_targets"] == "GENE1" and row["match_level"] == "target"


def test_review_sample_balances_the_two_levels_when_both_are_plentiful():
    n = 40
    pairs = pl.DataFrame(
        {
            "disease_id": [f"D{i}" for i in range(n)],
            "benefit_drug_id": [f"b{i}" for i in range(n)],
            "harm_drug_id": [f"h{i}" for i in range(n)],
            "match_level": ["target" if i % 2 else "degree" for i in range(n)],
            "degree_benefit": [1] * n,
            "degree_harm": [1] * n,
        }
    )
    nodes = pl.DataFrame({"id": [], "label": [], "properties": []}, schema={"id": pl.Utf8, "label": pl.Utf8, "properties": pl.Utf8})
    edges = pl.DataFrame(schema={"from": pl.Utf8, "to": pl.Utf8, "label": pl.Utf8, "relation": pl.Utf8})
    r = bmp.review_sample(pairs, nodes, edges, n=30)
    assert r.height == 30
    assert r.group_by("match_level").len().sort("match_level")["len"].to_list() == [15, 15]


def test_cli_writes_parquet_stats_and_review_csv(tmp_path):
    sets, splits, edges, nodes = synthetic()
    sub = tmp_path / "train_subgraph"
    sub.mkdir()
    edges.write_parquet(sub / "edges.parquet")
    nodes.write_parquet(sub / "nodes.parquet")
    sets.write_parquet(tmp_path / "sets.parquet")
    splits.write_parquet(tmp_path / "splits.parquet")
    rc = bmp.main(
        [
            "--sets", str(tmp_path / "sets.parquet"),
            "--splits", str(tmp_path / "splits.parquet"),
            "--train-subgraph", str(sub),
            "--out", str(tmp_path / "pairs.parquet"),
            "--stats-json", str(tmp_path / "stats.json"),
            "--review-csv", str(tmp_path / "review.csv"),
        ]
    )
    assert rc == 0
    assert pl.read_parquet(tmp_path / "pairs.parquet").height == 2
    stats = json.loads((tmp_path / "stats.json").read_text(encoding="utf-8"))
    assert stats["n_pairs"] == 2 and stats["split"] == "test"
    assert pl.read_csv(tmp_path / "review.csv").height == 2
