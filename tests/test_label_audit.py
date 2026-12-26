import json

import polars as pl
import pytest

from polarity.data import label_audit as L


def test_wilson_interval_contains_estimate():
    lo, hi = L.wilson(30, 100)
    assert lo < 0.3 < hi and L.wilson(0, 0) is None


def test_agreement_conditions_on_drug_coverage():
    labels = pl.DataFrame({"drug_id": ["a", "a", "b", "c"], "disease_id": ["x", "y", "x", "x"], "tier": ["contraindication_abs"] * 4})
    ref = pl.DataFrame({"drug_id": ["a", "b"], "disease_id": ["x", "z"]})
    r = L.agreement(labels, ref, ["contraindication_abs"])
    # c is not covered by the reference, so it is excluded from the denominator
    assert (r["n_pairs"], r["n_drug_covered"], r["n_agree"]) == (4, 3, 1)


def test_provenance_and_flag_agreement():
    edges = pl.DataFrame({"relation": ["CONTRAINDICATION", "CONTRAINDICATION", "INDICATION"],
                          "properties": ['{"sources":{"direct":["DRUG_CENTRAL"]}}'] * 2 + ['{"sources":{"direct":["A","B"]}}']})
    assert L.edge_sources(edges) == {"INDICATION": {"A": 1, "B": 1}, "CONTRAINDICATION": {"DRUG_CENTRAL": 2}}
    nodes = pl.DataFrame({"id": ["C1", "C2", "C3"], "label": ["DRG"] * 3,
                          "properties": ['{"has_been_withdrawn": true}', '{"has_been_withdrawn": true}', "{}"]})
    ot = pl.DataFrame({"chemblIds": [["C1"], ["C3"], ["C9"]], "warningType": ["Withdrawn"] * 3})
    r = L.flag_agreement(nodes, ot)["withdrawn"]
    assert (r["optimuskg"], r["open_targets_in_optimuskg"], r["both"]) == (2, 2, 1)  # C9 is not an OptimusKG drug


# ----------------------------------------------------------------------------- the SIDEKICK check (D6), a toy world worked out by hand
#
#   diseases X1 > X2 > X3 and X5 > X7 (parent > child). OptimusKG: D1 contraindicated in X1 and X3; D2 in X3; D3 in X4;
#   D2 and D4 are indicated for X5. SIDEKICK: D1-X1, D1-X2, D2-X5, D4-X5, D3-X6, D4-X7, and one row whose drug is unknown.


def _world():
    names = {"D1": "alpha", "D2": "beta", "D3": "gamma", "D4": "delta", "D5": "epsilon",
             **{f"X{i}": f"disease {i}" for i in (1, 2, 3, 4, 5, 6, 7)}}
    nodes = pl.DataFrame({"id": list(names), "label": [("DRG" if k.startswith("D") else "DIS") for k in names],
                          "properties": [json.dumps({"name": v}) for v in names.values()]})

    def e(label, rel, pairs):
        return [{"from": a, "to": b, "label": label, "relation": rel, "properties": "{}"} for a, b in pairs]

    both = {"relation_conflict": True, "relation_assertions": [{"relation": "INDICATION"}, {"relation": "CONTRAINDICATION"}]}
    edges = pl.DataFrame(e("DRG-DIS", "CONTRAINDICATION", [("D1", "X1"), ("D1", "X3"), ("D2", "X3"), ("D3", "X4")])
                         + e("DRG-DIS", "INDICATION", [("D2", "X5")])
                         + [{"from": "D4", "to": "X5", "label": "DRG-DIS", "relation": "INDICATION", "properties": json.dumps(both)}]
                         + e("DIS-DIS", "PARENT", [("X1", "X2"), ("X2", "X3"), ("X5", "X7")]))
    rows = [("D1", "X1", "contraindication_abs", "OPTIMUSKG|SIDEKICK"), ("D1", "X3", "contraindication_abs", "OPTIMUSKG"),
            ("D2", "X3", "contraindication_abs", "OPTIMUSKG"), ("D3", "X4", "contraindication_abs", "OPTIMUSKG"),
            ("D5", "X1", "contraindication_abs", "OPTIMUSKG"), ("D2", "X5", "dual_polarity_overlap", "OPTIMUSKG|SIDEKICK")]
    labels = pl.DataFrame(rows, schema=["drug_id", "disease_id", "tier", "source"], orient="row")
    raw = pl.DataFrame({"drug_name": ["alpha", "alpha", "beta", "delta", "gamma", "delta", "nobody"],
                        "disease_name": ["disease 1", "disease 2", "disease 5", "disease 5", "disease 6", "disease 7", "disease 1"]})
    return labels, nodes, edges, raw


def test_direction_one_counts_strict_lenient_and_coverage_levels():
    r, _ = L.sidekick_check(*_world())
    d1 = r["labels_in_sidekick"]
    assert (d1["all"]["strict"]["k"], d1["all"]["strict"]["n"]) == (1, 5)      # only D1-X1 is in SIDEKICK as written
    assert (d1["all"]["lenient"]["k"], d1["all"]["lenient"]["n"]) == (2, 5)    # D1-X3 matches through X2, one step from X3
    assert (d1["drug_covered"]["strict"]["k"], d1["drug_covered"]["strict"]["n"]) == (1, 4)  # D5 is not in SIDEKICK at all
    assert (d1["drug_covered"]["lenient"]["k"], d1["drug_covered"]["lenient"]["n"]) == (2, 4)
    assert (d1["drug_and_disease_covered"]["strict"]["n"], d1["drug_and_disease_covered"]["lenient"]["k"]) == (1, 1)
    lo, hi = d1["drug_covered"]["strict"]["ci95"]
    assert lo < 0.25 < hi


def test_lenient_means_one_step_only():
    labels, nodes, edges, _ = _world()
    labels = labels.with_columns(pl.lit("OPTIMUSKG").alias("source"))  # (the source-column consistency check is tested separately)
    # SIDEKICK holds D1-X3 only. X2 is one step from X3 and X1 is two steps: D1-X1 must not match leniently (strict 1, lenient 1);
    # whereas with D1-X2 held (one step from both X1 and X3) the lenient count grows
    one = pl.DataFrame({"drug_name": ["alpha"], "disease_name": ["disease 3"]})
    r, _ = L.sidekick_check(labels, nodes, edges, one)
    assert r["labels_in_sidekick"]["all"]["strict"]["k"] == 1 and r["labels_in_sidekick"]["all"]["lenient"]["k"] == 1
    two = pl.DataFrame({"drug_name": ["alpha"], "disease_name": ["disease 2"]})
    r, _ = L.sidekick_check(labels, nodes, edges, two)
    assert r["labels_in_sidekick"]["all"]["strict"]["k"] == 0 and r["labels_in_sidekick"]["all"]["lenient"]["k"] == 2


def test_direction_two_groups_and_the_conflict_list():
    r, conflicts = L.sidekick_check(*_world())
    d2 = r["sidekick_pairs_in_optimuskg"]
    assert d2["pairs"] == 6 and r["linking"]["unmapped_drug"] == 1
    assert d2["groups"] == {"contraindicated_in_optimuskg": 1, "conflict_strict": 2, "contraindicated_lenient_only": 1,
                            "conflict_lenient_only": 1, "new": 1}
    cov = d2["drug_has_optimuskg_contraindications"]  # D4 has no OptimusKG contraindication: OptimusKG could not have confirmed it
    assert cov["pairs"] == 4 and (cov["found_strict"]["k"], cov["found_lenient"]["k"]) == (1, 2)
    assert sorted(zip(conflicts["drug_name"], conflicts["disease_name"], conflicts["release_tier"], conflicts["optimuskg_marks_both"])) == [
        ("beta", "disease 5", "dual_polarity_overlap", "false"), ("delta", "disease 5", "", "true")]
    sc = d2["strict_conflicts"]  # delta-disease 5 is one of the pairs OptimusKG itself marks as both; the release has no row for it here
    assert sc["pairs"] == 2 and sc["optimuskg_itself_marks_both"] == 1 and sc["by_release_tier_when_optimuskg_marks_both"] == {"(not in release)": 1}


def test_a_group_never_counts_a_pair_twice_and_the_notes_say_lower_bound():
    r, _ = L.sidekick_check(*_world())
    assert sum(r["sidekick_pairs_in_optimuskg"]["groups"].values()) == r["sidekick_pairs"] and "lower bound" in r["reading"]


def test_consistency_with_the_release_sources_is_checked_and_fails_loudly():
    labels, nodes, edges, raw = _world()
    r, _ = L.sidekick_check(labels, nodes, edges, raw)
    assert r["consistency_with_release_sources"] == {"checked": True, "abs_pairs_whose_source_lists_sidekick": 1, "strict_matches": 1, "equal": True}
    bad = labels.with_columns(pl.when(pl.col("drug_id") == "D2").then(pl.lit("OPTIMUSKG|SIDEKICK")).otherwise(pl.col("source")).alias("source"))
    with pytest.raises(AssertionError, match="lists SIDEKICK as source"):
        L.sidekick_check(bad, nodes, edges, raw)
    none = labels.with_columns(pl.lit("OPTIMUSKG").alias("source"))
    assert L.sidekick_check(none, nodes, edges, raw)[0]["consistency_with_release_sources"]["checked"] is False


def test_nothing_linking_gives_empty_rates_not_a_crash():
    labels, nodes, edges, _ = _world()
    labels = labels.with_columns(pl.lit("OPTIMUSKG").alias("source"))  # a release built without SIDEKICK
    r, conflicts = L.sidekick_check(labels, nodes, edges, pl.DataFrame({"drug_name": ["nobody"], "disease_name": ["nothing"]}))
    assert r["sidekick_pairs"] == 0 and r["labels_in_sidekick"]["all"]["strict"]["rate"] == 0.0 and r["consistency_with_release_sources"]["checked"] is False
    assert r["labels_in_sidekick"]["drug_covered"]["strict"] == {"k": 0, "n": 0, "rate": None, "ci95": None} and conflicts.height == 0


def test_rule_hash_ignores_line_endings_and_changes_with_the_text(tmp_path):
    (tmp_path / "a.md").write_bytes(b"one\ntwo\n")
    (tmp_path / "b.md").write_bytes(b"one\r\ntwo\r\n")
    (tmp_path / "c.md").write_bytes(b"one\nthree\n")
    assert L.rule_sha256(tmp_path / "a.md") == L.rule_sha256(tmp_path / "b.md") != L.rule_sha256(tmp_path / "c.md")
    assert L.RULE_DOC.exists()


def test_run_writes_the_audit_the_conflicts_and_the_rule_hash_and_no_review_sample(tmp_path):
    labels, nodes, edges, raw = _world()
    bench, sub, ext, out = (tmp_path / n for n in ("bench", "sub", "ext", "out"))
    for d in (bench, sub, ext):
        d.mkdir()
    labels.write_parquet(bench / "labels_safety.parquet")
    nodes.write_parquet(sub / "nodes.parquet")
    edges.write_parquet(sub / "edges.parquet")
    raw.write_csv(ext / "sidekick.csv")
    res = L.run(bench, sub, ext, out)
    assert res["matching_rule_sha256"] == L.rule_sha256() and res["clinically_validated"] is False
    assert (out / "sidekick_conflicts.csv").exists() and not (out / "expert_review_sample.csv").exists()
    assert json.loads((out / "label_audit.json").read_text(encoding="utf-8"))["sidekick"]["sidekick_pairs"] == 6
    (ext / "sidekick.csv").unlink()
    assert L.run(bench, sub, ext, tmp_path / "out2")["sidekick"] == {"status": "missing sidekick.csv"}
