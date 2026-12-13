"""Tests for ``src/data/check_phenotype_path_leak.py`` (M10 KG-Signed leakage check)."""

from __future__ import annotations

import json

import polars as pl
import pytest

from src.data import check_phenotype_path_leak as leak


def nodes() -> pl.DataFrame:
    rows = [
        ("D1", "DIS", {"name": "Glaucoma"}),
        ("D2", "DIS", {"name": "Epilepsy"}),
        ("P_glaucoma", "PHE", {"name": "glaucoma"}),
        ("P_htn", "PHE", {"name": "Hypertension"}),
    ] + [(d, "DRG", {"name": d}) for d in ("r_exact", "r_related", "r_assoc", "r_nodis", "b1", "r_t2")]
    return pl.DataFrame({"id": [r[0] for r in rows], "label": [r[1] for r in rows], "properties": [json.dumps(r[2]) for r in rows]})


def edges() -> pl.DataFrame:
    e = [
        ("r_exact", "P_glaucoma", "DRG-PHE", "CONTRAINDICATION"),   # phenotype IS the disease
        ("r_related", "P_htn", "DRG-PHE", "CONTRAINDICATION"),      # related phenotype only
        ("r_assoc", "P_glaucoma", "DRG-PHE", "ASSOCIATED_WITH"),    # wrong relation, never a path
        ("r_nodis", "P_glaucoma", "DRG-PHE", "CONTRAINDICATION"),   # D2 has no DIS-PHE edge to it
        ("D1", "P_glaucoma", "DIS-PHE", "PHENOTYPE_PRESENT"),
        ("D1", "P_htn", "DIS-PHE", "PHENOTYPE_PRESENT"),
    ]
    return pl.DataFrame(e, schema={"from": pl.Utf8, "to": pl.Utf8, "label": pl.Utf8, "relation": pl.Utf8}, orient="row")


def pairs() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "disease_id": ["D1", "D1", "D1", "D2", "D1"],
            "drug_id": ["r_exact", "r_related", "r_assoc", "r_nodis", "b1"],
            "group": ["tier_1", "tier_1", "tier_1", "tier_1", "benefit"],
        }
    )


def test_exact_name_related_wrong_relation_and_missing_disease_edge():
    f = leak.phenotype_path_flags(pairs(), edges(), nodes()).sort("drug_id")
    got = {r["drug_id"]: (r["has_path"], r["exact_name"]) for r in f.iter_rows(named=True)}
    assert got == {
        "r_exact": (True, True),     # label restated: phenotype named like the disease
        "r_related": (True, False),  # shared phenotype, but not the disease itself
        "r_assoc": (False, False),   # ASSOCIATED_WITH is not the relation being tested
        "r_nodis": (False, False),   # the disease does not have this phenotype
        "b1": (False, False),
    }


def test_path_after_mask_keeps_only_related_phenotype_paths():
    f = leak.phenotype_path_flags(pairs(), edges(), nodes())
    got = {r["drug_id"]: (r["n_paths"], r["n_exact_paths"], r["path_after_mask"]) for r in f.iter_rows(named=True)}
    assert got["r_exact"] == (1, 1, False)    # the only path is the exact-name one, so the mask removes it
    assert got["r_related"] == (1, 0, True)   # a related phenotype is kept
    assert got["r_assoc"] == (0, 0, False) and got["b1"] == (0, 0, False)
    s = leak.group_stats(f, "group")
    assert s["tier_1"]["with_path_after_mask"] == 1 and s["tier_1"]["frac_path_after_mask"] == pytest.approx(0.25)


def test_pair_with_both_exact_and_related_path_keeps_a_path_after_mask():
    e = pl.concat(
        [edges(), pl.DataFrame([("r_exact", "P_htn", "DRG-PHE", "CONTRAINDICATION")], schema=edges().schema, orient="row")]
    )
    f = leak.phenotype_path_flags(pairs(), e, nodes()).filter(pl.col("drug_id") == "r_exact")
    assert (f["n_paths"][0], f["n_exact_paths"][0], f["path_after_mask"][0]) == (2, 1, True)


def test_other_relation_can_be_tested():
    f = leak.phenotype_path_flags(pairs(), edges(), nodes(), relation="ASSOCIATED_WITH")
    assert {r["drug_id"] for r in f.filter(pl.col("has_path")).iter_rows(named=True)} == {"r_assoc"}


def test_group_stats_report_fractions_per_label_group():
    f = leak.phenotype_path_flags(pairs(), edges(), nodes())
    s = leak.group_stats(f, "group")
    assert s["tier_1"]["n_pairs"] == 4 and s["tier_1"]["with_path"] == 2 and s["tier_1"]["with_exact_name_path"] == 1
    assert s["tier_1"]["frac_with_path"] == pytest.approx(0.5)
    assert s["benefit"]["with_path"] == 0


def test_end_to_end_ratio_matched_pairs_and_split_pool():
    sets = pl.DataFrame(
        {
            "disease_id": ["D1", "D1", "D1"],
            "drug_id": ["r_exact", "b1", "r_t2"],
            "label": ["harm", "benefit", "harm"],
            "tier": [1, 0, 2],
        }
    )
    splits = pl.DataFrame({"drug_id": ["r_exact", "b1", "r_t2"], "split": ["test", "test", "train"]})
    matched = pl.DataFrame({"disease_id": ["D1"], "benefit_drug_id": ["b1"], "harm_drug_id": ["r_exact"]})
    flagged, stats = leak.check(sets, splits, edges(), nodes(), matched_df=matched)
    assert flagged.height == 2  # r_t2 is in train, outside the test pool
    assert set(stats["by_label_group"]) == {"benefit", "tier_1"}
    assert stats["by_label_group"]["tier_1"]["frac_with_path"] == 1.0
    assert stats["by_label_group"]["benefit"]["frac_with_path"] == 0.0
    assert "tier1_vs_benefit_path_ratio" not in stats  # benefit has no path, so no finite ratio
    m = stats["matched_pairs"]
    assert (m["n_pairs"], m["harm_side_with_path"], m["benefit_side_with_path"], m["harm_side_with_exact_name_path"]) == (1, 1, 0, 1)
    assert m["pairs_with_any_path_on_either_side"] == 1
    assert (m["harm_side_with_path_after_mask"], m["benefit_side_with_path_after_mask"]) == (0, 0)
    assert stats["by_label_group"]["tier_1"]["frac_path_after_mask"] == 0.0


def test_cli_writes_json_and_flags(tmp_path):
    sub = tmp_path / "sub"
    sub.mkdir()
    edges().write_parquet(sub / "edges.parquet")
    nodes().write_parquet(sub / "nodes.parquet")
    pl.DataFrame({"disease_id": ["D1", "D1"], "drug_id": ["r_exact", "b1"], "label": ["harm", "benefit"], "tier": [1, 0]}).write_parquet(tmp_path / "sets.parquet")
    pl.DataFrame({"drug_id": ["r_exact", "b1"], "split": ["test", "test"]}).write_parquet(tmp_path / "splits.parquet")
    rc = leak.main(
        ["--train-subgraph", str(sub), "--sets", str(tmp_path / "sets.parquet"), "--splits", str(tmp_path / "splits.parquet"),
         "--out-json", str(tmp_path / "o.json"), "--out-parquet", str(tmp_path / "f.parquet")]
    )
    assert rc == 0
    assert json.loads((tmp_path / "o.json").read_text(encoding="utf-8"))["by_label_group"]["tier_1"]["with_exact_name_path"] == 1
    assert pl.read_parquet(tmp_path / "f.parquet").height == 2
