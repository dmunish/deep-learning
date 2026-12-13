"""Tests for ``src/models/llm/check_mask_consistency.py`` (DEC-015 serializer vs leak-checker agreement)."""

from __future__ import annotations

import json

import polars as pl

from src.data.check_phenotype_path_leak import phenotype_path_flags
from src.models.llm import check_mask_consistency as cmc
from src.models.llm.serialize import KGContextSerializer


def _kg():
    rows_n = [
        ("DRG_EXACT", "DRG", "Exactdrug"),
        ("DRG_REL", "DRG", "Reldrug"),
        ("DRG_BOTH", "DRG", "Bothdrug"),
        ("DRG_NONE", "DRG", "Nonedrug"),
        ("DIS", "DIS", "Glaucoma"),
        ("P_SAME", "PHE", "glaucoma"),
        ("P_REL", "PHE", "Ocular hypertension"),
    ]
    nodes = pl.DataFrame({"id": [r[0] for r in rows_n], "label": [r[1] for r in rows_n], "properties": [json.dumps({"name": r[2]}) for r in rows_n]})
    rows_e = [
        ("DRG_EXACT", "P_SAME", "DRG-PHE", "CONTRAINDICATION"),
        ("DRG_REL", "P_REL", "DRG-PHE", "CONTRAINDICATION"),
        ("DRG_BOTH", "P_SAME", "DRG-PHE", "CONTRAINDICATION"),
        ("DRG_BOTH", "P_REL", "DRG-PHE", "CONTRAINDICATION"),
        ("DIS", "P_SAME", "DIS-PHE", "PHENOTYPE_PRESENT"),
        ("DIS", "P_REL", "DIS-PHE", "PHENOTYPE_PRESENT"),
    ]
    edges = pl.DataFrame(
        {
            "from": [r[0] for r in rows_e],
            "to": [r[1] for r in rows_e],
            "label": [r[2] for r in rows_e],
            "relation": [r[3] for r in rows_e],
            "properties": [json.dumps({}) for _ in rows_e],
        }
    )
    pairs = pl.DataFrame(
        {
            "disease_id": ["DIS"] * 4,
            "drug_id": ["DRG_EXACT", "DRG_REL", "DRG_BOTH", "DRG_NONE"],
            "group": ["tier_1", "tier_1", "tier_1", "benefit"],
        }
    )
    return nodes, edges, pairs


def test_serializer_and_leak_checker_agree_and_group_counts_are_right():
    nodes, edges, pairs = _kg()
    flags = phenotype_path_flags(pairs, edges, nodes)
    ser = KGContextSerializer(nodes, edges, seed=42)
    res = cmc.compare(flags, ser)
    assert (res["mismatch_has_path"], res["mismatch_path_after_mask"]) == (0, 0)
    t1, ben = res["by_label_group"]["tier_1"], res["by_label_group"]["benefit"]
    assert t1["n_pairs"] == 3 and ben["n_pairs"] == 1
    assert t1["signed_context_has_path_unmasked"] == 3  # exact, related, both
    assert t1["signed_context_has_path_masked"] == 2    # the exact-only pair loses its only path
    assert t1["shown_context_changed_by_mask"] == 2     # exact-only and both
    assert t1["shown_context_emptied_by_mask"] == 1     # only the exact-only pair ends with no context
    assert ben["shown_context_changed_by_mask"] == 0
    assert ben["shown_context_emptied_by_mask"] == 0    # a context that was already empty is not "emptied"
    assert ser.mask_exact_name_phenotype is True        # the toggle is restored

    open_ser = KGContextSerializer(nodes, edges, seed=42, mask_exact_name_phenotype=False)
    cmc.compare(flags, open_ser)
    assert open_ser.mask_exact_name_phenotype is False  # restored to the caller's setting, not forced on


def test_flags_are_structural_and_not_cut_by_the_default_path_cap():
    genes = [f"G{i}" for i in range(25)]  # 25 gene paths outrank the phenotype path and fill the default 20-path cap
    nodes = pl.DataFrame(
        {
            "id": ["DRG", "DIS", "P_REL"] + genes,
            "label": ["DRG", "DIS", "PHE"] + ["GEN"] * 25,
            "properties": [json.dumps({"name": n}) for n in ["Drug", "Disease", "Related phenotype"] + genes],
        }
    )
    rows = [("DRG", g, "DRG-GEN", "INHIBITOR") for g in genes] + [("DIS", g, "DIS-GEN", "ASSOCIATED_WITH") for g in genes]
    rows += [("DRG", "P_REL", "DRG-PHE", "CONTRAINDICATION"), ("DIS", "P_REL", "DIS-PHE", "PHENOTYPE_PRESENT")]
    edges = pl.DataFrame(
        {
            "from": [r[0] for r in rows],
            "to": [r[1] for r in rows],
            "label": [r[2] for r in rows],
            "relation": [r[3] for r in rows],
            "properties": [json.dumps({}) for _ in rows],
        }
    )
    pairs = pl.DataFrame({"disease_id": ["DIS"], "drug_id": ["DRG"], "group": ["tier_1"]})
    flags = phenotype_path_flags(pairs, edges, nodes)
    ser = KGContextSerializer(nodes, edges, seed=42)
    assert "Related phenotype" not in ser.serialize_context("DRG", "DIS", "signed")  # cut by the default cap
    res = cmc.compare(flags, ser)
    assert (res["mismatch_has_path"], res["mismatch_path_after_mask"]) == (0, 0)  # but still counted structurally


def test_a_disagreeing_flag_is_counted_as_a_mismatch():
    nodes, edges, pairs = _kg()
    flags = phenotype_path_flags(pairs, edges, nodes).with_columns(
        pl.when(pl.col("drug_id") == "DRG_EXACT").then(True).otherwise(pl.col("path_after_mask")).alias("path_after_mask")
    )
    res = cmc.compare(flags, KGContextSerializer(nodes, edges, seed=42))
    assert res["mismatch_path_after_mask"] == 1 and res["mismatch_has_path"] == 0


def test_cli_exit_codes_and_json(tmp_path):
    nodes, edges, pairs = _kg()
    sub = tmp_path / "sub"
    sub.mkdir()
    nodes.write_parquet(sub / "nodes.parquet")
    edges.write_parquet(sub / "edges.parquet")
    good = phenotype_path_flags(pairs, edges, nodes)
    good.write_parquet(tmp_path / "flags.parquet")
    out = tmp_path / "o.json"
    assert cmc.main(["--train-subgraph", str(sub), "--flags", str(tmp_path / "flags.parquet"), "--out-json", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["by_label_group"]["tier_1"]["shown_context_emptied_by_mask"] == 1

    good.with_columns(pl.col("has_path").not_().alias("has_path")).write_parquet(tmp_path / "bad.parquet")
    assert cmc.main(["--train-subgraph", str(sub), "--flags", str(tmp_path / "bad.parquet"), "--out-json", str(out)]) == 1
