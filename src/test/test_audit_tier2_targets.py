"""Tests for ``src/data/audit_tier2_targets.py``."""

from __future__ import annotations

import json

import polars as pl

from src.data import audit_tier2_targets as a


def edges() -> pl.DataFrame:
    rows = [
        # disease D1 is linked to genes G1 (a receptor) and G2 (CYP3A4-like enzyme)
        ("D1", "G1", "DIS-GEN", "ASSOCIATED"), ("D1", "G2", "DIS-GEN", "ASSOCIATED"),
        # benefit drug b1 acts on G1 and is metabolised by G2
        ("b1", "G1", "DRG-GEN", "INHIBITOR"), ("b1", "G2", "DRG-GEN", "ENZYME"),
        # t_pharm: acts on G1 and is metabolised by G2   -> 2 shared genes, 1 pharmacological
        ("t_pharm", "G1", "DRG-GEN", "ANTAGONIST"), ("t_pharm", "G2", "DRG-GEN", "ENZYME"),
        # t_pk: only metabolised by G1 and G2            -> 2 shared genes, 0 pharmacological
        ("t_pk", "G1", "DRG-GEN", "TRANSPORTER"), ("t_pk", "G2", "DRG-GEN", "ENZYME"),
        # t_two: pharmacological on both G1 and G2; G2 is only an enzyme for b1, so just G1 counts on both sides
        ("t_two", "G1", "DRG-GEN", "AGONIST"), ("t_two", "G2", "DRG-GEN", "INHIBITOR"),
    ]
    return pl.DataFrame(rows, schema={"from": pl.Utf8, "to": pl.Utf8, "label": pl.Utf8, "relation": pl.Utf8}, orient="row")


def sets() -> pl.DataFrame:
    rows = [("D1", "b1", "benefit", 0, "DRG-DIS:INDICATION")]
    rows += [("D1", d, "harm", 2, f"DRG:black_box_warning,shared_targets=2") for d in ("t_pharm", "t_pk", "t_two")]
    return pl.DataFrame(rows, schema={"disease_id": pl.Utf8, "drug_id": pl.Utf8, "label": pl.Utf8, "tier": pl.Int8, "source_fields": pl.Utf8}, orient="row")


def test_counts_separate_pharmacological_from_metabolism_links():
    c = a.tier2_target_counts(sets(), edges()).sort("drug_id")
    got = {r["drug_id"]: (r["n_all"], r["n_pharm_drug"], r["n_pharm_both"]) for r in c.iter_rows(named=True)}
    # b1 is pharmacological only on G1 (G2 is an enzyme for b1), so G2 never counts on both sides
    assert got == {"t_pharm": (2, 1, 1), "t_pk": (2, 0, 0), "t_two": (2, 2, 1)}
    assert (c["n_all"] == c["n_orig"]).all()


def test_audit_reports_zero_pharmacological_pairs_by_stratum_and_cutoff_sizes():
    r = a.audit(a.tier2_target_counts(sets(), edges()))
    assert r["n_tier2_pairs"] == 3 and r["n_zero_pharmacological_both_sides"] == 1
    assert r["by_stratum"]["2"] == {"n_pairs": 3, "n_zero_pharmacological_both_sides": 1, "frac_zero_pharmacological_both_sides": 1 / 3}
    assert r["by_stratum"]["3-4"]["n_pairs"] == 0
    assert r["size_if_pharmacological_cutoff"] == {"k>=1": 2, "k>=2": 0, "k>=3": 0, "k>=5": 0}
    assert r["size_current_rule_all_genes"]["k>=2"] == 3
    assert r["stored_count_matches_recomputed_fraction"] == 1.0


def test_cli_writes_json(tmp_path):
    sub = tmp_path / "sub"
    sub.mkdir()
    edges().write_parquet(sub / "edges.parquet")
    sets().write_parquet(tmp_path / "sets.parquet")
    rc = a.main(["--subgraph-dir", str(sub), "--sets", str(tmp_path / "sets.parquet"), "--out-json", str(tmp_path / "o.json")])
    assert rc == 0
    assert json.loads((tmp_path / "o.json").read_text(encoding="utf-8"))["n_tier2_pairs"] == 3
