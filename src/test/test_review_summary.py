"""Unit tests for M4c and M7 clinical review aggregation CLI."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

from src.data.review_summary import (
    format_validation_summary_md,
    main as review_summary_main,
    summarize_m4c_validation,
    summarize_m7_matched_pairs,
)


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def test_summarize_m4c_strata_and_threshold_recommendations(tmp_path: Path) -> None:
    m4c_csv = tmp_path / "validation_sample_for_A.csv"
    fields = ["disease_id", "disease_name", "drug_id", "drug_name", "tier", "stratum", "n_shared_targets", "verdict"]
    rows: list[dict[str, str]] = []

    # Tier 0 benefit: 4 ok, 1 bad -> 0.80
    for i, v in enumerate(["ok", "ok", "yes", "correct", "bad"]):
        rows.append({"disease_id": "D1", "disease_name": "Dis1", "drug_id": f"B{i}", "drug_name": f"B{i}", "tier": "0", "stratum": "", "n_shared_targets": "", "verdict": v})
    # Tier 1: 2 correct
    for i in range(2):
        rows.append({"disease_id": "D1", "disease_name": "Dis1", "drug_id": f"H1_{i}", "drug_name": f"H1_{i}", "tier": "1", "stratum": "", "n_shared_targets": "", "verdict": "correct"})
    # Tier 2 strata: 2 -> 50%, 3-4 -> 75% (hits >=0.70 cutoff!), 5+ -> 100%
    for i, v in enumerate(["ok", "bad"]):
        rows.append({"disease_id": "D1", "disease_name": "Dis1", "drug_id": f"T2a_{i}", "drug_name": "X", "tier": "2", "stratum": "2", "n_shared_targets": "2", "verdict": v})
    for i, v in enumerate(["ok", "ok", "ok", "no"]):
        rows.append({"disease_id": "D1", "disease_name": "Dis1", "drug_id": f"T2b_{i}", "drug_name": "X", "tier": "2", "stratum": "3-4", "n_shared_targets": "3", "verdict": v})
    for i, v in enumerate(["correct", "correct", "unsure"]):
        rows.append({"disease_id": "D1", "disease_name": "Dis1", "drug_id": f"T2c_{i}", "drug_name": "X", "tier": "2", "stratum": "5+", "n_shared_targets": "5", "verdict": v})
    # Tier 3: 1 ok, 1 wrong -> 0.50 (< 0.60 appendix only)
    for i, v in enumerate(["ok", "wrong"]):
        rows.append({"disease_id": "D1", "disease_name": "Dis1", "drug_id": f"T3_{i}", "drug_name": "X", "tier": "3", "stratum": "", "n_shared_targets": "", "verdict": v})

    _write_csv(m4c_csv, fields, rows)
    res = summarize_m4c_validation(m4c_csv, min_tier2_precision=0.70, tier3_promote_threshold=0.60)
    assert res["by_tier"]["tier_0_benefit"]["precision_excl_ambiguous"] == 0.8
    assert res["by_tier"]["tier_1_contraindication"]["precision_excl_ambiguous"] == 1.0
    assert res["tier2_by_stratum"]["2"]["precision_excl_ambiguous"] == 0.5
    assert res["tier2_by_stratum"]["3-4"]["precision_excl_ambiguous"] == 0.75
    assert res["tier2_by_stratum"]["5+"]["precision_excl_ambiguous"] == 1.0
    assert res["dec_009_recommended_min_shared_targets"] == 3
    assert res["tier3_recommendation"] == "keep_appendix_only"

    md = format_validation_summary_md(m4c_summary=res)
    assert "DEC-009 recommended `min_shared_targets`" in md
    assert "`3`" in md


def test_summarize_m7_and_cli_outputs_json_and_md(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    m7_csv = tmp_path / "matched_pairs_review_for_A.csv"
    fields = ["disease_id", "benefit_drug_id", "harm_drug_id", "match_level", "verdict", "note"]
    _write_csv(
        m7_csv,
        fields,
        [
            {"disease_id": "D1", "benefit_drug_id": "B1", "harm_drug_id": "H1", "match_level": "target", "verdict": "ok", "note": ""},
            {"disease_id": "D1", "benefit_drug_id": "B2", "harm_drug_id": "H2", "match_level": "degree", "verdict": "ok", "note": ""},
            {"disease_id": "D2", "benefit_drug_id": "B3", "harm_drug_id": "H3", "match_level": "degree", "verdict": "", "note": "unfilled"},
        ],
    )

    m7 = summarize_m7_matched_pairs(m7_csv)
    assert m7["overall"]["reviewed"] == 2
    assert m7["overall"]["pending"] == 1
    assert m7["overall"]["precision_excl_ambiguous"] == 1.0
    assert m7["by_match_level"]["target"]["correct"] == 1
    assert m7["by_match_level"]["degree"]["pending"] == 1

    out_json = tmp_path / "summary.json"
    out_md = tmp_path / "summary.md"
    monkeypatch.setattr(
        sys,
        "argv",
        ["review_summary.py", "--m7-csv", str(m7_csv), "--out-json", str(out_json), "--out-md", str(out_md)],
    )
    review_summary_main()
    parsed = json.loads(out_json.read_text(encoding="utf-8"))
    assert parsed["m7"]["overall"]["correct"] == 2
    assert "## M7 Matched-Pair Review" in out_md.read_text(encoding="utf-8")


def test_invalid_verdict_raises(tmp_path: Path) -> None:
    bad_csv = tmp_path / "bad.csv"
    _write_csv(
        bad_csv,
        ["disease_id", "benefit_drug_id", "harm_drug_id", "match_level", "verdict"],
        [{"disease_id": "D1", "benefit_drug_id": "B1", "harm_drug_id": "H1", "match_level": "target", "verdict": "maybe_later"}],
    )
    with pytest.raises(ValueError, match="Unsupported verdict"):
        summarize_m7_matched_pairs(bad_csv)
