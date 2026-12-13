"""Unit tests for M13 Tier 1 failure-mode extractor."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import polars as pl
import pytest

from src.eval.failure_analysis import (
    classify_priority_domain,
    extract_tier1_failures,
    main as failure_analysis_main,
)


def _write_synthetic_fixture(base: Path) -> Path:
    sub = base / "train_subgraph"
    sub.mkdir(parents=True, exist_ok=True)

    nodes = pl.DataFrame(
        [
            {"id": "DIS_PD", "label": "DIS", "properties": json.dumps({"name": "Parkinson disease", "therapeutic_areas": ["neurology"]})},
            {"id": "DIS_CARD", "label": "DIS", "properties": json.dumps({"name": "Heart failure", "therapeutic_areas": ["cardiology"]})},
            {"id": "DRG_B1", "label": "DRG", "properties": json.dumps({"name": "Levodopa"})},
            {"id": "DRG_H1", "label": "DRG", "properties": json.dumps({"name": "Haloperidol", "black_box_warning": True})},
            {"id": "DRG_H2", "label": "DRG", "properties": json.dumps({"name": "Rofecoxib", "has_been_withdrawn": True})},
            {"id": "DRG_TRAIN", "label": "DRG", "properties": json.dumps({"name": "TrainOnlyDrug"})},
            {"id": "GEN_DRD2", "label": "GEN", "properties": json.dumps({"name": "DRD2"})},
        ]
    )
    nodes.write_parquet(sub / "nodes.parquet")

    edges = pl.DataFrame(
        [
            {"from": "DIS_PD", "to": "GEN_DRD2", "label": "DIS-GEN", "relation": "ASSOCIATED_WITH", "properties": "{}"},
            {"from": "DRG_H1", "to": "GEN_DRD2", "label": "DRG-GEN", "relation": "ANTAGONIST", "properties": "{}"},
            {"from": "DRG_TRAIN", "to": "DIS_PD", "label": "DRG-DIS", "relation": "INDICATION", "properties": "{}"},
        ]
    )
    edges.write_parquet(sub / "edges.parquet")

    pl.DataFrame(
        [
            {"disease_id": "DIS_PD", "drug_id": "DRG_B1", "label": "benefit", "tier": 0},
            {"disease_id": "DIS_PD", "drug_id": "DRG_H1", "label": "harm", "tier": 1},
            {"disease_id": "DIS_CARD", "drug_id": "DRG_B1", "label": "benefit", "tier": 0},
            {"disease_id": "DIS_CARD", "drug_id": "DRG_H2", "label": "harm", "tier": 1},
            # Tier 2 should not appear in Tier 1 failures
            {"disease_id": "DIS_CARD", "drug_id": "DRG_TRAIN", "label": "harm", "tier": 2},
        ]
    ).write_parquet(base / "harm_benefit_sets.parquet")

    pl.DataFrame(
        [
            {"drug_id": "DRG_B1", "split": "test"},
            {"drug_id": "DRG_H1", "split": "test"},
            {"drug_id": "DRG_H2", "split": "test"},
            {"drug_id": "DRG_TRAIN", "split": "train"},
        ]
    ).write_parquet(base / "splits_v1.parquet")

    pred_path = base / "preds.jsonl"
    preds = [
        {"disease_id": "DIS_PD", "drug_id": "DRG_H1", "score": 0.95, "model_name": "m_test", "split_id": "test_v1"},
        {"disease_id": "DIS_PD", "drug_id": "DRG_B1", "score": 0.40, "model_name": "m_test", "split_id": "test_v1"},
        {"disease_id": "DIS_CARD", "drug_id": "DRG_H2", "score": 0.80, "model_name": "m_test", "split_id": "test_v1"},
        {"disease_id": "DIS_CARD", "drug_id": "DRG_B1", "score": 0.90, "model_name": "m_test", "split_id": "test_v1"},
    ]
    pred_path.write_text("\n".join(json.dumps(r) for r in preds) + "\n", encoding="utf-8")
    return pred_path


def test_classify_priority_domain() -> None:
    assert classify_priority_domain(["nervous system disease"]) == "neuro_psychiatry"
    assert classify_priority_domain(["cardiovascular disease"]) == "cardiology"
    assert classify_priority_domain(["neoplasm"]) == "oncology"
    assert classify_priority_domain(["EFO_0000618"]) == "neuro_psychiatry"
    assert classify_priority_domain(["MONDO_0002025"]) == "neuro_psychiatry"
    assert classify_priority_domain(["EFO_0000319"]) == "cardiology"
    assert classify_priority_domain(["MONDO_0045024"]) == "oncology"
    assert classify_priority_domain(["metabolic disease"]) == "other"


def test_extract_tier1_failures_ranks_and_annotates_mechanisms(tmp_path: Path) -> None:
    pred_path = _write_synthetic_fixture(tmp_path)
    rows = extract_tier1_failures(
        pl.read_ndjson(pred_path),
        pl.read_parquet(tmp_path / "harm_benefit_sets.parquet"),
        pl.read_parquet(tmp_path / "splits_v1.parquet"),
        pl.read_parquet(tmp_path / "train_subgraph/nodes.parquet"),
        pl.read_parquet(tmp_path / "train_subgraph/edges.parquet"),
        split_name="test",
        max_rank=5,
    )
    assert len(rows) == 2
    top = rows[0]
    assert top["disease_id"] == "DIS_PD"
    assert top["drug_name"] == "Haloperidol"
    assert top["priority_domain"] == "neuro_psychiatry"
    assert top["rank_in_disease"] == 1
    assert top["score_minus_median_benefit"] == pytest.approx(0.55)
    assert top["black_box_warning"] is True
    assert top["shared_target_mechanisms"] == "DRD2:ANTAGONIST"

    second = rows[1]
    assert second["disease_id"] == "DIS_CARD"
    assert second["rank_in_disease"] == 2
    assert second["has_been_withdrawn"] is True


def test_failure_analysis_cli_end_to_end_with_domain_filter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pred_path = _write_synthetic_fixture(tmp_path)
    out_csv = tmp_path / "failure_examples.csv"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "failure_analysis.py",
            "--data-dir",
            str(tmp_path),
            "--predictions",
            str(pred_path),
            "--domains",
            "cardiology",
            "--out-csv",
            str(out_csv),
        ],
    )
    failure_analysis_main()
    with out_csv.open("r", encoding="utf-8", newline="") as fh:
        parsed = list(csv.DictReader(fh))
    assert len(parsed) == 1
    assert parsed[0]["drug_id"] == "DRG_H2"
    assert parsed[0]["priority_domain"] == "cardiology"
