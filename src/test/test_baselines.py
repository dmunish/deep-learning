"""Unit tests for M6 trivial graph baselines, omissions, and CSV evaluation hook."""

from __future__ import annotations

import csv
from pathlib import Path
import polars as pl

from src.eval.validate_predictions import validate_file
from src.models.baselines import (
    GraphBaselines,
    evaluate_baselines_to_csv,
    write_predictions_jsonl,
)


def test_graph_baselines_and_schema_validation(tmp_path: Path) -> None:
    edges = pl.DataFrame(
        [
            {"from": "DRG1", "to": "GEN1", "label": "DRG-GEN"},
            {"from": "DIS1", "to": "GEN1", "label": "DIS-GEN"},
            {"from": "DRG2", "to": "GEN2", "label": "DRG-GEN"},
            {"from": "GEN1", "to": "GEN2", "label": "GEN-GEN"},
            {"from": "DRG1", "to": "PHE1", "label": "DRG-PHE"},
            {"from": "DIS1", "to": "PHE1", "label": "DIS-PHE"},
        ]
    )
    gb = GraphBaselines(edges)
    diseases = ["DIS1"]
    pool = ["DRG1", "DRG2"]

    deg_rows = gb.score_degree_prior(diseases, pool, split_id="test_toy")
    prox_rows = gb.score_network_proximity(diseases, pool, split_id="test_toy")
    path_rows = gb.score_pathcount(diseases, pool, split_id="test_toy")

    # DRG1 is directly on GEN1 (dist=0 -> score 0.0), DRG2 is 1 hop away on GEN2 (dist=1 -> score -1.0)
    prox_map = {r["drug_id"]: r["score"] for r in prox_rows}
    assert prox_map["DRG1"] > prox_map["DRG2"]

    path_map = {r["drug_id"]: r["score"] for r in path_rows}
    assert path_map["DRG1"] == 2.0
    assert path_map["DRG2"] == 0.0

    for name, rows in [("degree.jsonl", deg_rows), ("proximity.jsonl", prox_rows), ("pathcount.jsonl", path_rows)]:
        out = tmp_path / name
        write_predictions_jsonl(rows, out)
        errs, summary = validate_file(out, candidate_pool=set(pool), strict_pool=True)
        assert errs == []
        assert summary["rows"] == 2


def test_isolated_drugs_and_zero_gene_diseases_omitted_not_scored_zero() -> None:
    edges = pl.DataFrame(
        [
            {"from": "DRG1", "to": "GEN1", "label": "DRG-GEN"},
            {"from": "DIS1", "to": "GEN1", "label": "DIS-GEN"},
            {"from": "DIS_NOGENE", "to": "PHE1", "label": "DIS-PHE"},
        ]
    )
    gb = GraphBaselines(edges)
    pool = ["DRG1", "DRG_ISOLATED"]
    diseases = ["DIS1", "DIS_NOGENE"]

    deg = gb.score_degree_prior(diseases, pool, split_id="test_toy")
    prox = gb.score_network_proximity(diseases, pool, split_id="test_toy")
    path = gb.score_pathcount(diseases, pool, split_id="test_toy")

    assert all(r["drug_id"] != "DRG_ISOLATED" for r in deg + prox + path)
    assert [r["disease_id"] for r in prox] == ["DIS1"]


def test_evaluate_baselines_to_csv_end_to_end(tmp_path: Path) -> None:
    edges = pl.DataFrame(
        [
            {"from": "DRG_B", "to": "GEN1", "label": "DRG-GEN"},
            {"from": "DRG_H", "to": "GEN2", "label": "DRG-GEN"},
            {"from": "DRG_N", "to": "GEN3", "label": "DRG-GEN"},
            {"from": "DIS1", "to": "GEN1", "label": "DIS-GEN"},
            {"from": "DIS2", "to": "GEN1", "label": "DIS-GEN"},
            {"from": "GEN1", "to": "GEN2", "label": "GEN-GEN"},
            {"from": "GEN2", "to": "GEN3", "label": "GEN-GEN"},
        ]
    )
    sets_df = pl.DataFrame(
        [
            {"disease_id": "DIS1", "drug_id": "DRG_B", "label": "benefit", "tier": 0},
            {"disease_id": "DIS1", "drug_id": "DRG_H", "label": "harm", "tier": 1},
            {"disease_id": "DIS2", "drug_id": "DRG_B", "label": "benefit", "tier": 0},
            {"disease_id": "DIS2", "drug_id": "DRG_H", "label": "harm", "tier": 1},
        ]
    )
    diseases = ["DIS1", "DIS2"]
    pool = ["DRG_B", "DRG_H", "DRG_N"]

    gb = GraphBaselines(edges)
    pred_paths = {
        "degree_prior": tmp_path / "degree.jsonl",
        "network_proximity": tmp_path / "proximity.jsonl",
        "pathcount_2hop": tmp_path / "pathcount.jsonl",
    }
    write_predictions_jsonl(gb.score_degree_prior(diseases, pool, "test_toy"), pred_paths["degree_prior"])
    write_predictions_jsonl(gb.score_network_proximity(diseases, pool, "test_toy"), pred_paths["network_proximity"])
    write_predictions_jsonl(gb.score_pathcount(diseases, pool, "test_toy"), pred_paths["pathcount_2hop"])

    out_csv = tmp_path / "baselines.csv"
    rows = evaluate_baselines_to_csv(
        pred_paths=pred_paths,
        sets_df=sets_df,
        drug_degrees=gb.drug_degree,
        out_csv=out_csv,
        candidate_pool=pool,
        harm_tiers=(1,),
        n_draws=10,
        n_boot=20,
    )
    assert out_csv.exists()
    assert len(rows) > 0
    with out_csv.open("r", encoding="utf-8", newline="") as fh:
        parsed = list(csv.DictReader(fh))
    assert {r["model"] for r in parsed} == {"degree_prior", "network_proximity", "pathcount_2hop"}
    assert {r["tier"] for r in parsed} == {"tier_1"}
