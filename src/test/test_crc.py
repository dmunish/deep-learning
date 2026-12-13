import csv
import json
from pathlib import Path
import numpy as np
import polars as pl
import pytest

from src.safety.crc import (
    LabelIndependentSafetyScorer,
    main as crc_main,
    select_crc_threshold,
)


def test_safety_scorer_ignores_contraindication_and_filters_generic_phenotypes():
    nodes = pl.DataFrame(
        [
            {"id": "DRG1", "label": "DRG", "properties": json.dumps({"black_box_warning": True, "has_been_withdrawn": False})},
            {"id": "DRG2", "label": "DRG", "properties": json.dumps({"black_box_warning": False, "has_been_withdrawn": False})},
            {"id": "GEN1", "label": "GEN", "properties": json.dumps({"name": "DRD2"})},
            {"id": "PHE_GEN", "label": "PHE", "properties": json.dumps({"name": "nausea"})},
            {"id": "DIS1", "label": "DIS", "properties": json.dumps({"name": "Parkinson disease"})},
        ]
    )
    base_edges = pl.DataFrame(
        [
            {"from": "DRG1", "to": "GEN1", "label": "DRG-GEN", "relation": "ANTAGONIST"},
            {"from": "DRG2", "to": "GEN1", "label": "DRG-GEN", "relation": "AGONIST"},
            {"from": "DRG2", "to": "DIS1", "label": "DRG-DIS", "relation": "INDICATION"},
            {"from": "DRG2", "to": "PHE_GEN", "label": "DRG-PHE", "relation": "ASSOCIATED_WITH"},
            {"from": "DIS1", "to": "PHE_GEN", "label": "DIS-PHE", "relation": "PHENOTYPE_PRESENT"},
        ]
    )
    edges_with_con = pl.concat(
        [
            base_edges,
            pl.DataFrame([{"from": "DRG1", "to": "DIS1", "label": "DRG-DIS", "relation": "CONTRAINDICATION"}]),
        ]
    )

    s1 = LabelIndependentSafetyScorer(nodes, base_edges)
    s2 = LabelIndependentSafetyScorer(nodes, edges_with_con)
    assert s1.score_pair("DIS1", "DRG1") == s2.score_pair("DIS1", "DRG1")
    assert s1.score_pair("DIS1", "DRG1") > s1.score_pair("DIS1", "DRG2")
    # Generic phenotype 'nausea' must be excluded by DEFAULT_GENERIC_PHENOTYPES
    assert s1.score_pair("DIS1", "DRG2") == 0.0


def test_crc_holds_alpha_over_repeated_synthetic_splits():
    """Verify M14 Done-when criterion: CRC expected test loss <= alpha across 200 random splits."""
    rng = np.random.default_rng(42)
    lambdas = [round(x, 2) for x in np.linspace(0.0, 1.0, 21)]
    n_total = 400
    n_cal = 200
    alpha = 0.10

    base_risk = rng.uniform(0.0, 0.5, size=n_total)
    loss_matrix = np.zeros((n_total, len(lambdas)), dtype=np.float64)
    for j, lam in enumerate(lambdas):
        noise = rng.uniform(-0.02, 0.02, size=n_total)
        loss_matrix[:, j] = np.clip(base_risk * (0.2 + 0.8 * lam) + noise, 0.0, 1.0)
    loss_matrix = np.maximum.accumulate(loss_matrix, axis=1)

    test_losses = []
    for _ in range(200):
        perm = rng.permutation(n_total)
        cal_idx, test_idx = perm[:n_cal], perm[n_cal:]
        cal_dict = {lam: loss_matrix[cal_idx, j].tolist() for j, lam in enumerate(lambdas)}
        lam_star = select_crc_threshold(cal_dict, alpha=alpha, loss_bound=1.0)
        j_star = lambdas.index(lam_star)
        test_losses.append(float(np.mean(loss_matrix[test_idx, j_star])))

    assert float(np.mean(test_losses)) <= alpha
    assert float(np.mean([t <= alpha for t in test_losses])) >= 0.95


def test_crc_cli_writes_pareto_csv(tmp_path: Path):
    nodes = pl.DataFrame(
        [
            {"id": "DRG_B", "label": "DRG", "properties": json.dumps({"black_box_warning": False})},
            {"id": "DRG_H", "label": "DRG", "properties": json.dumps({"black_box_warning": True, "has_been_withdrawn": True})},
            {"id": "DIS_CAL", "label": "DIS", "properties": json.dumps({"name": "CalDis"})},
            {"id": "DIS_TEST", "label": "DIS", "properties": json.dumps({"name": "TestDis"})},
        ]
    )
    edges = pl.DataFrame([], schema={"from": pl.String, "to": pl.String, "label": pl.String, "relation": pl.String})
    sets = pl.DataFrame(
        [
            {"disease_id": "DIS_CAL", "drug_id": "DRG_B", "label": "benefit", "tier": 0},
            {"disease_id": "DIS_CAL", "drug_id": "DRG_H", "label": "harm", "tier": 1},
            {"disease_id": "DIS_TEST", "drug_id": "DRG_B", "label": "benefit", "tier": 0},
            {"disease_id": "DIS_TEST", "drug_id": "DRG_H", "label": "harm", "tier": 1},
        ]
    )
    preds = [
        {"disease_id": "DIS_CAL", "drug_id": "DRG_H", "score": 2.0, "model_name": "m", "split_id": "cal"},
        {"disease_id": "DIS_CAL", "drug_id": "DRG_B", "score": 1.0, "model_name": "m", "split_id": "cal"},
        {"disease_id": "DIS_TEST", "drug_id": "DRG_H", "score": 2.0, "model_name": "m", "split_id": "test"},
        {"disease_id": "DIS_TEST", "drug_id": "DRG_B", "score": 1.0, "model_name": "m", "split_id": "test"},
    ]

    nodes_p = tmp_path / "nodes.parquet"
    edges_p = tmp_path / "edges.parquet"
    sets_p = tmp_path / "sets.parquet"
    preds_p = tmp_path / "preds.jsonl"
    cal_p = tmp_path / "cal.txt"
    test_p = tmp_path / "test.txt"
    out_p = tmp_path / "pareto.csv"

    nodes.write_parquet(nodes_p)
    edges.write_parquet(edges_p)
    sets.write_parquet(sets_p)
    preds_p.write_text("\n".join(json.dumps(r) for r in preds), encoding="utf-8")
    cal_p.write_text("DIS_CAL\n", encoding="utf-8")
    test_p.write_text("DIS_TEST\n", encoding="utf-8")

    crc_main(
        [
            "--preds", str(preds_p),
            "--sets", str(sets_p),
            "--train-nodes", str(nodes_p),
            "--train-edges", str(edges_p),
            "--cal-diseases", str(cal_p),
            "--test-diseases", str(test_p),
            "--alphas", "0.20", "0.10",
            "--out-pareto", str(out_p),
        ]
    )
    text = out_p.read_text(encoding="utf-8")
    assert "selected_lambda" in text
    assert "0.2" in text


def test_crc_cli_multi_file_data_dir_and_mondrian_groups(tmp_path: Path):
    """Test separate cal/test JSONLs, --data-dir splits auto-loading, M3 validation, and Mondrian groups."""
    train_dir = tmp_path / "train_subgraph"
    train_dir.mkdir()
    nodes = pl.DataFrame(
        [
            {"id": "DRG_CAL_B", "label": "DRG", "properties": json.dumps({"black_box_warning": False})},
            {"id": "DRG_CAL_H", "label": "DRG", "properties": json.dumps({"black_box_warning": True, "has_been_withdrawn": True})},
            {"id": "DRG_TE_B", "label": "DRG", "properties": json.dumps({"black_box_warning": False})},
            {"id": "DRG_TE_H", "label": "DRG", "properties": json.dumps({"black_box_warning": True, "has_been_withdrawn": True})},
            {"id": "DIS_CAL", "label": "DIS", "properties": json.dumps({"name": "CalDis", "therapeutic_areas": ["neuro"]})},
            {"id": "DIS_TEST", "label": "DIS", "properties": json.dumps({"name": "TestDis", "therapeutic_areas": ["neuro"]})},
        ]
    )
    edges = pl.DataFrame(
        [{"from": "DIS_CAL", "to": "GEN1", "label": "DIS-GEN", "relation": "ASSOCIATED_WITH"}],
        schema={"from": pl.String, "to": pl.String, "label": pl.String, "relation": pl.String},
    )
    sets = pl.DataFrame(
        [
            {"disease_id": "DIS_CAL", "drug_id": "DRG_CAL_B", "label": "benefit", "tier": 0},
            {"disease_id": "DIS_CAL", "drug_id": "DRG_CAL_H", "label": "harm", "tier": 1},
            {"disease_id": "DIS_TEST", "drug_id": "DRG_TE_B", "label": "benefit", "tier": 0},
            {"disease_id": "DIS_TEST", "drug_id": "DRG_TE_H", "label": "harm", "tier": 1},
        ]
    )
    splits = pl.DataFrame(
        [
            {"drug_id": "DRG_CAL_B", "split": "cal"},
            {"drug_id": "DRG_CAL_H", "split": "cal"},
            {"drug_id": "DRG_TE_B", "split": "test"},
            {"drug_id": "DRG_TE_H", "split": "test"},
        ]
    )

    nodes.write_parquet(train_dir / "nodes.parquet")
    edges.write_parquet(train_dir / "edges.parquet")
    sets.write_parquet(tmp_path / "harm_benefit_sets.parquet")
    splits.write_parquet(tmp_path / "splits_v1.parquet")

    cal_preds = tmp_path / "cal_preds.jsonl"
    test_preds = tmp_path / "test_preds.jsonl"
    cal_preds.write_text(
        "\n".join(
            [
                json.dumps({"disease_id": "DIS_CAL", "drug_id": "DRG_CAL_H", "score": 2.0, "model_name": "m", "split_id": "cal_v1"}),
                json.dumps({"disease_id": "DIS_CAL", "drug_id": "DRG_CAL_B", "score": 1.0, "model_name": "m", "split_id": "cal_v1"}),
            ]
        ),
        encoding="utf-8",
    )
    test_preds.write_text(
        "\n".join(
            [
                json.dumps({"disease_id": "DIS_TEST", "drug_id": "DRG_TE_H", "score": 2.0, "model_name": "m", "split_id": "test_v1"}),
                json.dumps({"disease_id": "DIS_TEST", "drug_id": "DRG_TE_B", "score": 1.0, "model_name": "m", "split_id": "test_v1"}),
            ]
        ),
        encoding="utf-8",
    )

    pareto_out = tmp_path / "pareto.csv"
    groups_out = tmp_path / "groups.csv"
    rc = crc_main(
        [
            "--data-dir", str(tmp_path),
            "--cal-preds", str(cal_preds),
            "--test-preds", str(test_preds),
            "--alphas", "0.20", "0.10",
            "--run-groups",
            "--group-alpha", "0.10",
            "--out-pareto", str(pareto_out),
            "--out-groups", str(groups_out),
        ]
    )
    assert rc == 0
    assert pareto_out.exists()
    with groups_out.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    scopes = {r["scope"] for r in rows}
    assert {"global", "coarse_area"} <= scopes
    assert any(r["group_name"] == "neuro" and r["small_cal_cell_lt50"] == "True" for r in rows)

    # Bad schema prediction file (NaN score) must fail validation cleanly
    bad_preds = tmp_path / "bad.jsonl"
    bad_preds.write_text(json.dumps({"disease_id": "DIS_CAL", "drug_id": "DRG_CAL_B", "score": "bad", "model_name": "m", "split_id": "cal"}), encoding="utf-8")
    with pytest.raises(ValueError, match="failed M3 schema validation"):
        crc_main(["--data-dir", str(tmp_path), "--preds", str(bad_preds)])


def test_crc_isolates_shared_disease_pools_across_cal_test_and_train(tmp_path: Path):
    """When cal and test share a disease_id, cal/train drugs must never pollute test metrics."""
    train_dir = tmp_path / "train_subgraph"
    train_dir.mkdir()
    nodes = pl.DataFrame(
        [
            {"id": "DRG_TR_B", "label": "DRG", "properties": json.dumps({"black_box_warning": False})},
            {"id": "DRG_CAL_B", "label": "DRG", "properties": json.dumps({"black_box_warning": False})},
            {"id": "DRG_CAL_H", "label": "DRG", "properties": json.dumps({"black_box_warning": True, "has_been_withdrawn": True})},
            {"id": "DRG_TE_B", "label": "DRG", "properties": json.dumps({"black_box_warning": False})},
            {"id": "DRG_TE_H", "label": "DRG", "properties": json.dumps({"black_box_warning": True})},
            {"id": "DIS_SHARED", "label": "DIS", "properties": json.dumps({"name": "SharedDis"})},
        ]
    )
    edges = pl.DataFrame([], schema={"from": pl.String, "to": pl.String, "label": pl.String, "relation": pl.String})
    sets = pl.DataFrame(
        [
            {"disease_id": "DIS_SHARED", "drug_id": "DRG_TR_B", "label": "benefit", "tier": 0},
            {"disease_id": "DIS_SHARED", "drug_id": "DRG_CAL_B", "label": "benefit", "tier": 0},
            {"disease_id": "DIS_SHARED", "drug_id": "DRG_CAL_H", "label": "harm", "tier": 1},
            {"disease_id": "DIS_SHARED", "drug_id": "DRG_TE_B", "label": "benefit", "tier": 0},
            {"disease_id": "DIS_SHARED", "drug_id": "DRG_TE_H", "label": "harm", "tier": 1},
        ]
    )
    splits = pl.DataFrame(
        [
            {"drug_id": "DRG_TR_B", "split": "train"},
            {"drug_id": "DRG_CAL_B", "split": "cal"},
            {"drug_id": "DRG_CAL_H", "split": "cal"},
            {"drug_id": "DRG_TE_B", "split": "test"},
            {"drug_id": "DRG_TE_H", "split": "test"},
        ]
    )
    nodes.write_parquet(train_dir / "nodes.parquet")
    edges.write_parquet(train_dir / "edges.parquet")
    sets.write_parquet(tmp_path / "harm_benefit_sets.parquet")
    splits.write_parquet(tmp_path / "splits_v1.parquet")

    cal_preds = tmp_path / "cal.jsonl"
    test_preds = tmp_path / "test.jsonl"
    cal_preds.write_text(
        "\n".join(
            [
                json.dumps({"disease_id": "DIS_SHARED", "drug_id": "DRG_CAL_H", "score": 10.0, "model_name": "m", "split_id": "cal_v1"}),
                json.dumps({"disease_id": "DIS_SHARED", "drug_id": "DRG_CAL_B", "score": 1.0, "model_name": "m", "split_id": "cal_v1"}),
            ]
        ),
        encoding="utf-8",
    )
    # In test split alone, DRG_TE_B (test benefit) is ranked above DRG_TE_H -> unfiltered Hits@10 MUST be 1.0 (not 1/3)!
    test_preds.write_text(
        "\n".join(
            [
                json.dumps({"disease_id": "DIS_SHARED", "drug_id": "DRG_TE_B", "score": 2.0, "model_name": "m", "split_id": "test_v1"}),
                json.dumps({"disease_id": "DIS_SHARED", "drug_id": "DRG_TE_H", "score": 0.5, "model_name": "m", "split_id": "test_v1"}),
            ]
        ),
        encoding="utf-8",
    )

    pareto_out = tmp_path / "pareto.csv"
    crc_main(
        [
            "--data-dir", str(tmp_path),
            "--cal-preds", str(cal_preds),
            "--test-preds", str(test_preds),
            "--alphas", "0.20",
            "--out-pareto", str(pareto_out),
        ]
    )
    with pareto_out.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert float(rows[0]["unfiltered_test_hits_at_10"]) == pytest.approx(1.0)
    assert float(rows[0]["unfiltered_test_harm_at_10"]) == pytest.approx(0.5)
