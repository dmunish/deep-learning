"""Unit and optional local-data integration tests for `src.data.io`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl
import pytest

from src.data.io import (
    DEFAULT_DATA_DIR,
    ENV_DATA_DIR,
    add_data_dir_arg,
    load_edges,
    load_matched_pairs,
    load_nodes,
    load_sets,
    load_splits,
    load_subgraph,
    parse_properties,
    resolve_data_dir,
    resolve_data_paths,
    resolve_targets,
)
from src.data.taxonomy import parse_properties as taxonomy_parse_properties


def _write_synthetic_data_tree(root: Path, *, drive_nested: bool = False) -> None:
    sub_dir = root / ("m4a/drug_centric_subgraph" if drive_nested else "drug_centric_subgraph")
    sets_path = root / ("m4b/harm_benefit_sets.parquet" if drive_nested else "harm_benefit_sets.parquet")
    train_dir = root / "train_subgraph"
    sub_dir.mkdir(parents=True, exist_ok=True)
    sets_path.parent.mkdir(parents=True, exist_ok=True)
    train_dir.mkdir(parents=True, exist_ok=True)

    nodes = pl.DataFrame(
        [
            {"id": "DIS1", "label": "DIS", "properties": json.dumps({"name": "Asthma"})},
            {"id": "DRG_TR", "label": "DRG", "properties": json.dumps({"name": "DrugA"})},
            {"id": "DRG_TE", "label": "DRG", "properties": json.dumps({"name": "DrugB"})},
            {"id": "GEN1", "label": "GEN", "properties": json.dumps({"name": "ADRB2"})},
        ]
    )
    edges = pl.DataFrame(
        [
            {"from": "DRG_TR", "to": "DIS1", "label": "DRG-DIS", "relation": "INDICATION", "properties": "{}"},
            {"from": "DRG_TE", "to": "DIS1", "label": "DRG-DIS", "relation": "CONTRAINDICATION", "properties": "{}"},
            {"from": "DRG_TR", "to": "GEN1", "label": "DRG-GEN", "relation": "AGONIST", "properties": "{}"},
            {"from": "DRG_TE", "to": "GEN1", "label": "DRG-GEN", "relation": "ANTAGONIST", "properties": "{}"},
            {"from": "DRG_TR", "to": "DRG_TE", "label": "DRG-DRG", "relation": "SYNERGISTIC_INTERACTION", "properties": "{}"},
        ]
    )
    train_edges = edges.filter(~((pl.col("label") == "DRG-DIS") & (pl.col("from") == "DRG_TE")))
    sets_df = pl.DataFrame(
        [
            {"disease_id": "DIS1", "drug_id": "DRG_TR", "label": "benefit", "tier": 0},
            {"disease_id": "DIS1", "drug_id": "DRG_TE", "label": "harm", "tier": 1},
        ]
    )
    splits_df = pl.DataFrame(
        [
            {"drug_id": "DRG_TR", "split": "train"},
            {"drug_id": "DRG_TE", "split": "test"},
        ]
    )
    matched_df = pl.DataFrame(
        [
            {"disease_id": "DIS1", "benefit_drug_id": "DRG_TR", "harm_drug_id": "DRG_TE", "tier": 1},
        ]
    )

    nodes.write_parquet(sub_dir / "nodes.parquet")
    edges.write_parquet(sub_dir / "edges.parquet")
    nodes.write_parquet(train_dir / "nodes.parquet")
    train_edges.write_parquet(train_dir / "edges.parquet")
    sets_df.write_parquet(sets_path)
    splits_df.write_parquet(root / "splits_v1.parquet")
    matched_df.write_parquet(root / "matched_pairs_v1.parquet")


def test_resolve_data_dir_precedence(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv(ENV_DATA_DIR, raising=False)
    assert resolve_data_dir() == DEFAULT_DATA_DIR

    env_dir = tmp_path / "env_data"
    cli_dir = tmp_path / "cli_data"
    monkeypatch.setenv(ENV_DATA_DIR, str(env_dir))
    assert resolve_data_dir() == env_dir
    assert resolve_data_dir(cli_dir) == cli_dir

    parser = argparse.ArgumentParser()
    add_data_dir_arg(parser)
    parsed = parser.parse_args(["--data-dir", str(cli_dir)])
    assert parsed.data_dir == cli_dir


def test_canonical_and_drive_nested_loading_and_filtering(tmp_path: Path, monkeypatch) -> None:
    flat_root = tmp_path / "flat"
    _write_synthetic_data_tree(flat_root, drive_nested=False)
    monkeypatch.setenv(ENV_DATA_DIR, str(flat_root))

    nodes, edges = load_subgraph(train=False, edge_labels=("DRG-GEN",))
    assert nodes.height == 4
    assert edges.height == 2
    assert set(edges["label"].to_list()) == {"DRG-GEN"}

    tr_nodes, tr_edges = load_subgraph(train=True)
    assert tr_nodes.height == 4
    assert tr_edges.height == 4  # DRG_TE DRG-DIS stripped

    assert load_sets().height == 2
    assert load_splits().height == 2
    assert load_matched_pairs().height == 1

    # Verify Drive m4a/m4b nested layout fallback
    nested_root = tmp_path / "nested"
    _write_synthetic_data_tree(nested_root, drive_nested=True)
    nested_paths = resolve_data_paths(nested_root)
    assert nested_paths.subgraph_edges == nested_root / "m4a/drug_centric_subgraph/edges.parquet"
    assert nested_paths.sets == nested_root / "m4b/harm_benefit_sets.parquet"
    assert load_edges(data_dir=nested_root, columns=["from", "to", "label"]).columns == ["from", "to", "label"]


def test_validation_errors_on_missing_file_or_columns(tmp_path: Path) -> None:
    bad_sets = tmp_path / "bad_sets.parquet"
    pl.DataFrame([{"disease_id": "DIS1", "drug_id": "DRG1"}]).write_parquet(bad_sets)
    with pytest.raises(ValueError, match="missing required column"):
        load_sets(bad_sets)

    with pytest.raises(FileNotFoundError, match="not found"):
        load_splits(tmp_path / "missing_splits.parquet")


def test_resolve_targets_and_parse_properties_parity(tmp_path: Path) -> None:
    root = tmp_path / "data"
    _write_synthetic_data_tree(root)

    # Full-subgraph sets + test split: DRG_TE is tier 1 harm; if sets only has benefit on train, test needs benefit+harm.
    # Add a benefit drug in test split to exercise parquet resolution end-to-end.
    pl.DataFrame(
        [
            {"disease_id": "DIS1", "drug_id": "DRG_TE_B", "label": "benefit", "tier": 0},
            {"disease_id": "DIS1", "drug_id": "DRG_TE", "label": "harm", "tier": 1},
        ]
    ).write_parquet(root / "harm_benefit_sets.parquet")
    pl.DataFrame(
        [
            {"drug_id": "DRG_TR", "split": "train"},
            {"drug_id": "DRG_TE_B", "split": "test"},
            {"drug_id": "DRG_TE", "split": "test"},
        ]
    ).write_parquet(root / "splits_v1.parquet")

    dis, pool, sets_p, splits_p = resolve_targets(data_dir=root, split_name="test")
    assert dis == ["DIS1"]
    assert pool == ["DRG_TE", "DRG_TE_B"]
    assert sets_p == root / "harm_benefit_sets.parquet"
    assert splits_p == root / "splits_v1.parquet"

    assert parse_properties is taxonomy_parse_properties
    assert parse_properties('{"name": "Aspirin"}') == {"name": "Aspirin"}


def test_real_downloaded_drive_parquets_if_present() -> None:
    repo_data = Path("deep-learning/data")
    if not repo_data.exists():
        repo_data = Path("data")
    paths = resolve_data_paths(repo_data)
    if not (paths.sets.is_file() and paths.subgraph_edges.is_file()):
        pytest.skip("Local gitignored Drive parquets not present.")

    sets_df = load_sets(data_dir=repo_data)
    assert sets_df.height > 0
    drg_dis = load_edges(data_dir=repo_data, edge_labels=["DRG-DIS"], columns=["from", "to", "label", "relation"])
    assert drg_dis.height > 0
    assert set(drg_dis["label"].to_list()) == {"DRG-DIS"}
