"""Unit tests for extracted M1a (`audit_kg.py`), M4a (`build_subgraph.py`), and shared `io.py` helpers."""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl
import pytest

from src.data.audit_kg import main as audit_kg_main
from src.data.build_subgraph import main as build_subgraph_main
from src.data.io import (
    extract_disease_areas,
    group_sets_by_disease,
    node_degrees_from_edges,
    split_pool,
)


def _synthetic_kg() -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    nodes = pl.DataFrame(
        [
            {"id": "DRG1", "label": "DRG", "properties": json.dumps({"black_box_warning": True, "canonical_smiles": "CCO"})},
            {"id": "DRG2", "label": "DRG", "properties": json.dumps({"has_been_withdrawn": True, "is_approved": True})},
            {"id": "DIS1", "label": "DIS", "properties": json.dumps({"name": "D1", "therapeutic_areas": ["EFO_1"]})},
            {"id": "GEN1", "label": "GEN", "properties": json.dumps({"symbol": "G1"})},
            {"id": "PHE1", "label": "PHE", "properties": json.dumps({"name": "P1"})},
            {"id": "ANA1", "label": "ANA", "properties": json.dumps({"name": "Heart"})},
        ]
    )
    lcc_edges = pl.DataFrame(
        [
            {
                "from": "DRG1",
                "to": "DIS1",
                "label": "DRG-DIS",
                "relation": "INDICATION",
                "undirected": False,
                "properties": json.dumps({"highest_clinical_trial_phase": 4.0}),
            },
            {
                "from": "DRG2",
                "to": "DIS1",
                "label": "DRG-DIS",
                "relation": "CONTRAINDICATION",
                "undirected": False,
                "properties": json.dumps({"highest_clinical_trial_phase": None}),
            },
            {
                "from": "DRG1",
                "to": "DIS1",
                "label": "DRG-DIS",
                "relation": "INDICATION",
                "undirected": False,
                "properties": json.dumps(
                    {
                        "relation_conflict": True,
                        "relation_assertions": [{"relation": "INDICATION"}, {"relation": "CONTRAINDICATION"}],
                    }
                ),
            },
            {
                "from": "DIS1",
                "to": "GEN1",
                "label": "DIS-GEN",
                "relation": "ASSOCIATED_WITH",
                "undirected": True,
                "properties": json.dumps({"evidence_score": 0.45}),
            },
            {
                "from": "DIS1",
                "to": "GEN1",
                "label": "DIS-GEN",
                "relation": "ASSOCIATED_WITH",
                "undirected": True,
                "properties": json.dumps({"evidence_score": 0.10}),
            },
            {
                "from": "DRG1",
                "to": "PHE1",
                "label": "DRG-PHE",
                "relation": "ASSOCIATED_WITH",
                "undirected": False,
                "properties": json.dumps({}),
            },
            {
                "from": "ANA1",
                "to": "GEN1",
                "label": "ANA-GEN",
                "relation": "EXPRESSED_IN",
                "undirected": True,
                "properties": json.dumps({}),
            },
        ]
    )
    full_edges = pl.concat(
        [
            lcc_edges,
            pl.DataFrame(
                [
                    {
                        "from": "RX1",
                        "to": "MED1",
                        "label": "DRG-PHE",
                        "relation": "ADVERSE_DRUG_REACTION",
                        "undirected": False,
                        "properties": json.dumps({}),
                    }
                ]
            ),
        ]
    )
    return nodes, lcc_edges, full_edges


def test_audit_kg_and_build_subgraph_clis(tmp_path: Path) -> None:
    nodes, lcc_edges, full_edges = _synthetic_kg()
    n_path = tmp_path / "lcc_nodes.parquet"
    e_path = tmp_path / "lcc_edges.parquet"
    fe_path = tmp_path / "full_edges.parquet"
    nodes.write_parquet(n_path)
    lcc_edges.write_parquet(e_path)
    full_edges.write_parquet(fe_path)

    stats_json = tmp_path / "kg_stats.json"
    schema_md = tmp_path / "schema_notes.md"
    rc1 = audit_kg_main(
        [
            "--lcc-nodes", str(n_path),
            "--lcc-edges", str(e_path),
            "--full-edges", str(fe_path),
            "--out-json", str(stats_json),
            "--out-schema-md", str(schema_md),
        ]
    )
    assert rc1 == 0
    stats = json.loads(stats_json.read_text(encoding="utf-8"))
    assert stats["drg_dis_internal_conflicts_ind_vs_con"] == 1
    assert stats["disease_coverage"]["diseases_with_both_ind_and_con"] == 1
    assert stats["drug_flags"]["black_box_warning"] == 1
    assert stats["phenotypes"]["onsides_adr_full_edges"] == 1
    assert "OptimusKG v3.2 Schema Notes" in schema_md.read_text(encoding="utf-8")

    sub_dir = tmp_path / "subgraph"
    sub_stats_path = tmp_path / "subgraph_stats.json"
    rc2 = build_subgraph_main(
        [
            "--lcc-nodes", str(n_path),
            "--lcc-edges", str(e_path),
            "--dis-gen-cutoff", "0.30",
            "--out-dir", str(sub_dir),
            "--stats-json", str(sub_stats_path),
        ]
    )
    assert rc2 == 0
    sub_edges = pl.read_parquet(sub_dir / "edges.parquet")
    sub_nodes = pl.read_parquet(sub_dir / "nodes.parquet")
    assert "ANA-GEN" not in sub_edges["label"].to_list()
    assert sub_edges.filter(pl.col("label") == "DIS-GEN").height == 1
    assert "ANA1" not in sub_nodes["id"].to_list()
    sub_stats = json.loads(sub_stats_path.read_text(encoding="utf-8"))
    assert sub_stats["total_edges"] == sub_edges.height


def test_shared_io_helpers() -> None:
    splits = pl.DataFrame([{"drug_id": "D1", "split": "train"}, {"drug_id": "D2", "split": "test"}])
    assert split_pool(splits, "test") == {"D2"}

    edges = pl.DataFrame(
        [
            {"from": "D1", "to": "D2", "label": "DRG-DRG"},
            {"from": "D1", "to": "G1", "label": "DRG-GEN"},
            {"from": "DIS1", "to": "G1", "label": "DIS-GEN"},
        ]
    )
    assert node_degrees_from_edges(edges, ["D1", "D2", "D3"], label_prefix="DRG") == {"D1": 2, "D2": 1, "D3": 0}
    assert node_degrees_from_edges(edges, ["DIS1", "DIS2"], label_prefix="DIS") == {"DIS1": 1, "DIS2": 0}

    nodes = pl.DataFrame(
        [
            {"id": "DIS1", "label": "DIS", "properties": json.dumps({"therapeutic_areas": ["A", "B"]})},
            {"id": "DIS2", "label": "DIS", "properties": json.dumps({})},
        ]
    )
    assert extract_disease_areas(nodes, ["DIS1", "DIS2", "DIS3"], default_area="unknown") == {
        "DIS1": ["A", "B"],
        "DIS2": ["unknown"],
        "DIS3": ["unknown"],
    }

    sets = pl.DataFrame(
        [
            {"disease_id": "DIS1", "drug_id": "D1", "label": "benefit", "tier": 0},
            {"disease_id": "DIS1", "drug_id": "D2", "label": "harm", "tier": 1},
            {"disease_id": "DIS1", "drug_id": "D3", "label": "harm", "tier": 2},
        ]
    )
    b, h = group_sets_by_disease(sets, pool={"D1", "D2"}, harm_tiers=(1,))
    assert b == {"DIS1": {"D1"}}
    assert h == {"DIS1": {"D2"}}
