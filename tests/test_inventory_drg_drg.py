"""Unit tests for DEC-010 DRG-DRG relation inventory script."""

from __future__ import annotations

import json
from pathlib import Path
import polars as pl

from src.data.inventory_drg_drg import inventory_drg_drg


def test_inventory_drg_drg_counts_flags_and_split_bridges(tmp_path: Path) -> None:
    edges = pl.DataFrame(
        [
            {
                "from": "D1",
                "to": "D2",
                "label": "DRG-DRG",
                "relation": "SYNERGISTIC_INTERACTION",
                "properties": json.dumps({"sources": ["DrugBank"], "interaction_description": "Co-administration increases hypotension."}),
            },
            {
                "from": "D1",
                "to": "D3",
                "label": "DRG-DRG",
                "relation": "SIMILAR_INDICATION",
                "properties": json.dumps({"sources": ["Custom"], "interaction_description": "Treats same disease."}),
            },
            {
                "from": "D1",
                "to": "GEN1",
                "label": "DRG-GEN",
                "relation": "AGONIST",
                "properties": json.dumps({}),
            },
        ]
    )
    splits = pl.DataFrame(
        [
            {"drug_id": "D1", "split": "train"},
            {"drug_id": "D2", "split": "train"},
            {"drug_id": "D3", "split": "test"},
        ]
    )

    rep = inventory_drg_drg(edges, splits)
    assert rep["total_edges_scanned"] == 3
    assert rep["total_drg_drg_edges"] == 2
    assert rep["n_distinct_relations"] == 2
    assert rep["flagged_indication_like_relations"] == ["SIMILAR_INDICATION"]
    assert rep["relations"]["SYNERGISTIC_INTERACTION"]["split_bridges"] == {"train-train": 1}
    assert rep["relations"]["SIMILAR_INDICATION"]["split_bridges"] == {"heldout-train": 1}
    assert rep["relations"]["SYNERGISTIC_INTERACTION"]["sample_sources"] == ["DrugBank"]
