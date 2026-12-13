"""Unit tests for Gate-2 target loader and DRG-DIS leakage guard."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.data.target_loader import (
    assert_no_drg_dis_leakage,
    extract_targets_from_records,
    find_drg_dis_leakage,
    load_id_list,
    write_id_list,
)


class TestTargetLoader(unittest.TestCase):
    def test_extract_targets_filters_by_split_and_tier(self) -> None:
        splits = [
            {"drug_id": "DRG_TRAIN", "split": "train"},
            {"drug_id": "DRG_CAL", "split": "cal"},
            {"drug_id": "DRG_T1", "split": "test"},
            {"drug_id": "DRG_T2", "split": "test"},
            {"drug_id": "DRG_T3", "split": "test"},
        ]
        sets = [
            # DIS1: 1 benefit + 1 Tier-1 harm in test -> eligible
            {"disease_id": "DIS1", "drug_id": "DRG_T1", "label": "benefit", "tier": 0},
            {"disease_id": "DIS1", "drug_id": "DRG_T2", "label": "harm", "tier": 1},
            # DIS2: benefit only in train -> NOT eligible for test
            {"disease_id": "DIS2", "drug_id": "DRG_TRAIN", "label": "benefit", "tier": 0},
            {"disease_id": "DIS2", "drug_id": "DRG_T2", "label": "harm", "tier": 1},
            # DIS3: harm is Tier 3 only -> excluded when harm_tiers=(1,)
            {"disease_id": "DIS3", "drug_id": "DRG_T1", "label": "benefit", "tier": 0},
            {"disease_id": "DIS3", "drug_id": "DRG_T3", "label": "harm", "tier": 3},
        ]

        diseases, pool = extract_targets_from_records(sets, splits, split_name="test", harm_tiers=(1,))
        self.assertEqual(diseases, ["DIS1"])
        self.assertEqual(pool, ["DRG_T1", "DRG_T2", "DRG_T3"])

        diseases_t13, _ = extract_targets_from_records(sets, splits, split_name="test", harm_tiers=(1, 3))
        self.assertEqual(diseases_t13, ["DIS1", "DIS3"])

    def test_leakage_guard_catches_held_out_drg_dis_edges(self) -> None:
        held_out = {"DRG_TEST", "DRG_CAL"}
        clean_edges = [
            {"from": "DRG_TRAIN", "to": "DIS1", "label": "DRG-DIS"},
            {"from": "DRG_TEST", "to": "GEN1", "label": "DRG-GEN"},
        ]
        self.assertEqual(find_drg_dis_leakage(clean_edges, held_out), [])
        assert_no_drg_dis_leakage(clean_edges, held_out)

        leaky_edges = clean_edges + [{"from": "DRG_TEST", "to": "DIS1", "label": "DRG-DIS"}]
        self.assertEqual(find_drg_dis_leakage(leaky_edges, held_out), [("DRG_TEST", "DIS1")])
        with self.assertRaises(ValueError):
            assert_no_drg_dis_leakage(leaky_edges, held_out)

    def test_id_list_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "sub" / "ids.txt"
            write_id_list(["D1", "D2"], p)
            self.assertEqual(load_id_list(p), ["D1", "D2"])


if __name__ == "__main__":
    unittest.main()
