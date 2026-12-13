"""Unit tests for the M3 JSONL prediction validator (`src/eval/validate_predictions.py`)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

from src.eval.validate_predictions import load_pool, main, validate_file


class TestValidatePredictions(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _write_jsonl(self, name: str, rows: list[dict | str]) -> Path:
        path = self.tmp_path / name
        lines = [r if isinstance(r, str) else json.dumps(r) for r in rows]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    def test_valid_strict_pool_passes(self) -> None:
        pool = {"DRG1", "DRG2", "DRG3"}
        rows = [
            {"disease_id": "DIS1", "drug_id": d, "score": float(i), "model_name": "m1", "split_id": "test_v1"}
            for i, d in enumerate(sorted(pool))
        ]
        path = self._write_jsonl("valid.jsonl", rows)
        errs, summary = validate_file(path, candidate_pool=pool, strict_pool=True)
        self.assertEqual(errs, [])
        self.assertEqual(summary, {"rows": 3, "diseases": 1, "unique_drugs": 3})

    def test_strict_pool_catches_missing_pool_drug(self) -> None:
        pool = {"DRG1", "DRG2", "DRG3"}
        rows = [
            {"disease_id": "DIS1", "drug_id": "DRG1", "score": 1.0, "model_name": "m1", "split_id": "test_v1"},
            {"disease_id": "DIS1", "drug_id": "DRG2", "score": 0.5, "model_name": "m1", "split_id": "test_v1"},
        ]
        path = self._write_jsonl("partial.jsonl", rows)
        errs_non_strict, _ = validate_file(path, candidate_pool=pool, strict_pool=False)
        self.assertEqual(errs_non_strict, [])

        errs_strict, _ = validate_file(path, candidate_pool=pool, strict_pool=True)
        self.assertEqual(len(errs_strict), 1)
        self.assertIn("missing 1/3", errs_strict[0])

    def test_rejects_bool_inf_missing_keys_and_empty_ids(self) -> None:
        rows: list[dict | str] = [
            {"disease_id": "DIS1", "drug_id": "DRG1", "score": True, "model_name": "m", "split_id": "s"},
            {"disease_id": "DIS1", "drug_id": "DRG2", "score": float("inf"), "model_name": "m", "split_id": "s"},
            {"disease_id": "", "drug_id": "DRG3", "score": 1.0, "model_name": "m", "split_id": "s"},
            {"disease_id": "DIS1", "drug_id": "DRG4", "score": 1.0, "model_name": "m"},
            "not json",
        ]
        path = self._write_jsonl("bad_types.jsonl", rows)
        errs, _ = validate_file(path)
        self.assertGreaterEqual(len(errs), 5)

    def test_rejects_empty_file(self) -> None:
        path = self.tmp_path / "empty.jsonl"
        path.write_text("\n\n", encoding="utf-8")
        errs, summary = validate_file(path)
        self.assertEqual(summary["rows"], 0)
        self.assertIn("zero prediction rows", errs[0])

    def test_allows_same_pair_across_different_splits_but_rejects_same_split_dup(self) -> None:
        rows = [
            {"disease_id": "DIS1", "drug_id": "DRG1", "score": 1.0, "model_name": "m", "split_id": "cal_v1"},
            {"disease_id": "DIS1", "drug_id": "DRG1", "score": 2.0, "model_name": "m", "split_id": "test_v1"},
        ]
        ok_path = self._write_jsonl("splits_ok.jsonl", rows)
        errs_ok, _ = validate_file(ok_path)
        self.assertEqual(errs_ok, [])

        dup_rows = rows + [
            {"disease_id": "DIS1", "drug_id": "DRG1", "score": 3.0, "model_name": "m", "split_id": "test_v1"},
        ]
        bad_path = self._write_jsonl("dup.jsonl", dup_rows)
        errs_dup, _ = validate_file(bad_path)
        self.assertEqual(len(errs_dup), 1)
        self.assertIn("duplicate row", errs_dup[0])

    def test_load_pool_txt_and_cli_exit_codes(self) -> None:
        pool_file = self.tmp_path / "pool.txt"
        pool_file.write_text("DRG1\n\nDRG2\n", encoding="utf-8")
        self.assertEqual(load_pool(pool_file), {"DRG1", "DRG2"})

        good = self._write_jsonl(
            "cli_good.jsonl",
            [
                {"disease_id": "DIS1", "drug_id": "DRG1", "score": 1.0, "model_name": "m", "split_id": "t"},
                {"disease_id": "DIS1", "drug_id": "DRG2", "score": 0.0, "model_name": "m", "split_id": "t"},
            ],
        )
        old_argv = sys.argv
        try:
            sys.argv = ["validate_predictions", str(good), "--pool", str(pool_file), "--strict-pool"]
            self.assertEqual(main(), 0)

            bad = self._write_jsonl(
                "cli_bad.jsonl",
                [{"disease_id": "DIS1", "drug_id": "DRG1", "score": 1.0, "model_name": "m", "split_id": "t"}],
            )
            sys.argv = ["validate_predictions", str(bad), "--pool", str(pool_file), "--strict-pool"]
            self.assertEqual(main(), 1)
        finally:
            sys.argv = old_argv


if __name__ == "__main__":
    unittest.main()
