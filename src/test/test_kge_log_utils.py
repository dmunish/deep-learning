"""Unit tests for M8 KGE training log and loss-curve persistence (`src/models/kge/log_utils.py`)."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from src.models.kge.log_utils import (
    LOG_FIELDNAMES,
    build_kge_log_row,
    summarize_seed_spread,
    write_kge_loss_curves,
    write_kge_training_log,
)


class TestKgeLogUtils(unittest.TestCase):
    def test_build_and_write_kge_logs(self) -> None:
        summary_42 = {
            "seed": 42,
            "model": "RotatE",
            "embedding_dim": 200,
            "covered_diseases": 90,
            "total_diseases": 100,
            "covered_drugs": 450,
            "total_drugs": 500,
            "rows_written": 40500,
            "out_jsonl": "results/preds/kge_seed42.jsonl",
        }
        losses_42 = [0.85, 0.52, 0.31]
        row_42 = build_kge_log_row(summary_42, losses=losses_42)
        self.assertEqual(row_42["epochs_run"], 3)
        self.assertEqual(row_42["final_loss"], 0.31)
        self.assertEqual(row_42["disease_coverage_pct"], 90.0)
        self.assertEqual(row_42["drug_coverage_pct"], 90.0)

        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "kge_training_log.csv"
            json_path = Path(tmp) / "kge_loss_curves.json"
            write_kge_training_log([row_42], out_csv=csv_path)
            write_kge_loss_curves({42: losses_42}, out_json=json_path)

            with csv_path.open("r", encoding="utf-8", newline="") as fh:
                parsed_rows = list(csv.DictReader(fh))
            self.assertEqual(len(parsed_rows), 1)
            self.assertEqual(tuple(parsed_rows[0].keys()), LOG_FIELDNAMES)
            self.assertEqual(parsed_rows[0]["seed"], "42")

            curves = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(curves["42"], [0.85, 0.52, 0.31])

    def test_summarize_seed_spread(self) -> None:
        stats = summarize_seed_spread([0.60, 0.62, 0.64])
        self.assertEqual(stats["n_seeds"], 3.0)
        self.assertEqual(stats["mean"], 0.62)
        self.assertEqual(stats["std"], 0.02)
        self.assertEqual(stats["min"], 0.60)
        self.assertEqual(stats["max"], 0.64)

        with self.assertRaises(ValueError):
            summarize_seed_spread([])


if __name__ == "__main__":
    unittest.main()
