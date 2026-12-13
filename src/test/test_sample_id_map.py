"""Unit tests for M9 ID-map uniqueness check, 50-row sampler, and test-pool coverage."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from src.models.txgnn.sample_id_map import (
    EXPECTED_COLUMNS,
    compute_test_pool_coverage,
    filter_id_map_rows,
    load_id_map_rows,
    load_review_verdicts,
    sample_id_map_for_review,
    validate_id_map_uniqueness,
)


def _make_sample_rows() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for i in range(40):
        rows.append(
            {
                "entity_type": "drug",
                "optimuskg_id": f"CHEMBL{i}",
                "optimuskg_name": f"Drug{i}",
                "primekg_id": f"DB{i:05d}",
                "primekg_name": f"Drug{i}",
                "match_type": "exact_id" if i < 25 else ("name" if i < 35 else "synonym"),
            }
        )
    for i in range(40):
        rows.append(
            {
                "entity_type": "disease",
                "optimuskg_id": f"MONDO_{i:07d}",
                "optimuskg_name": f"Disease{i}",
                "primekg_id": str(i),
                "primekg_name": f"Disease{i}",
                "match_type": "exact_id" if i < 25 else ("name" if i < 35 else "synonym"),
            }
        )
    return rows


class TestSampleIdMap(unittest.TestCase):
    def test_uniqueness_validator_catches_duplicates(self) -> None:
        rows = _make_sample_rows()
        self.assertEqual(validate_id_map_uniqueness(rows), [])
        dup_rows = rows + [rows[0]]
        self.assertEqual(validate_id_map_uniqueness(dup_rows), ["drug:CHEMBL0"])

    def test_stratified_50_row_sample_is_deterministic_and_covers_strata(self) -> None:
        rows = _make_sample_rows()
        s1 = sample_id_map_for_review(rows, n_samples=50, seed=42)
        s2 = sample_id_map_for_review(rows, n_samples=50, seed=42)
        self.assertEqual(len(s1), 50)
        self.assertEqual(s1, s2)
        strata_seen = {(r["entity_type"], r["match_type"]) for r in s1}
        self.assertEqual(
            strata_seen,
            {
                ("drug", "exact_id"),
                ("drug", "name"),
                ("drug", "synonym"),
                ("disease", "exact_id"),
                ("disease", "name"),
                ("disease", "synonym"),
            },
        )
        self.assertIn("verdict", s1[0])
        self.assertIn("note", s1[0])

    def test_load_and_compute_test_pool_coverage(self) -> None:
        rows = _make_sample_rows()
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "id_map.csv"
            with p.open("w", encoding="utf-8", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(EXPECTED_COLUMNS))
                writer.writeheader()
                writer.writerows(rows)
            loaded = load_id_map_rows(p)
            self.assertEqual(len(loaded), 80)

        cov = compute_test_pool_coverage(
            rows,
            diseases=["MONDO_0000000", "MONDO_9999999"],
            candidate_drugs=["CHEMBL0", "CHEMBL1", "CHEMBL_UNMAPPED"],
        )
        self.assertEqual(cov["eligible_test_diseases_mapped"], 1)
        self.assertEqual(cov["eligible_test_diseases_coverage_pct"], 50.0)
        self.assertEqual(cov["test_pool_drugs_mapped"], 2)
        self.assertEqual(cov["test_pool_drugs_coverage_pct"], 66.67)

    def test_review_verdicts_primary_overrides_provisional_and_filters_wrong(self) -> None:
        rows = _make_sample_rows()[:4]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            prov = tmp_dir / "prov.csv"
            prim = tmp_dir / "prim.csv"
            fieldnames = [*EXPECTED_COLUMNS, "verdict", "note"]

            with prov.open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=fieldnames)
                w.writeheader()
                w.writerow({**rows[0], "verdict": "correct", "note": "prov ok"})
                w.writerow({**rows[1], "verdict": "ambiguous", "note": "prov ambig"})
                w.writerow({**rows[2], "verdict": "wrong", "note": "prov bad"})

            # Person A fills only row 1 (wrong) and row 2 (ok override), leaves row 0 blank.
            with prim.open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=fieldnames)
                w.writeheader()
                w.writerow({**rows[0], "verdict": "", "note": ""})
                w.writerow({**rows[1], "verdict": "bad", "note": "A flagged wrong"})
                w.writerow({**rows[2], "verdict": "ok", "note": "A verified valid"})

            merged, excluded, summary = load_review_verdicts(prim, prov)
            self.assertEqual(len(merged), 3)
            self.assertEqual(excluded, {("drug", "CHEMBL1")})
            self.assertEqual(summary["primary_overrides"], 2)
            self.assertEqual(summary["provisional_used"], 1)
            self.assertEqual(summary["correct"], 2)
            self.assertEqual(summary["wrong"], 1)
            self.assertEqual(summary["precision_excl_ambiguous"], round(2 / 3, 4))

            kept = filter_id_map_rows(rows, excluded)
            self.assertEqual([r["optimuskg_id"] for r in kept], ["CHEMBL0", "CHEMBL2", "CHEMBL3"])

    def test_repo_provisional_id_map_check_passes_schema(self) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        prim = repo_root / "docs" / "id_map_check.csv"
        prov = repo_root / "docs" / "id_map_check_provisional.csv"
        if prov.exists():
            merged, excluded, summary = load_review_verdicts(prim, prov)
            self.assertEqual(summary["total"], 50)
            self.assertEqual(summary["pending"], 0)
            self.assertEqual(len(merged), 50)
            self.assertEqual(excluded, set())


if __name__ == "__main__":
    unittest.main()
