"""Tests for ``src/data/gate2_manifest.py``."""

from __future__ import annotations

import json

import polars as pl
import pytest

from src.data import gate2_manifest as g


def make_data(root):
    for rel, n in (
        ("harm_benefit_sets.parquet", 3),
        ("splits_v1.parquet", 2),
        ("matched_pairs_v1.parquet", 1),
        ("train_subgraph/nodes.parquet", 4),
        ("train_subgraph/edges.parquet", 5),
        ("drug_centric_subgraph/nodes.parquet", 6),
        ("drug_centric_subgraph/edges.parquet", 7),
    ):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        pl.DataFrame({"x": list(range(n))}).write_parquet(p)


def test_manifest_records_hash_size_and_rows_and_skips_the_optional_file(tmp_path):
    make_data(tmp_path)
    m = g.build_manifest(tmp_path)
    assert m["benchmark_version"] == "v1"
    assert set(m["files"]) == set(g.REQUIRED_FILES)  # matched_pairs_tier2_v1 is optional and absent
    assert m["files"]["train_subgraph/edges.parquet"]["rows"] == 5
    assert len(m["files"]["splits_v1.parquet"]["sha256"]) == 64
    assert m["files"]["splits_v1.parquet"]["bytes"] == (tmp_path / "splits_v1.parquet").stat().st_size


def test_optional_tier2_pairs_are_included_when_present(tmp_path):
    make_data(tmp_path)
    pl.DataFrame({"x": [1, 2]}).write_parquet(tmp_path / "matched_pairs_tier2_v1.parquet")
    assert g.build_manifest(tmp_path)["files"]["matched_pairs_tier2_v1.parquet"]["rows"] == 2


def test_missing_required_file_is_an_error(tmp_path):
    make_data(tmp_path)
    (tmp_path / "splits_v1.parquet").unlink()
    with pytest.raises(FileNotFoundError, match="splits_v1.parquet"):
        g.build_manifest(tmp_path)


def test_verify_passes_for_the_same_copy_and_flags_changed_or_missing_files(tmp_path):
    make_data(tmp_path)
    m = g.build_manifest(tmp_path)
    assert g.verify(tmp_path, m) == []
    pl.DataFrame({"x": [9, 9, 9]}).write_parquet(tmp_path / "harm_benefit_sets.parquet")  # same name, other content
    (tmp_path / "train_subgraph" / "nodes.parquet").unlink()
    problems = g.verify(tmp_path, m)
    assert any(p.startswith("CHANGED") and "harm_benefit_sets.parquet" in p for p in problems)
    assert any(p.startswith("MISSING") and "train_subgraph/nodes.parquet" in p for p in problems)
    assert len(problems) == 2


def test_cli_writes_manifest_and_verify_exit_codes(tmp_path):
    make_data(tmp_path)
    out = tmp_path / "m.json"
    assert g.main(["--data-dir", str(tmp_path), "--out", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["files"]["harm_benefit_sets.parquet"]["rows"] == 3
    assert g.main(["--data-dir", str(tmp_path), "--verify", str(out)]) == 0
    pl.DataFrame({"x": [7]}).write_parquet(tmp_path / "matched_pairs_v1.parquet")  # same row count, other content
    assert g.main(["--data-dir", str(tmp_path), "--verify", str(out)]) == 1
