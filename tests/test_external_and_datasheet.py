"""M1.6 external check decision logic and M1.7 datasheet."""

from __future__ import annotations

import json

import polars as pl
import pytest

from polarity.data import datasheet, external_check as X
from polarity.data.mock import build_mock_benchmark


def labels(rows):
    return pl.DataFrame(rows, schema=["drug_id", "disease_id", "tier", "source"], orient="row")


def test_delta_counts_only_new_harm_labels_about_known_entities():
    old = labels([("A", "X", "withdrawn", "o"), ("B", "Y", "indication", "o")])
    new = labels([("A", "X", "withdrawn", "n"),  # unchanged
                  ("A", "Y", "warning_boxed", "n"),  # new label, known drug+disease -> counts
                  ("Z", "X", "withdrawn", "n"),  # new drug -> vocabulary change, not counted
                  ("B", "Y", "indication", "n")])  # not a harm tier
    d = X.snapshot_delta(old, new)
    assert d.select("drug_id", "disease_id").rows() == [("A", "Y")]


def test_decision_switches_to_pharmebinet_below_threshold():
    big = labels([(f"D{i}", "X", "withdrawn", "n") for i in range(10)])
    assert X.decide_check(big, min_delta=5)["choice"] == "open_targets_temporal"
    d = X.decide_check(big, min_delta=50)
    assert d["choice"] == "pharmebinet_fallback" and "falling back" in d["reason"]


def test_build_external_check_writes_chosen_labels_and_requires_fallback_data(tmp_path):
    old = labels([(f"D{i}", f"S{i}", "withdrawn", "o") for i in range(5)])
    new = labels([(f"D{i}", f"S{(i + 1) % 5}", "withdrawn", "n") for i in range(5)])
    dec = X.build_external_check(old, new, tmp_path / "a", min_delta=3)
    assert dec["choice"] == "open_targets_temporal" and (tmp_path / "a" / "external_labels.parquet").exists()
    with pytest.raises(ValueError):
        X.build_external_check(old, new, tmp_path / "b", min_delta=100)
    pb = labels([("D0", "S1", "contraindication_rel", "pb"), ("UNKNOWN", "S1", "contraindication_rel", "pb")])
    dec2 = X.build_external_check(old, new, tmp_path / "c", pharmebinet=pb, min_delta=100)
    assert dec2["choice"] == "pharmebinet_fallback" and dec2["pharmebinet_pairs"] == 1


def test_normalise_open_targets_explodes_chembl_lists():
    df = pl.DataFrame({"chemblIds": [["C1", "C2"], ["C3"]], "efoId": ["EFO_1", "EFO_2"]})
    out = X.normalise_open_targets(df, tier="warning_boxed", source="OT")
    assert sorted(out["drug_chembl"].to_list()) == ["C1", "C2", "C3"] and set(out["tier"]) == {"warning_boxed"}
    with pytest.raises(ValueError):
        X.normalise_open_targets(pl.DataFrame({"x": [1]}), tier="withdrawn", source="OT")


def test_datasheet_reflects_the_build(tmp_path):
    m = build_mock_benchmark(tmp_path)
    text = datasheet.render(json.loads((tmp_path / "manifest.json").read_text()))
    assert f"# Datasheet - Benchmark {m['version']}" in text and "`cold_drug_tanimoto`" in text and "PASS" in text and "FAIL" not in text
    gaps = datasheet.known_gaps(m)
    assert any("No external safety table" in g for g in gaps)  # the mock has no SIDEKICK etc.
    fallback = {**m, "split_report": {**m["split_report"], "cold_drug_umap": {"method": "svd_fallback"}}}
    assert any("umap-learn" in g for g in datasheet.known_gaps(fallback))  # SVD fallback is disclosed (independent of the installed env)
    assert any("DEC-017" in g for g in gaps) and any("flattened" in g for g in gaps)
    assert not any("No ATC table" in g for g in gaps)  # the mock supplies ATC


def test_datasheet_describes_the_sources_the_build_enabled(tmp_path):
    m = build_mock_benchmark(tmp_path)
    on = {**m, "label_sources": {**m["label_sources"], "enabled": ["sidekick", "chembl_withdrawn", "atc"],
                                 "external_report": {"sidekick.csv": {"input_rows": 200, "mapped": 118}}}}
    gaps = datasheet.known_gaps(on)
    assert any("SIDEKICK" in g and "59% of its rows link" in g for g in gaps)
    assert any("ChEMBL withdrawn list" in g for g in gaps) and any("mixes the two grouping keys" in g for g in gaps)
    off = datasheet.known_gaps({**m, "label_sources": {**m["label_sources"], "enabled": []}})
    assert not any("SIDEKICK (FDA" in g or "ChEMBL withdrawn list" in g for g in off)
