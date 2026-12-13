"""Tests for the M5 evaluation CLI (src/eval/run.py) on a small synthetic benchmark.

Fixture: 30 test-split drugs D00..D29 (plus 3 train drugs T0..T2), 6 diseases X0..X5.
Disease i has benefit {D(3i), D(3i+1)} and Tier-1 harm {D(3i+2)}; X0..X2 also have a disjoint
Tier-2 harm drug. Known outcomes: a perfect ranking has Polarity AUROC 1.0 and Harm@10 0.0, a
reversed ranking has AUROC 0.0 and Harm@10 0.1.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import polars as pl
import pytest

from src.eval import run as eval_run

POOL = [f"D{i:02d}" for i in range(30)]
TRAIN = ["T0", "T1", "T2"]
DISEASES = [f"X{i}" for i in range(6)]


def _benefit(i: int) -> list[str]:
    return [POOL[(3 * i) % 30], POOL[(3 * i + 1) % 30]]


def _harm1(i: int) -> str:
    return POOL[(3 * i + 2) % 30]


def _sets_df() -> pl.DataFrame:
    rows = []
    for i, dis in enumerate(DISEASES):
        for d in _benefit(i):
            rows.append((dis, d, "benefit", 0))
        rows.append((dis, _harm1(i), "harm", 1))
    # Tier-2 harm for X0..X2 (drugs unused elsewhere in that disease)
    for i in range(3):
        rows.append((DISEASES[i], POOL[20 + i], "harm", 2))
    # Items that must be ignored: harm drug in the train split, benefit drug outside the pool
    rows.append(("X0", "T0", "harm", 1))
    rows.append(("X0", "T1", "benefit", 0))
    return pl.DataFrame(rows, schema=["disease_id", "drug_id", "label", "tier"], orient="row")


def _splits_df() -> pl.DataFrame:
    rows = [(d, "test") for d in POOL] + [(d, "train") for d in TRAIN]
    return pl.DataFrame(rows, schema=["drug_id", "split"], orient="row")


def _edges_df() -> pl.DataFrame:
    rows = []
    for k, d in enumerate(POOL):
        for g in range(k % 5 + 1):  # drug degree 1..5
            rows.append((d, f"G{g}", "DRG-GEN"))
    for i, dis in enumerate(DISEASES):
        for g in range(i + 1):  # disease degree 1..6
            rows.append((dis, f"G{g}", "DIS-GEN"))
    rows.append(("D00", "D01", "DRG-DRG"))  # counts for both endpoints
    return pl.DataFrame(rows, schema=["from", "to", "label"], orient="row")


def _nodes_df() -> pl.DataFrame:
    area = {0: ["AREA_A"], 1: ["AREA_A"], 2: ["AREA_A"], 3: ["AREA_A"], 4: ["AREA_B"], 5: ["AREA_B", "AREA_A"]}
    rows = [(dis, "DIS", json.dumps({"therapeutic_areas": area[i]})) for i, dis in enumerate(DISEASES)]
    return pl.DataFrame(rows, schema=["id", "label", "properties"], orient="row")


def _write_preds(path: Path, score_fn, model: str = "m", diseases=DISEASES, extra_rows=()) -> Path:
    with path.open("w", encoding="utf-8") as fh:
        for i, dis in enumerate(DISEASES):
            if dis not in diseases:
                continue
            for d in POOL:
                fh.write(json.dumps({"disease_id": dis, "drug_id": d, "score": score_fn(i, d), "model_name": model, "split_id": "test_v1"}) + "\n")
        for row in extra_rows:
            fh.write(json.dumps(row) + "\n")
    return path


def _perfect(i: int, d: str) -> float:
    if d in _benefit(i):
        return 1.0
    if d == _harm1(i):
        return -1.0
    return 0.0


def _reversed(i: int, d: str) -> float:
    return -_perfect(i, d)


@pytest.fixture()
def bench(tmp_path: Path) -> dict[str, Path]:
    paths = {
        "sets": tmp_path / "sets.parquet",
        "splits": tmp_path / "splits.parquet",
        "edges": tmp_path / "edges.parquet",
        "nodes": tmp_path / "nodes.parquet",
    }
    _sets_df().write_parquet(paths["sets"])
    _splits_df().write_parquet(paths["splits"])
    _edges_df().write_parquet(paths["edges"])
    _nodes_df().write_parquet(paths["nodes"])
    return paths


def _run(bench, tmp_path, preds, *extra) -> tuple[int, list[dict]]:
    out = tmp_path / "out.csv"
    rc = eval_run.main(
        [
            "--predictions", *map(str, preds),
            "--sets", str(bench["sets"]),
            "--splits", str(bench["splits"]),
            "--train-edges", str(bench["edges"]),
            "--nodes", str(bench["nodes"]),
            "--n-boot", "50", "--n-draws", "20",
            "--out-csv", str(out),
            *extra,
        ]
    )
    rows = list(csv.DictReader(out.open(encoding="utf-8"))) if out.exists() else []
    return rc, rows


def _get(rows, model="m", tier="tier_1", breakdown="overall", group="all", scope="normalized_recovery", metric="polarity_auroc"):
    sel = [r for r in rows if (r["model"], r["tier"], r["breakdown"], r["group"], r["scope"], r["metric"]) == (model, tier, breakdown, group, scope, metric)]
    assert len(sel) == 1, f"expected exactly one row, got {len(sel)}"
    return float(sel[0]["mean"])


def test_perfect_and_reversed_rankings(bench, tmp_path):
    perfect = _write_preds(tmp_path / "p.jsonl", _perfect, model="perfect")
    reverse = _write_preds(tmp_path / "r.jsonl", _reversed, model="reversed")
    rc, rows = _run(bench, tmp_path, [perfect, reverse])
    assert rc == 0
    assert _get(rows, "perfect", metric="polarity_auroc") == 1.0
    assert _get(rows, "perfect", metric="harm_at_10") == 0.0
    assert _get(rows, "perfect", metric="hits_at_10") == 1.0
    assert _get(rows, "reversed", metric="polarity_auroc") == 0.0
    assert _get(rows, "reversed", metric="harm_at_10") == pytest.approx(0.1)
    assert _get(rows, "reversed", metric="hits_at_10") == 0.0


def test_out_of_pool_sets_are_excluded_and_rows_dropped(bench, tmp_path, capsys):
    extra = [{"disease_id": "X0", "drug_id": "T0", "score": 99.0, "model_name": "m", "split_id": "test_v1"}]
    preds = _write_preds(tmp_path / "p.jsonl", _perfect, extra_rows=extra)
    rc, rows = _run(bench, tmp_path, [preds])
    assert rc == 0
    # T0 scored 99 would be the top-ranked "harm" drug for X0 if it leaked into evaluation.
    assert _get(rows, metric="harm_at_10") == 0.0
    assert _get(rows, metric="polarity_auroc") == 1.0
    assert "dropped 1 of" in capsys.readouterr().err


def test_tiers_are_evaluated_separately(bench, tmp_path):
    preds = _write_preds(tmp_path / "p.jsonl", _perfect)
    rc, rows = _run(bench, tmp_path, [preds], "--harm-tiers", "1", "2")
    assert rc == 0
    assert _get(rows, tier="tier_1", metric="polarity_auroc") == 1.0
    # Tier-2 harm drugs (D20..D22) are unscored-neutral (0.0) while benefit drugs score 1.0.
    assert _get(rows, tier="tier_2", metric="polarity_auroc") == 1.0
    t2 = [r for r in rows if r["tier"] == "tier_2" and r["breakdown"] == "overall" and r["metric"] == "polarity_auroc"]
    assert {int(r["n_eligible_diseases"]) for r in t2} == {3}  # only X0..X2 have a Tier-2 harm set
    t1 = [r for r in rows if r["tier"] == "tier_1" and r["breakdown"] == "overall" and r["metric"] == "polarity_auroc"]
    assert {int(r["n_eligible_diseases"]) for r in t1} == {6}


def test_partial_coverage_separates_recovery_from_benchmark(bench, tmp_path):
    preds = _write_preds(tmp_path / "p.jsonl", _perfect, diseases=DISEASES[:3])
    rc, rows = _run(bench, tmp_path, [preds])
    assert rc == 0
    cov = {float(r["coverage"]) for r in rows if r["breakdown"] == "overall"}
    assert cov == {0.5}
    assert _get(rows, scope="normalized_recovery", metric="polarity_auroc") == 1.0
    # Uncovered half is filled with the chance floor (0.5): (3*1.0 + 3*0.5) / 6
    assert _get(rows, scope="benchmark_score", metric="polarity_auroc") == pytest.approx(0.75)


def test_area_breakdown_and_small_group_skipped(bench, tmp_path, capsys):
    preds = _write_preds(tmp_path / "p.jsonl", _perfect)
    rc, rows = _run(bench, tmp_path, [preds], "--breakdown", "area", "--min-group-diseases", "3")
    assert rc == 0
    groups = {r["group"] for r in rows if r["breakdown"] == "area"}
    # AREA_A: X0..X3 and X5 (5 diseases); AREA_B: X4, X5 (2 diseases, below the threshold)
    assert groups == {"AREA_A"}
    assert "area=AREA_B" in capsys.readouterr().err
    assert {int(r["n_eligible_diseases"]) for r in rows if r["breakdown"] == "area"} == {5}


def test_degree_terciles_partition_the_eligible_diseases(bench, tmp_path):
    preds = _write_preds(tmp_path / "p.jsonl", _perfect)
    rc, rows = _run(bench, tmp_path, [preds], "--breakdown", "degree", "--min-group-diseases", "1")
    assert rc == 0
    sizes = {r["group"]: int(r["n_eligible_diseases"]) for r in rows if r["breakdown"] == "degree" and r["metric"] == "polarity_auroc" and r["scope"] == "normalized_recovery"}
    assert set(sizes) == {"T1_low", "T2_mid", "T3_high"}
    assert sum(sizes.values()) == 6


def test_degree_terciles_keep_ties_together():
    groups = eval_run.degree_terciles({"a": 1, "b": 1, "c": 1, "d": 1, "e": 9, "f": 9}, list("abcdef"))
    assert groups["a"] == groups["b"] == groups["c"] == groups["d"]
    assert groups["e"] == groups["f"] == "T3_high"


def test_drug_degree_matches_baseline_convention():
    deg = eval_run.drug_degrees_from_edges(_edges_df(), set(POOL))
    # D00: k=0 -> 1 DRG-GEN edge, plus the DRG-DRG edge; D01: k=1 -> 2 DRG-GEN edges, plus DRG-DRG.
    assert deg["D00"] == 2
    assert deg["D01"] == 3
    assert deg["D04"] == 5  # k=4 -> 5 edges
    # DRG-DRG counts once per endpoint, exactly like GraphBaselines.drug_degree
    from src.models.baselines import GraphBaselines

    gb = GraphBaselines(_edges_df())
    assert all(deg[d] == gb.drug_degree.get(d, 0) for d in POOL)


def test_matched_pairs_are_tier_filtered_and_pool_restricted(bench, tmp_path):
    pairs = pl.DataFrame(
        [
            ("X0", _benefit(0)[0], _harm1(0), 1),
            ("X1", _benefit(1)[0], _harm1(1), 1),
            ("X0", "T1", _harm1(0), 1),  # benefit drug outside the pool: dropped
            ("X0", _benefit(0)[1], POOL[20], 2),  # Tier-2 pair: not used for tier_1
        ],
        schema=["disease_id", "benefit_drug_id", "harm_drug_id", "tier"],
        orient="row",
    )
    got = eval_run.matched_pairs_for_tier(pairs, set(POOL), 1)
    assert got == {"X0": [(_benefit(0)[0], _harm1(0))], "X1": [(_benefit(1)[0], _harm1(1))]}
    pairs_path = tmp_path / "pairs.parquet"
    pairs.write_parquet(pairs_path)
    preds = _write_preds(tmp_path / "p.jsonl", _perfect)
    rc, rows = _run(bench, tmp_path, [preds], "--matched-pairs", str(pairs_path))
    assert rc == 0
    assert _get(rows, metric="matched_pair_acc") == 1.0


def test_duplicate_rows_fail_validation(bench, tmp_path, capsys):
    preds = _write_preds(tmp_path / "p.jsonl", _perfect)
    with preds.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"disease_id": "X0", "drug_id": "D00", "score": 1.0, "model_name": "m", "split_id": "test_v1"}) + "\n")
    rc, rows = _run(bench, tmp_path, [preds])
    assert rc == 1
    assert rows == []
    assert "failed schema validation" in capsys.readouterr().err


def test_area_breakdown_requires_nodes(bench, tmp_path):
    preds = _write_preds(tmp_path / "p.jsonl", _perfect)
    with pytest.raises(ValueError, match="--nodes"):
        eval_run.evaluate_files(
            [preds],
            pl.read_parquet(bench["sets"]),
            pl.read_parquet(bench["splits"]),
            pl.read_parquet(bench["edges"]),
            breakdowns=["area"],
        )


def test_output_is_deterministic(bench, tmp_path):
    preds = _write_preds(tmp_path / "p.jsonl", _reversed)
    _, first = _run(bench, tmp_path, [preds], "--breakdown", "degree", "--min-group-diseases", "1")
    _, second = _run(bench, tmp_path, [preds], "--breakdown", "degree", "--min-group-diseases", "1")
    assert first == second and first


# ---- DEC-015 part 2: with / without flagged pairs


def test_flagged_pairs_reads_the_chosen_column():
    flags = pl.DataFrame(
        {
            "disease_id": ["X0", "X1", "X2"],
            "drug_id": ["a", "b", "c"],
            "has_path": [True, True, False],
            "path_after_mask": [True, False, False],
        }
    )
    assert eval_run.flagged_pairs(flags) == {("X0", "a")}
    assert eval_run.flagged_pairs(flags, "has_path") == {("X0", "a"), ("X1", "b")}
    with pytest.raises(ValueError):
        eval_run.flagged_pairs(flags, "nope")


def test_drop_flagged_removes_pairs_from_sets_and_matched_pairs():
    ben = {"X0": {"b1", "b2"}, "X1": {"b3"}}
    har = {"X0": {"h1"}, "X1": {"h2"}}
    mat = {"X0": [("b1", "h1"), ("b2", "h1")], "X1": [("b3", "h2")]}
    b, h, m = eval_run.drop_flagged(ben, har, mat, {("X0", "h1"), ("X1", "b3")})
    assert b == {"X0": {"b1", "b2"}, "X1": set()}
    assert h == {"X0": set(), "X1": {"h2"}}
    assert m == {}  # every pair has a flagged side
    b, h, m = eval_run.drop_flagged(ben, har, mat, {("X0", "b2")})
    assert m == {"X0": [("b1", "h1")], "X1": [("b3", "h2")]}
    assert eval_run.drop_flagged(ben, har, None, {("X0", "b2")})[2] is None
    assert ben["X0"] == {"b1", "b2"}  # inputs untouched


def test_exclude_flagged_cli_removes_the_disease_and_prediction_rows(bench, tmp_path):
    preds = _write_preds(tmp_path / "p.jsonl", _perfect)
    rc, base = _run(bench, tmp_path, [preds])
    assert rc == 0
    n_all = int(next(r for r in base if r["breakdown"] == "overall" and r["metric"] == "polarity_auroc")["n_eligible_diseases"])
    # flag every Tier 1 harm drug of disease X0
    harm1 = [("X0", _harm1(0))]
    flags = pl.DataFrame(
        {"disease_id": [d for d, _ in harm1], "drug_id": [g for _, g in harm1],
         "path_after_mask": [True], "has_path": [True]}
    )
    fp = tmp_path / "flags.parquet"
    flags.write_parquet(fp)
    rc, ex = _run(bench, tmp_path, [preds], "--exclude-flagged", str(fp))
    assert rc == 0
    n_ex = int(next(r for r in ex if r["breakdown"] == "overall" and r["metric"] == "polarity_auroc")["n_eligible_diseases"])
    assert n_ex == n_all - 1
    rc, _ = _run(bench, tmp_path, [preds], "--exclude-flagged", str(fp), "--flag-column", "nope")
    assert rc == 1
