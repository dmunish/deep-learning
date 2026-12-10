import json
from pathlib import Path
import numpy as np
import polars as pl

from src.eval.metrics import evaluate_predictions
from src.eval.validate_predictions import validate_file


def _make_synthetic_study(n_diseases: int = 40, n_drugs: int = 60, seed: int = 42):
    rng = np.random.default_rng(seed)
    drugs = [f"DRUG_{i:03d}" for i in range(n_drugs)]
    drug_degrees = {d: int(rng.integers(5, 100)) for d in drugs}

    benefit_by_dis = {}
    harm_by_dis = {}
    pairs_by_dis = {}
    for d_idx in range(n_diseases):
        dis = f"DIS_{d_idx:03d}"
        chosen = rng.choice(drugs, size=10, replace=False)
        b_set = set(chosen[:5])
        h_set = set(chosen[5:])
        benefit_by_dis[dis] = b_set
        harm_by_dis[dis] = h_set
        pairs_by_dis[dis] = list(zip(sorted(b_set), sorted(h_set)))

    return drugs, drug_degrees, benefit_by_dis, harm_by_dis, pairs_by_dis


def _build_preds(drugs, benefit_by_dis, harm_by_dis, mode: str, seed: int = 42) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for dis_id in sorted(benefit_by_dis):
        b_set = benefit_by_dis[dis_id]
        h_set = harm_by_dis[dis_id]
        for drug_id in drugs:
            if mode == "perfect":
                score = 10.0 if drug_id in b_set else (-10.0 if drug_id in h_set else 0.0)
            elif mode == "reversed":
                score = -10.0 if drug_id in b_set else (10.0 if drug_id in h_set else 0.0)
            elif mode == "random":
                score = float(rng.normal())
            else:
                raise ValueError(mode)
            rows.append({
                "disease_id": dis_id,
                "drug_id": drug_id,
                "score": score,
                "model_name": mode,
                "split_id": "test_toy",
            })
    return pl.DataFrame(rows)


def test_perfect_ranker():
    drugs, degs, b_map, h_map, pairs = _make_synthetic_study(n_diseases=20, n_drugs=40)
    df = _build_preds(drugs, b_map, h_map, "perfect")
    res = evaluate_predictions(df, b_map, h_map, degs, pairs, n_draws=50, n_boot=100)
    nr = res["normalized_recovery"]
    assert res["coverage"] == 1.0
    assert nr["polarity_auroc"]["mean"] == 1.0
    assert nr["harm_at_10"]["mean"] == 0.0
    assert nr["hits_at_10"]["mean"] == 1.0
    assert nr["matched_pair_acc"]["mean"] == 1.0


def test_reversed_ranker():
    drugs, degs, b_map, h_map, pairs = _make_synthetic_study(n_diseases=20, n_drugs=40)
    df = _build_preds(drugs, b_map, h_map, "reversed")
    res = evaluate_predictions(df, b_map, h_map, degs, pairs, n_draws=50, n_boot=100)
    nr = res["normalized_recovery"]
    assert nr["polarity_auroc"]["mean"] == 0.0
    assert nr["harm_at_10"]["mean"] == 0.5  # 5 harm drugs in top 10
    assert nr["matched_pair_acc"]["mean"] == 0.0


def test_random_scorer_near_chance():
    drugs, degs, b_map, h_map, pairs = _make_synthetic_study(n_diseases=80, n_drugs=50)
    df = _build_preds(drugs, b_map, h_map, "random")
    res = evaluate_predictions(df, b_map, h_map, degs, pairs, n_draws=50, n_boot=100)
    nr = res["normalized_recovery"]
    assert 0.44 <= nr["polarity_auroc"]["mean"] <= 0.56
    assert 0.80 <= nr["lift_at_10"]["mean"] <= 1.20


def test_partial_coverage_benchmark_score():
    drugs, degs, b_map, h_map, pairs = _make_synthetic_study(n_diseases=10, n_drugs=40)
    df = _build_preds(drugs, b_map, h_map, "perfect")
    half_dis = sorted(b_map)[:5]
    df_half = df.filter(pl.col("disease_id").is_in(half_dis))
    res = evaluate_predictions(df_half, b_map, h_map, degs, pairs, n_draws=30, n_boot=100)
    assert res["coverage"] == 0.5
    assert res["normalized_recovery"]["polarity_auroc"]["mean"] == 1.0
    assert res["benchmark_score"]["polarity_auroc"]["mean"] == 0.75  # half 1.0, half 0.5


def test_validator_pass_and_fail(tmp_path: Path):
    good = tmp_path / "good.jsonl"
    rows = [
        {"disease_id": "D1", "drug_id": f"DRG{i}", "score": float(i), "model_name": "m", "split_id": "test"}
        for i in range(5)
    ]
    good.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    errs, summary = validate_file(good)
    assert errs == []
    assert summary["rows"] == 5

    bad = tmp_path / "bad.jsonl"
    bad_rows = [
        {"disease_id": "D1", "drug_id": "DRG0", "score": float("nan"), "model_name": "m", "split_id": "test"},
        {"disease_id": "D1", "drug_id": "DRG0", "score": 1.0, "model_name": "m", "split_id": "test"},
    ]
    bad.write_text("\n".join(json.dumps(r) for r in bad_rows), encoding="utf-8")
    errs_bad, _ = validate_file(bad)
    assert len(errs_bad) >= 2  # non-finite score + duplicate row
