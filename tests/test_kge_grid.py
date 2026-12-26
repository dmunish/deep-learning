"""Grid definitions, resumable cell runner, promotion and diagnostics (M2.2-M2.6)."""

from __future__ import annotations

import csv
import gzip
import json
import math

import numpy as np
import pytest
import torch

from polarity.eval import harness as H
from polarity.models.kge import diagnostics as D
from polarity.models.kge import grid, models
from polarity.models.kge.data import load_graph
from polarity.models.kge.trainer import TrainConfig, Trainer
from polarity.data.mock import build_mock_benchmark


@pytest.fixture(scope="module")
def bench(tmp_path_factory):
    d = tmp_path_factory.mktemp("grid_mock")
    build_mock_benchmark(d)
    return d


def tiny() -> TrainConfig:
    return TrainConfig(dim=8, epochs=2, batch_bg=64, n_neg=4, patience=50, max_steps_per_epoch=3, lr=5e-3)


def test_neg_grid_covers_every_axis_and_has_unique_cells():
    cells = grid.neg_sampling_grid(tiny())
    names = [n for n, _ in cells]
    assert len(names) == len(set(names))
    cfgs = [c for _, c in cells]
    assert {c.neg.strategy for c in cfgs} == {"uniform", "contra", "degree", "pu"}
    assert {c.stream_mode for c in cfgs} == {"joint", "decoupled"}
    assert {c.neg.resample for c in cfgs} == {"static", "dynamic"}
    assert {c.neg.alpha for c in cfgs if c.neg.strategy == "contra"} >= set(grid.ALPHAS) | {0.5}
    assert any(n == "anchor_global_a0.50" for n in names) and any(n == "anchor_indonly_a0.50" for n in names)


def test_proposed_grid_is_decoupled_curriculum_only_in_ind():
    for _, c in grid.proposed_grid(tiny()):
        assert c.stream_mode == "decoupled" and c.neg.schedule == "curriculum" and c.neg.strategy == "contra"
        assert c.loss == "nssa"  # loss family fixed across M2.3-M2.4


def test_head_ablation_cells_commit_to_rotate_and_complex_only():
    cells = grid.head_ablation_cells(tiny())
    assert {c.model for _, _, c in cells} == {"rotate", "complex"}
    assert {s for _, s, _ in cells} == {"warm", "cold_drug_tanimoto"}


def test_run_cell_keeps_the_model_diagnostics_after_deleting_the_weights(bench, tmp_path):
    g = load_graph(bench, "warm")
    grid.run_cell(g, "d", tiny(), tmp_path, log=lambda *_: None)
    cell = tmp_path / f"d_s{tiny().seed}"
    diag = json.loads((cell / D.DIAGNOSTICS_FILE).read_text(encoding="utf-8"))  # must be strict JSON: no bare NaN
    assert set(diag) == {"norm_vs_degree", "score_vs_contra_count", "polarity_drift"}
    nd = diag["norm_vs_degree"]
    assert nd["bins_all"] and sum(b["n"] for b in nd["bins_all"]) > sum(b["n"] for b in nd["bins_drugs"]) > 0
    assert all(b["degree_min"] <= b["degree_max"] for b in nd["bins_all"])
    assert 0 <= diag["polarity_drift"]["relation_angle"] <= math.pi + 1e-6
    assert not list(cell.glob("ckpt/*.pt"))  # weights are gone; the diagnostics are what is left of the model


def test_diagnostic_json_has_no_nan():
    out = D._clean({"a": float("nan"), "b": [1.0, float("nan")], "c": {"d": 2.0}})
    assert out == {"a": None, "b": [1.0, None], "c": {"d": 2.0}}
    json.dumps(out, allow_nan=False)


def test_run_cell_persists_and_skips_completed(bench, tmp_path):
    g = load_graph(bench, "cold_drug_tanimoto")
    logs: list[str] = []
    res = grid.run_cell(g, "c1", tiny(), tmp_path, heads=("ind", "diff", "dual"), log=logs.append)
    d = tmp_path / "c1_s42"
    for f in ("result.json", "history.csv", "preds_test.jsonl.gz", "preds_cal.jsonl.gz"):
        assert (d / f).exists(), f
    assert set(res["heads"]) == {"ind", "diff", "dual"}
    with gzip.open(d / "preds_test.jsonl.gz", "rt", encoding="utf-8") as fh:
        row0 = json.loads(fh.readline())
    assert {"disease_id", "drug_id", "score", "model_name", "split_id"} <= set(row0)
    again = grid.run_cell(g, "c1", tiny(), tmp_path, log=logs.append)
    assert any("[skip]" in m for m in logs) and again["best"] == res["best"]


def test_predictions_pass_phase1_validator(bench, tmp_path):
    from polarity.eval.predictions import validate_file

    g = load_graph(bench, "cold_drug_tanimoto")
    grid.run_cell(g, "v", tiny(), tmp_path, log=lambda *_: None)
    errors, _ = validate_file(tmp_path / "v_s42" / "preds_test.jsonl.gz")
    assert errors == []


def test_run_grid_writes_table_and_seed_aggregation(bench, tmp_path):
    cells = [c for c in grid.neg_sampling_grid(tiny()) if c[0] == "uniform_decoupled"]
    rows = grid.run_grid(bench, "cold_drug_tanimoto", cells, tmp_path, seeds=(1, 2, 3), log=lambda *_: None)
    assert len(rows) == 3 and (tmp_path / "grid_results.csv").exists()
    agg = grid.aggregate_seeds(rows)
    assert agg[0]["n_seeds"] == 3 and "polarity_auroc_sd" in agg[0]
    with open(tmp_path / "grid_results.csv", encoding="utf-8") as fh:
        assert len(list(csv.DictReader(fh))) == 3


def test_pareto_front_and_promote(tmp_path):
    rows = [{"hits_at_10": 0.1, "polarity_auroc": 0.5}, {"hits_at_10": 0.3, "polarity_auroc": 0.4},
            {"hits_at_10": 0.05, "polarity_auroc": 0.7}, {"hits_at_10": 0.04, "polarity_auroc": 0.45}]
    front = grid.pareto_front(rows)
    assert {(r["hits_at_10"], r["polarity_auroc"]) for r in front} == {(0.1, 0.5), (0.3, 0.4), (0.05, 0.7)}
    for name, (h, a) in {"a": (0.1, 0.5), "b": (0.3, 0.4), "c": (0.05, 0.7), "d": (0.04, 0.45)}.items():
        p = tmp_path / f"{name}_s42"
        p.mkdir()
        (p / "result.json").write_text(json.dumps({"metrics": {"val": {"hits_at_10": h, "polarity_auroc": a}}}))
    got = grid.promote(tmp_path, k=2)
    assert set(got) == {"a", "b", "c"}  # the whole front is kept even if it exceeds k
    assert "d" not in got


# ----------------------------------------------------------------------------- diagnostics


def test_spearman_known_values():
    assert D.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert D.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert math.isnan(D.spearman([1, 1, 1], [1, 2, 3]))


def test_contra_count_prior_ignores_disease_and_ranks_clean_drugs_first(bench):
    g = load_graph(bench, "warm")
    ev = H.make_eval_set(g.labels, g.matched, "warm", "test")
    s = D.contra_count_scores(g, ev)
    assert len({tuple(sorted(r.items())) for r in s.values()}) == 1  # identical for every disease
    counts = D.train_contra_counts(g)
    row = next(iter(s.values()))
    for d, v in row.items():
        assert v == -float(counts.get(d, 0))
    assert H.evaluate(s, ev)["disease_coverage"] > 0


def test_diagnostics_on_trained_model(bench, tmp_path):
    g = load_graph(bench, "cold_drug_tanimoto")
    tr = Trainer(g, tiny(), tmp_path / "ck")
    res = tr.fit()
    curves = D.loss_curves(res["history"])
    assert len(curves["L_IND"]) == res["epochs_run"] and not any(math.isnan(x) for x in curves["L_BG"])
    nd = D.norm_vs_degree(tr.model, g)
    assert len(nd["degree"]) == len(nd["norm"]) > 0 and -1 <= nd["spearman_all"] <= 1
    ev = tr.ev["test"]
    # cold-start drugs have zero training contraindications, so the correlation is undefined there ...
    assert D.score_vs_contra_count(res["scores"]["test"], g)["n_diseases"] == 0
    # ... and meaningful on a warm split, where drugs keep their label edges
    gw = load_graph(bench, "warm")
    trw = Trainer(gw, tiny(), tmp_path / "ckw")
    sw = trw.fit()
    assert D.score_vs_contra_count(sw["scores"]["test"], gw)["n_diseases"] > 0
    drift = D.polarity_drift(tr.model, g, ev)
    assert 0 <= drift["relation_angle"] <= math.pi + 1e-6


def test_polarity_drift_zero_when_relations_identical():
    g = type("G", (), {})()
    g.rel_ind, g.rel_contra = 0, 1
    g.entity2id, g.scorable_drugs = {}, set()
    m = models.RotatE(5, 2, 4)
    with torch.no_grad():
        m.rel.weight[1] = m.rel.weight[0]
    ev = type("E", (), {"pool": set(), "diseases": []})()
    assert D.polarity_drift(m, g, ev)["relation_angle"] == pytest.approx(0.0, abs=1e-6)
