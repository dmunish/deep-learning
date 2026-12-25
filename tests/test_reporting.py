"""Tables and figures (M4.1) built from real (tiny) grid outputs."""

from __future__ import annotations

import json

import pytest

from polarity import reporting as RP
from polarity.models.kge import grid
from polarity.models.kge.trainer import TrainConfig
from polarity.data.mock import build_mock_benchmark


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    root = tmp_path_factory.mktemp("results")
    bench = tmp_path_factory.mktemp("bench")
    build_mock_benchmark(bench)
    base = TrainConfig(dim=8, epochs=2, batch_bg=64, n_neg=4, patience=50, max_steps_per_epoch=2)
    wanted = {"uniform_decoupled", "anchor_global_a0.50", "anchor_indonly_a0.50", "contra_indonly_dynamic_a0.15"}
    cells = [c for c in grid.neg_sampling_grid(base) if c[0] in wanted]
    grid.run_grid(bench, "cold_drug_tanimoto", cells, root / "neg_sampling_grid" / "stage1", log=lambda *_: None)
    (root / "llm_probe").mkdir()
    (root / "llm_probe" / "analysis.json").write_text(json.dumps({"paired": {"m": [
        {"a": "signed", "b": "zeroshot", "diff": 0.05, "lo": -0.01, "hi": 0.11, "p_bh": 0.08},
        {"a": "name_masked", "b": "signed", "diff": -0.03, "lo": -0.08, "hi": 0.02, "p_bh": 0.3}]}}))
    (root / "phase1_diagnostics").mkdir()
    (root / "phase1_diagnostics" / "degree_stratified_auroc.csv").write_text(
        "model,unmatched_auroc,degree_stratified_auroc\ndegree_prior,0.37,0.45\nllm_signed,0.80,0.80\n")
    return root


def test_pareto_data_marks_the_front():
    rows = [{"cell": "a", "hits_at_10": 0.3, "polarity_auroc": 0.4}, {"cell": "b", "hits_at_10": 0.1, "polarity_auroc": 0.6},
            {"cell": "c", "hits_at_10": 0.05, "polarity_auroc": 0.5}]
    d = RP.pareto_data(rows)
    assert {p["cell"] for p in d["points"] if p["front"]} == {"a", "b"}


def test_heatmap_separates_global_from_ind_only_scope():
    rows = [
        {"strategy": "contra", "stream_mode": "joint", "resample": "dynamic", "alpha": 0.5, "polarity_auroc": 0.6},
        {"strategy": "contra", "stream_mode": "decoupled", "resample": "dynamic", "alpha": 0.5, "polarity_auroc": 0.7},
        {"strategy": "contra", "stream_mode": "decoupled", "resample": "dynamic", "alpha": 0.15, "polarity_auroc": 0.65},
        {"strategy": "uniform", "stream_mode": "joint", "resample": "dynamic", "alpha": 0.0, "polarity_auroc": 0.5},
    ]
    d = RP.heatmap_data(rows)
    assert d["rows"] == ["contra / L_IND-only / dynamic", "contra / global / dynamic"] and d["alphas"] == [0.15, 0.5]
    assert d["values"][0] == [0.65, 0.7] and d["values"][1] == [None, 0.6]


def test_forest_data_puts_masked_comparisons_first():
    a = {"paired": {"m": [{"a": "signed", "b": "zeroshot", "diff": 0.1, "lo": 0, "hi": 0.2},
                          {"a": "name_masked", "b": "signed", "diff": -0.1, "lo": -0.2, "hi": 0.0}]}}
    f = RP.forest_data(a)
    assert f[0]["masked"] and not f[1]["masked"]


def test_main_table_prefers_seed_means_and_markdown_renders():
    grid_rows = [{"cell": "x", "model": "rotate", "hits_at_10": 0.1, "polarity_auroc": 0.5}]
    seeds = [{"cell": "x", "hits_at_10_mean": 0.12, "hits_at_10_sd": 0.01, "polarity_auroc_mean": 0.55, "polarity_auroc_sd": 0.02, "n_seeds": 3}]
    row = RP.main_table_rows(grid_rows, seeds)[0]
    assert row["hits_at_10"] == 0.12 and row["n_seeds"] == 3
    assert "| cell |" in RP.to_markdown([row]) and "0.120" in RP.to_markdown([row])


def test_build_all_draws_every_available_figure(results, tmp_path):
    pytest.importorskip("matplotlib")
    made = RP.build_all(results, tmp_path)
    assert set(made) == {"fig1_pareto.png", "fig2_neg_sampling_heatmap.png", "fig3_loss_curves.png",
                         "fig4_llm_forest.png", "fig5_degree_diagnostic.png"}
    assert all((tmp_path / f).stat().st_size > 1000 for f in made)


def test_build_all_skips_missing_inputs(tmp_path):
    pytest.importorskip("matplotlib")
    assert RP.build_all(tmp_path / "empty", tmp_path / "out") == []


def test_mechanism_series_and_plot(tmp_path):
    from polarity.reporting import mechanism_series, plot_mechanism

    table = [{"rho": r, "arm": a, "polarity_auroc": 0.5 + 0.1 * r, "degree_matched_polarity_auroc": 0.5,
              "activity_matched_polarity_auroc": None} for r in (0.0, 1.0) for a in ("x", "y")]
    ser = mechanism_series(table)
    assert ser["_rho"]["rho"] == [0.0, 1.0] and ser["overall"]["x"] == [0.5, 0.6]
    import math
    assert all(math.isnan(v) for v in ser["oracle-matched"]["x"])
    plot_mechanism(ser, tmp_path / "m.png")
    assert (tmp_path / "m.png").stat().st_size > 1000
