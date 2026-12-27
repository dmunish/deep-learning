"""The X7 diagnostics script reads the files every run writes and draws from them (no model, no GPU)."""

from __future__ import annotations

import csv
import json

from polarity.experiments import diagnostics_report as DR


def _run(grid, stage, cell, seed, *, contra=None):
    d = grid / stage / f"{cell}_s{seed}"
    d.mkdir(parents=True)
    bins = [{"degree_min": 1.0, "degree_max": 1.0, "n": 5, "mean_norm": 0.8}, {"degree_min": 2.0, "degree_max": 9.0, "n": 5, "mean_norm": 0.7}]
    diag = {"norm_vs_degree": {"spearman_all": -0.8, "spearman_drugs": -0.7, "bins_all": bins, "bins_drugs": bins},
            "score_vs_contra_count": {"mean_spearman": contra, "n_diseases": 0 if contra is None else 12},
            "polarity_drift": {"relation_angle": 1.9, "head_correlation": 0.7}}
    (d / "diagnostics.json").write_text(json.dumps(diag), encoding="utf-8")
    (d / "result.json").write_text(json.dumps({"epochs_run": 3, "best": {"epoch": 2}}), encoding="utf-8")
    with (d / "history.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["epoch", "L_BG", "L_IND", "L_CONTRA"])
        for e in (1, 2, 3):
            w.writerow([e, 1.0 / e, 1.2 / e, 0.9 / e])


def test_stage_and_split_are_read_from_the_folder_names(tmp_path):
    grid = tmp_path / "neg_sampling_grid"
    _run(grid, "stage2", "contra_global_static_a0.50", 42)
    _run(grid, "stage2_cold_drug_target_atc", "contra_global_static_a0.50", 42)
    _run(grid, "proposed_warm", "proposed_a0.25_lc0.5", 42, contra=0.2)
    (grid / "stage2" / "grid_results.csv").write_text("x\n", encoding="utf-8")  # a table, not a run
    runs = DR.find_runs(grid)
    assert sorted((r["kind"], r["split"]) for r in runs) == [("proposed", "warm"), ("stage2", "cold_drug_tanimoto"), ("stage2", "cold_drug_target_atc")]
    rows = DR.summary_rows(runs)
    assert {r["cell"] for r in rows} == {"contra_global_static_a0.50", "proposed_a0.25_lc0.5"}
    assert [r["score_contra_spearman"] for r in rows if r["split"] == "warm"] == [0.2]


def test_gate_cells_follow_the_gate_file(tmp_path):
    assert DR.gate_cells(tmp_path) == ("contra_global_static_a0.50", "proposed_a0.25_lc0.5")  # no gate file: the pilot's choice
    (tmp_path / "decision_gate.json").write_text(json.dumps({"baseline_cell": "a", "candidate_cell": "b"}), encoding="utf-8")
    assert DR.gate_cells(tmp_path) == ("a", "b")


def test_build_writes_the_table_and_four_figures(tmp_path):
    grid = tmp_path / "neg_sampling_grid"
    for seed in (42, 43):
        _run(grid, "stage1", "uniform_joint", seed)
        _run(grid, "stage2", "contra_global_static_a0.50", seed)
        _run(grid, "proposed", "proposed_a0.25_lc0.5", seed)
        _run(grid, "stage2_warm", "contra_global_static_a0.50", seed, contra=0.25)
    made = DR.build(tmp_path, tmp_path / "diagnostics")
    assert len(made) == 5
    assert all((tmp_path / "diagnostics" / m).stat().st_size > 0 for m in made)
    rows = list(csv.DictReader((tmp_path / "diagnostics" / "summary.csv").open(encoding="utf-8")))
    assert len(rows) == 8
