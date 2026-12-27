import csv

import pytest

from polarity.core import arms, config, paths
from polarity.data.mock import build_mock_benchmark
from polarity.models.kge import cli, grid
from polarity.models.kge.trainer import TrainConfig


@pytest.fixture()
def env(tmp_path, monkeypatch):
    monkeypatch.setenv(paths.ENV_DATA, str(tmp_path / "data"))
    monkeypatch.setenv(paths.ENV_RESULTS, str(tmp_path / "results"))
    monkeypatch.setenv(paths.ENV_VERSION, "r1")
    config.reload()
    build_mock_benchmark(paths.release_dir("r1"))
    yield tmp_path
    config.reload()


def test_stage_folders_are_plain_on_the_selection_split_and_suffixed_elsewhere():
    assert arms.selection_split() == "cold_drug_tanimoto"
    assert cli._stage_name("stage2", "cold_drug_tanimoto") == "stage2"
    assert cli._stage_name("stage2", "warm") == "stage2_warm"
    assert cli._stage_name("proposed", "double_cold") == "proposed_double_cold"


def _runs(folder):
    with (folder / "grid_results.csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_defaults_come_from_the_settled_plan_and_each_split_gets_its_own_folder(env):
    out = paths.results_dir("r1") / "neg_sampling_grid"
    first = [c[0] for c in grid.neg_sampling_grid(TrainConfig())][:1]  # promotion keeps the whole Pareto front, so one cell keeps the count exact
    common = ["--preset", "smoke", "--device", "cpu", "--no-temporal", "--out", str(out)]
    assert cli.main(["grid", "--stage", "1", "--only", *first, "--k-promote", "1", *common]) == 0
    assert {r["cell"] for r in _runs(out / "stage1")} == set(first) and {r["seed"] for r in _runs(out / "stage1")} == {"42"}  # one seed
    # stage 2 with no --split/--seeds: the selection split and every settled seed
    assert cli.main(["grid", "--stage", "2", "--k-promote", "1", *common]) == 0
    rows = _runs(out / "stage2")
    assert len({r["cell"] for r in rows}) == 1 and {r["seed"] for r in rows} == {str(s) for s in arms.seeds()}
    # another split goes to its own folder, still promoted from the selection split's stage 1
    assert cli.main(["grid", "--stage", "2", "--split", "warm", "--seeds", "42", "--k-promote", "1", *common]) == 0
    assert {r["cell"] for r in _runs(out / "stage2_warm")} == {r["cell"] for r in rows} and len(_runs(out / "stage2_warm")) == 1
    assert not (out / "stage2_cold_drug_tanimoto").exists()


def test_epoch_bench_separates_the_training_epoch_from_the_scoring_after_it(env):
    import json

    out = paths.results_dir("r1") / "bench"
    assert cli.main(["epoch-bench", "--preset", "smoke", "--device", "cpu", "--no-temporal", "--out", str(out)]) == 0
    rep = json.loads((out / "epoch_bench.json").read_text())
    # the whole one-epoch fit is the epoch plus the scoring of the validation, calibration and test sets
    assert rep["train_seconds_per_epoch"] > 0 and rep["scoring_seconds"] >= 0
    assert abs(rep["train_seconds_per_epoch"] + rep["scoring_seconds"] - rep["seconds_per_epoch"]) < 0.2
    assert rep["resume_ok"] is True


def test_one_only_list_serves_every_command_of_the_smoke_notebook(env):
    out = paths.results_dir("r1") / "neg_sampling_grid"
    only = ["--only", "uniform_joint", "proposed_a0.15_lc0.5"]  # a cell of each grid, as the smoke run sets it
    common = ["--preset", "smoke", "--device", "cpu", "--no-temporal", "--out", str(out)]
    assert cli.main(["grid", "--stage", "1", *only, *common]) == 0
    assert {r["cell"] for r in _runs(out / "stage1")} == {"uniform_joint"}  # the proposed-loss cell is not in stage 1
    assert cli.main(["proposed", "--seeds", "42", *only, *common]) == 0
    assert {r["cell"] for r in _runs(out / "proposed")} == {"proposed_a0.15_lc0.5"}  # and uniform_joint is not a proposed-loss cell
    with pytest.raises(SystemExit, match="no such cell"):  # a name no grid has is still an error
        cli.main(["proposed", "--seeds", "42", "--only", "uniform_jiont", *common])
    with pytest.raises(SystemExit, match="none of"):  # a real cell of another grid alone would run nothing: also an error
        cli.main(["proposed", "--seeds", "42", "--only", "uniform_joint", *common])


def test_tables_rebuilt_from_runs_done_one_cell_at_a_time_equal_the_tables_of_one_machine(env, tmp_path):
    import shutil

    cells = [c[0] for c in grid.neg_sampling_grid(TrainConfig())][:2]
    common = ["--preset", "smoke", "--device", "cpu", "--no-temporal"]
    whole = paths.results_dir("r1") / "whole"
    assert cli.main(["grid", "--stage", "1", "--only", *cells, *common, "--out", str(whole)]) == 0
    merged = tmp_path / "merged" / "stage1"
    for i, name in enumerate(reversed(cells)):  # one machine per cell, merged in the opposite order
        part = paths.results_dir("r1") / f"part{i}"
        assert cli.main(["grid", "--stage", "1", "--only", name, *common, "--out", str(part)]) == 0
        for d in (part / "stage1").glob("*_s*"):
            shutil.copytree(d, merged / d.name)
    assert not (merged / "grid_results.csv").exists()
    assert cli.main(["tables", "--out", str(merged)]) == 0
    for table in ("grid_results.csv", "grid_results_cal.csv"):
        rebuilt = list(csv.DictReader((merged / table).open(encoding="utf-8")))
        original = list(csv.DictReader((whole / "stage1" / table).open(encoding="utf-8")))
        drop = lambda rows: [{k: v for k, v in r.items() if k != "seconds"} for r in rows]  # noqa: E731  (wall-clock differs between runs)
        assert [r["cell"] for r in rebuilt] == cells and drop(rebuilt) == drop(original)  # same cells, same order, same scores


def test_heads_run_one_cell_at_a_time_give_the_table_of_one_machine(env):
    common = ["--preset", "smoke", "--device", "cpu", "--no-temporal"]
    whole = paths.results_dir("r1") / "kge_heads_whole"
    assert cli.main(["heads", *common, "--out", str(whole)]) == 0
    apart = paths.results_dir("r1") / "kge_heads_apart"
    names = [c[0] for c in grid.head_ablation_cells(TrainConfig())]
    for name in names:  # what each machine of the Modal run does: its own cell, its own table, which is then dropped
        assert cli.main(["heads", *common, "--only", name, "--out", str(apart)]) == 0
        (apart / "heads_results.csv").unlink()
    assert cli.main(["tables", "--heads", "--out", str(apart)]) == 0
    assert (apart / "heads_results.csv").read_bytes() == (whole / "heads_results.csv").read_bytes()
    assert len((apart / "heads_results.csv").read_text(encoding="utf-8").splitlines()) == 1 + 3 * len(names)  # three heads a cell
    with pytest.raises(SystemExit, match="no such cell"):
        cli.main(["heads", *common, "--only", "heads_nope_warm", "--out", str(apart)])
