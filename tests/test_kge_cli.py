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
