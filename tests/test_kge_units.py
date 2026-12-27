import csv
import json

import pytest

from polarity.core import arms, config, paths
from polarity.data.mock import build_mock_benchmark
from polarity.models.kge import cli, grid, units
from polarity.models.kge.trainer import TrainConfig


def _fake_stage1(folder, cells):
    for i, name in enumerate(cells):  # validation scores that trade hits against AUROC, so the Pareto front has several cells
        d = folder / f"{name}_s{arms.seeds()[0]}"
        d.mkdir(parents=True)
        (d / "result.json").write_text(json.dumps({"metrics": {"val": {"hits_at_10": 0.10 + 0.01 * i, "polarity_auroc": 0.70 - 0.01 * i}}}))


def test_x1_is_one_unit_per_cell_with_the_first_seed_on_the_selection_split():
    us = units.x1_units()
    assert [u.cell for u in us] == [c[0] for c in grid.neg_sampling_grid(TrainConfig())] and len(us) == 26
    assert {(u.kind, u.split, u.seed) for u in us} == {("stage1", arms.selection_split(), arms.seeds()[0])}
    assert len({u.id for u in us}) == 26


def test_proposed_units_need_no_stage_one_and_cover_every_split_and_seed_of_the_plan():
    us = units.x2_units(["proposed"])
    plan = arms.stage2_plan()
    assert len(us) == len(grid.proposed_grid(TrainConfig())) * sum(plan.values())
    assert {(u.split, u.seed) for u in us} == {(s, seed) for s in plan for seed in arms.seeds_for(s, plan)}
    assert all(u.kind == "proposed" for u in us)


def test_stage2_units_wait_for_a_complete_stage_one_then_follow_the_notebooks_loops(tmp_path):
    cells = [c[0] for c in grid.neg_sampling_grid(TrainConfig())]
    with pytest.raises(SystemExit, match="not complete"):
        units.x2_units(["stage2"], tmp_path / "nope")
    stage1 = tmp_path / "stage1"
    _fake_stage1(stage1, cells[:-1])
    with pytest.raises(SystemExit, match="not complete"):
        units.x2_units(["stage2"], stage1)
    _fake_stage1(stage1, cells[-1:])
    us = units.x2_units(["stage2", "proposed"], stage1)
    promoted = grid.promote(stage1, arms.k_promote())
    plan, extra = arms.stage2_plan(), arms.promoted_extra_plan()
    stage2 = [u for u in us if u.kind == "stage2"]
    assert len(stage2) == len(promoted) * (sum(plan.values()) + sum(extra.values()))
    assert {u.cell for u in stage2} == set(promoted)
    assert {u.split for u in stage2} == set(plan) | set(extra)
    assert len({u.id for u in us}) == len(us)  # no run twice


def test_a_unit_survives_the_trip_to_the_machine_and_names_the_folder_the_notebook_writes():
    u = units.Unit("stage2", "warm", "uniform_joint", 43)
    assert units.Unit.parse(u.key) == u and "|" not in u.id
    assert u.run_dir == "stage2_warm/uniform_joint_s43"  # other splits get their own folder, as in cli._stage_name
    assert units.Unit("stage2", arms.selection_split(), "uniform_joint", 42).run_dir == "stage2/uniform_joint_s42"
    assert units.Unit("proposed", "warm", "proposed_a0.15_lc1", 42).stage_dir == "proposed_warm"
    a = u.cli_args("B", "cuda", "full", "O")
    assert a[:3] == ["grid", "--stage", "2"] and a[a.index("--seeds") + 1] == "43" and a[a.index("--promoted") + 1] == "uniform_joint"
    with pytest.raises(ValueError):
        units.Unit.parse("stage3|warm|x|1")


@pytest.fixture()
def env(tmp_path, monkeypatch):
    monkeypatch.setenv(paths.ENV_DATA, str(tmp_path / "data"))
    monkeypatch.setenv(paths.ENV_RESULTS, str(tmp_path / "results"))
    monkeypatch.setenv(paths.ENV_VERSION, "r1")
    config.reload()
    build_mock_benchmark(paths.release_dir("r1"))
    yield tmp_path
    config.reload()


def test_a_stage2_unit_runs_alone_on_a_machine_that_has_no_stage_one(env):
    out = paths.results_dir("r1") / "neg_sampling_grid"
    u = units.Unit("stage2", arms.selection_split(), "uniform_joint", 43)
    argv = u.cli_args(paths.release_dir("r1"), "cpu", "smoke", out) + ["--no-temporal"]
    assert not (out / "stage1").exists() and cli.main(argv) == 0
    assert (out / u.run_dir / "result.json").exists()
    rows = list(csv.DictReader((out / u.stage_dir / "grid_results.csv").open(encoding="utf-8")))
    assert [(r["cell"], r["seed"]) for r in rows] == [("uniform_joint", "43")]
    bad = ["grid", "--stage", "2", "--promoted", "uniform_jiont", "--bench", str(paths.release_dir("r1")), "--preset", "smoke", "--device", "cpu", "--no-temporal", "--out", str(out)]
    with pytest.raises(SystemExit, match="no such cell"):
        cli.main(bad)


def test_x4_and_heads_units_follow_the_loops_of_their_notebooks():
    from polarity.models.twotower import VARIANTS

    keys = units.x4_units()
    assert keys == [f"{s}|{v}" for s in arms.splits() for v in VARIANTS] and len(keys) == 6
    a = units.x4_cli_args("warm|decoupled", "B", "cuda", "O")
    assert a[0] == "train" and a[a.index("--variant") + 1] == "decoupled" and a[a.index("--split") + 1] == "warm"
    assert a[a.index("--seeds") + 1 : a.index("--seeds") + 1 + len(arms.seeds())] == [str(s) for s in arms.seeds()]
    assert units.x4_run_dirs("warm|decoupled") == [f"decoupled_warm_s{s}" for s in arms.seeds()]  # the folder twotower.main writes
    cells = units.xh_units()
    assert cells == [c[0] for c in grid.head_ablation_cells(TrainConfig())] and len(cells) == 4
    h = units.xh_cli_args(cells[0], "B", "cuda", "full", "O")
    assert h[0] == "heads" and h[h.index("--only") + 1] == cells[0] and units.xh_run_dir(cells[0]) == f"{cells[0]}_s42"


def test_x4_can_be_told_which_units_to_run_even_for_splits_outside_the_plan():
    assert units.x4_units(["cold_drug_umap|decoupled", "double_cold|decoupled"]) == ["cold_drug_umap|decoupled", "double_cold|decoupled"]
    assert units.x4_run_dirs("cold_drug_umap|decoupled") == [f"decoupled_cold_drug_umap_s{s}" for s in arms.seeds()]
    for bad in (["umap|decoupled"], ["warm|nope"], ["warm"], ["warm|decoupled|x"]):
        with pytest.raises(SystemExit, match="not a split"):
            units.x4_units(bad)
    assert units.x4_units([]) == units.x4_units()  # nothing named: the plan's units


def test_baseline_units_have_a_folder_of_their_own_and_skip_the_run_stage_one_made():
    us = units.x2_units(["baseline"])
    plan = arms.stage2_plan()
    assert len(us) == len(units.BASELINE_CELLS) * (sum(plan.values()) - 1) and {u.cell for u in us} == set(units.BASELINE_CELLS)
    assert not any(u.split == arms.selection_split() and u.seed == arms.seeds()[0] for u in us)  # that is stage 1's run
    cold, warm = us[0], next(u for u in us if u.split == "warm")
    assert cold.root == "neg_sampling_grid_baselines" and cold.stage_dir == "stage2" and warm.stage_dir == "stage2_warm"
    assert units.Unit("stage2", "warm", "uniform_joint", 42).root == "neg_sampling_grid"  # the grid's own folders are unchanged
    assert units.Unit.parse(cold.key) == cold and "|" not in cold.id and cold.id.startswith("baseline.")
    a = cold.cli_args("B", "cuda", "full", "O")
    assert a[:3] == ["grid", "--stage", "2"] and a[a.index("--promoted") + 1] == cold.cell
    assert not [u for u in units.x2_units(["proposed"]) if u.kind == "baseline"]  # asking for the grid never brings the baselines
