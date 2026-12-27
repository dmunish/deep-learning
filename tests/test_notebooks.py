"""The hand-off notebooks must keep matching the code they call: replay each one with the helpers recorded, not run."""

import importlib
import importlib.util
import json
from pathlib import Path

import pytest
import yaml

from polarity import nb as NB
from polarity.core import arms, config, paths
from polarity.models.kge import grid
from polarity.models.kge.trainer import TrainConfig

NB_DIR = config.ROOT / "notebooks"
PARSED = ("polarity.models.kge.cli", "polarity.models.twotower", "polarity.eval.decision_gate", "polarity.results")


def _doc(name):
    return json.loads((NB_DIR / f"{name}.ipynb").read_text(encoding="utf-8"))


def _code(name):
    return ["".join(c["source"]) for c in _doc(name)["cells"] if c["cell_type"] == "code"]


def _replay(name, monkeypatch, edits=(), skip=None):
    """Run the notebook's code cells with every helper replaced by a recorder; returns what it would have done."""
    log = []
    monkeypatch.setattr(NB, "use_release", lambda release: paths.release_dir(release))
    monkeypatch.setattr(NB, "run", lambda module, *a, check=True: log.append((module, [str(x) for x in a])) or 0)
    monkeypatch.setattr(NB, "preflight", lambda task, device: log.append(("preflight", [task, device])))
    monkeypatch.setattr(NB, "pull", lambda release: log.append(("pull", [release])))
    monkeypatch.setattr(NB, "pack", lambda release, only=None: log.append(("pack", [release, *(only or [])])))
    ns: dict = {}
    for i, src in enumerate(_code(name)):
        if skip and skip in src:  # a cell that reads results the replay does not produce
            continue
        for old, new in edits:
            src = src.replace(old, new)
        exec(compile(src, f"{name}[{i}]", "exec"), ns)  # noqa: S102 - our own notebook
    return log, ns


def _parse(module, args):
    importlib.import_module(module).build_parser().parse_args(args)  # exits (SystemExit) on an unknown or missing option


@pytest.mark.parametrize("name", ["kge", "twotower", "a2", "kge_heads"])
def test_notebooks_are_clean_valid_and_have_no_stored_output(name):
    doc = _doc(name)
    assert doc["nbformat"] == 4 and doc["cells"][0]["cell_type"] == "markdown"
    for c in doc["cells"]:
        if c["cell_type"] == "code":
            assert c["outputs"] == [] and c["execution_count"] is None
            compile("".join(c["source"]), name, "exec")


@pytest.mark.parametrize("name,edits", [
    ("kge", [("PRESET = None  ", 'PRESET = "full"  ')]),
    ("kge", [("PRESET = None  ", 'PRESET = "smoke"  '), ("ONLY = None  ", 'ONLY = ["uniform_joint", "proposed_a0.15_lc0.5"]  ')]),
    ("twotower", []),
    ("twotower", [("EPOCHS = None  ", "EPOCHS = 1  ")]),
])
def test_every_command_a_notebook_issues_is_accepted_by_that_commands_parser(name, edits, monkeypatch):
    log, _ = _replay(name, monkeypatch, edits)
    assert log[0][0] == "pull" and log[1][0] == "preflight" and log[-1][0] == "pack"  # a fresh machine has no data to check until it pulls
    for module, args in log:
        if module in ("preflight", "pull", "pack"):
            continue
        assert importlib.util.find_spec(module) is not None, module
        if module in PARSED:
            _parse(module, args)
    assert sum(m in PARSED for m, _ in log) >= 3


def test_kge_notebook_follows_the_settled_plan(monkeypatch, tmp_path):
    monkeypatch.setenv(paths.ENV_RESULTS, str(tmp_path / "results"))  # a machine with no results yet, whatever this checkout holds
    config.reload()
    log, _ = _replay("kge", monkeypatch, [("PRESET = None  ", 'PRESET = "full"  ')])
    kge = [a for m, a in log if m == "polarity.models.kge.cli"]
    verbs = [a[0] for a in kge]
    sel, st2, extra = arms.selection_split(), arms.stage2_plan(), arms.promoted_extra_plan()
    assert verbs == ["grid"] + ["grid", "proposed"] * len(st2) + ["grid"] * len(extra) + ["heads"]  # no results yet, so no aggregate step
    split_of = lambda a: a[a.index("--split") + 1] if "--split" in a else None  # noqa: E731
    assert split_of(kge[0]) == sel and kge[0][kge[0].index("--stage") + 1] == "1" and "--seeds" not in kge[0]  # stage 1: selection split, default first seed
    body = kge[1: 1 + 2 * len(st2)]
    assert [split_of(a) for a in body[::2]] == list(st2) and [split_of(a) for a in body[1::2]] == list(st2)
    for a in body[::2]:  # seeds per split come from the plan
        s = a[a.index("--seeds") + 1: a.index("--k-promote")]
        assert s == [str(x) for x in arms.seeds_for(split_of(a), st2)]
    extras = kge[1 + 2 * len(st2): 1 + 2 * len(st2) + len(extra)]
    assert [split_of(a) for a in extras] == list(extra)
    assert all("--k-promote" in a and a[a.index("--k-promote") + 1] == str(arms.k_promote()) for a in extras)
    assert [m for m, _ in log if m == "polarity.eval.decision_gate"]  # X3 runs in a real run


def test_smoke_runs_never_write_into_the_real_results_folders(monkeypatch):
    log, ns = _replay("kge", monkeypatch, [("PRESET = None  ", 'PRESET = "smoke"  '), ("ONLY = None  ", 'ONLY = ["uniform_joint", "proposed_a0.15_lc0.5"]  ')])
    outs = {a[a.index("--out") + 1] for m, a in log if m == "polarity.models.kge.cli"}
    assert all("trial_kge" in o for o in outs) and not any(m == "polarity.eval.decision_gate" for m, _ in log)
    assert ("preflight", ["A3", "cuda"]) in log and ns["ONLY"] == ["uniform_joint", "proposed_a0.15_lc0.5"]
    assert "uniform_joint" in [c[0] for c in grid.neg_sampling_grid(TrainConfig())]
    assert "proposed_a0.15_lc0.5" in [c[0] for c in grid.proposed_grid(TrainConfig())]
    log2, _ = _replay("twotower", monkeypatch, [("EPOCHS = None  ", "EPOCHS = 1  ")])
    assert ("preflight", ["A3", "cuda"]) in log2 and all("trial_twotower" in a[a.index("--out") + 1] for m, a in log2 if m == "polarity.models.twotower")


def test_the_kge_notebook_refuses_the_pilot_budget_for_a_real_run(monkeypatch):
    with pytest.raises(SystemExit, match="not the budget for release 1.0"):
        _replay("kge", monkeypatch, [("PRESET = None  ", 'PRESET = "pilot"  ')])


def test_twotower_notebook_covers_every_variant_and_split(monkeypatch):
    from polarity.models.twotower import VARIANTS

    log, _ = _replay("twotower", monkeypatch)
    trains = [a for m, a in log if m == "polarity.models.twotower"]
    got = {(a[a.index("--split") + 1], a[a.index("--variant") + 1]) for a in trains}
    assert got == {(s, v) for s in arms.splits() for v in VARIANTS} and len(trains) == len(got)
    assert all(a[a.index("--seeds") + 1: a.index("--device")] == [str(s) for s in arms.seeds()] for a in trains)


def test_plan_tasks_point_at_notebooks_that_exist_and_preflight_names_real_tasks(monkeypatch):
    plan = yaml.safe_load((config.ROOT / "plan" / "plan.yaml").read_text(encoding="utf-8"))
    tasks = {t["id"]: t for t in plan["tasks"]}
    for tid in ("X1", "X2", "X4", "A3", "A2"):
        for u in tasks[tid]["uses"]:
            if u.startswith("notebooks/"):
                assert (config.ROOT / u).exists(), f"{tid} uses {u}, which does not exist"
    for name, tid_in_log in (("kge", {"X1", "A3"}), ("twotower", {"X4", "A3"})):
        log, _ = _replay(name, monkeypatch, [("PRESET = None  ", 'PRESET = "full"  ')] if name == "kge" else [])
        assert {a[0] for m, a in log if m == "preflight"} <= set(tasks) and any(a[0] in tid_in_log for m, a in log if m == "preflight")


def test_the_a2_notebook_measures_what_the_plan_says_and_nothing_else(monkeypatch):
    log, ns = _replay("a2", monkeypatch, skip="epoch_bench.json")  # its summary cell reads the results of the two runs above it
    assert [m for m, _ in log[:2]] == ["pull", "preflight"] and ("preflight", ["A2", "cuda"]) in log
    assert log[-1] == ("pack", ["1.0", "a2_epoch_bench", "a2_convergence"])
    cli = [a for m, a in log if m == "polarity.models.kge.cli"]
    assert [a[0] for a in cli] == ["epoch-bench", "grid"]
    for a in cli:
        _parse("polarity.models.kge.cli", a)
        assert "--no-temporal" in a and a[a.index("--preset") + 1] == "full" and "1.0" in a[a.index("--bench") + 1]
    assert "a2_epoch_bench" in cli[0][cli[0].index("--out") + 1]
    run = cli[1]
    assert run[run.index("--only") + 1] == "uniform_joint" and run[run.index("--epochs") + 1] == "40" and "a2_convergence" in run[run.index("--out") + 1]
    plan = yaml.safe_load((config.ROOT / "plan" / "plan.yaml").read_text(encoding="utf-8"))
    a2 = next(t for t in plan["tasks"] if t["id"] == "A2")
    assert "notebooks/a2.ipynb" in a2["uses"]
    assert all(f"results/1.0/{x}" in " ".join(a2["produces"]) for x in ("a2_epoch_bench", "a2_convergence"))


def test_the_heads_notebook_is_the_heads_part_of_the_kge_notebook_and_nothing_else(monkeypatch):
    log, _ = _replay("kge_heads", monkeypatch, [("PRESET = None  ", 'PRESET = "full"  ')])
    kge = [a for m, a in log if m == "polarity.models.kge.cli"]
    assert [a[0] for a in kge] == ["heads"] and kge[0][kge[0].index("--out") + 1].endswith("kge_heads")
    _parse("polarity.models.kge.cli", kge[0])
    assert log[0][0] == "pull" and log[1] == ("preflight", ["X1", "cuda"]) and log[-1][0] == "pack"
    full, _ = _replay("kge", monkeypatch, [("PRESET = None  ", 'PRESET = "full"  ')])
    heads_in_kge = [a for m, a in full if m == "polarity.models.kge.cli" and a[0] == "heads"]
    assert heads_in_kge and [a[a.index("--preset") + 1] for a in heads_in_kge] == [a[a.index("--preset") + 1] for a in kge]  # the same command
    assert all(m != "polarity.eval.decision_gate" for m, _ in log)  # the gate needs stage 2, which is not here
