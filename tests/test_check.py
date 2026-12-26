import json

import pytest

from polarity import check
from polarity.core import config, paths
from polarity.data.mock import build_mock_benchmark


@pytest.fixture()
def env(tmp_path, monkeypatch):
    monkeypatch.setenv(paths.ENV_DATA, str(tmp_path / "data"))
    monkeypatch.setenv(paths.ENV_RESULTS, str(tmp_path / "results"))
    monkeypatch.setenv(paths.ENV_VERSION, "r1")
    config.reload()
    build_mock_benchmark(paths.release_dir("r1"))
    yield tmp_path
    config.reload()


def _status(rows, name):
    return next(s for n, s, _ in rows if n.startswith(name))


def test_clean_environment_passes_apart_from_the_missing_snapshots(env):
    rows, _ = check.run_checks()
    assert _status(rows, "release r1") == check.OK
    assert _status(rows, "temporal test") == check.FAIL  # the mock data folder has no Open Targets snapshots
    assert _status(rows, "results folders") == check.OK


def test_a_tampered_release_fails(env):
    (paths.release_dir("r1") / "labels_safety.parquet").write_bytes(b"edited")
    rows, _ = check.run_checks()
    assert _status(rows, "release r1") == check.FAIL


def test_a_missing_release_says_how_to_get_it(env):
    rows, _ = check.run_checks(release="nope")
    assert _status(rows, "release nope") == check.FAIL and "hub pull" in next(d for n, s, d in rows if n.startswith("release nope"))


def test_results_from_another_build_in_the_folder_fail(env):
    stray = paths.results_dir("r1") / "x"
    stray.mkdir(parents=True)
    (stray / "table.csv").write_text("a\n1\n")  # no stamp
    rows, _ = check.run_checks()
    assert _status(rows, "results folders") == check.FAIL


def test_a_task_waiting_on_an_open_decision_or_tooling_is_refused(env, monkeypatch):
    plan = {"tasks": [{"id": "T", "track": "x", "title": "t", "status": "todo", "needs": ["Q"], "uses": ["notebooks/missing.ipynb"],
                       "how": ["do it"]}],
            "decisions": [{"id": "Q", "question": "?", "status": "open"}]}
    monkeypatch.setattr(check.plan_mod, "load_yaml", lambda name: plan)
    rows, task = check.run_checks(task="T")
    assert _status(rows, "decisions") == check.FAIL and _status(rows, "tooling") == check.FAIL and task["id"] == "T"
    plan["decisions"][0]["status"] = "settled"
    plan["tasks"][0]["uses"] = ["polarity/check.py"]
    rows, _ = check.run_checks(task="T")
    assert _status(rows, "plan gates") == check.OK


def test_unknown_task_fails(env):
    rows, task = check.run_checks(task="NOPE")
    assert task is None and _status(rows, "task NOPE") == check.FAIL


def test_exit_status_and_steps_are_printed(env, monkeypatch, capsys):
    plan = {"tasks": [{"id": "T", "track": "x", "title": "t", "status": "todo", "how": ["first step", "second step"]}], "decisions": []}
    monkeypatch.setattr(check.plan_mod, "load_yaml", lambda name: plan)
    rc = check.main(["--task", "T"])
    out = capsys.readouterr().out
    assert rc == 1 and "preflight failed" in out and "1. first step" in out  # fails here only because the mock has no snapshots


def test_a_clone_with_the_manifest_but_not_the_data_says_to_pull_it_instead_of_crashing(env):
    """A fresh clone has data/releases/<v>/manifest.json (it is committed) and none of the files it lists."""
    for f in paths.release_dir("r1").glob("*.parquet"):
        f.unlink()
    rows, _ = check.run_checks()
    detail = next(d for n, s, d in rows if n.startswith("release r1"))
    assert _status(rows, "release r1") == check.FAIL and "hub pull" in detail and "not on this machine" in detail
