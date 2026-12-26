import pytest

from polarity import nb
from polarity.core import config, paths


def test_run_streams_output_and_returns_the_exit_code(capsys):
    assert nb.run("platform") == 0
    out = capsys.readouterr().out
    assert out.startswith("$ -m platform") and len(out.splitlines()) >= 2


def test_a_failing_step_raises_with_instructions(capsys):
    with pytest.raises(nb.StepFailed, match="Stop here"):
        nb.run("polarity.results", "unpack", "no_such_archive.tar.gz")
    assert nb.run("polarity.results", "unpack", "no_such_archive.tar.gz", check=False) != 0


def test_preflight_needs_the_ok_line(monkeypatch):
    def fake(module, *args, check=True):
        fake.last = (module, args)
        nb.run.last_output = "WARN code\n\npreflight ok\n"
        return 0

    monkeypatch.setattr(nb, "run", fake)
    nb.preflight("X4", "cuda")
    assert fake.last == ("polarity.check", ("--task", "X4", "--device", "cuda"))
    nb.run.last_output = "something else"
    monkeypatch.setattr(nb, "run", lambda *a, **k: 0)  # exit 0 but no 'preflight ok' line: still a failure
    with pytest.raises(nb.StepFailed, match="did not say"):
        nb.preflight("X4", "cuda")


def test_a_smoke_preflight_has_no_task_and_so_no_dependency_gate(monkeypatch):
    def fake(module, *args, check=True):
        fake.last = (module, args)
        nb.run.last_output = "preflight ok\n"
        return 0

    monkeypatch.setattr(nb, "run", fake)
    nb.preflight(None, "cuda")
    assert fake.last == ("polarity.check", ("--device", "cuda"))


def test_use_release_sets_the_active_release(monkeypatch):
    monkeypatch.delenv(paths.ENV_VERSION, raising=False)
    try:
        folder = nb.use_release("9.9")
        assert folder == paths.release_dir("9.9") and paths.benchmark_version() == "9.9"
    finally:
        monkeypatch.delenv(paths.ENV_VERSION, raising=False)
        config.reload()


def test_pack_passes_the_release_and_folders(monkeypatch):
    calls = []
    monkeypatch.setattr(nb, "run", lambda module, *args, check=True: calls.append((module, [str(a) for a in args])) or 0)
    nb.pack("1.0", only=["twotower"])
    assert calls == [("polarity.results", ["pack", "--release", "1.0", "--only", "twotower"])]
