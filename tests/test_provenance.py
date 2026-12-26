import json
import re
from pathlib import Path

import pytest

from polarity.core import config, paths, provenance as pv
from polarity.data.mock import build_mock_benchmark


@pytest.fixture()
def env(tmp_path, monkeypatch):
    monkeypatch.setenv(paths.ENV_DATA, str(tmp_path / "data"))
    monkeypatch.setenv(paths.ENV_RESULTS, str(tmp_path / "results"))
    monkeypatch.setenv(paths.ENV_VERSION, "r1")
    config.reload()
    build_mock_benchmark(paths.release_dir("r1"))
    build_mock_benchmark(paths.release_dir("r2"), seed=1)
    yield tmp_path
    config.reload()


def test_stamp_records_release_hash_and_command(env):
    out = paths.results_dir("r1") / "grid"
    doc = pv.stamp(out, paths.release_dir("r1"), command="polarity.models.kge.cli grid", preset="smoke", seeds=[42])
    assert doc["release"] == "r1" and len(doc["manifest_sha256"]) == 64
    assert doc["runs"][0]["command"] == "polarity.models.kge.cli grid" and doc["runs"][0]["preset"] == "smoke"
    assert (out / pv.PROVENANCE_FILE).exists() and (paths.results_dir("r1") / pv.PROVENANCE_FILE).exists()  # folder and release root


def test_repeated_runs_append_and_identical_runs_do_not_duplicate(env):
    out = paths.results_dir("r1") / "x"
    for _ in range(2):
        pv.stamp(out, paths.release_dir("r1"), command="a", seeds=[1])
    doc = pv.stamp(out, paths.release_dir("r1"), command="a", seeds=[2])
    assert [r["seeds"] for r in doc["runs"]] == [[1], [2]]


def test_a_folder_never_mixes_two_builds(env):
    out = paths.results_dir("r1") / "x"
    pv.stamp(out, paths.release_dir("r1"), command="a")
    manifest = paths.release_dir("r1") / "manifest.json"
    doc = json.loads(manifest.read_text(encoding="utf-8"))
    doc["version"] = "changed"
    manifest.write_text(json.dumps(doc), encoding="utf-8")  # same name, different content: a rebuilt release
    with pytest.raises(pv.ProvenanceError, match="refusing to add results"):
        pv.stamp(out, paths.release_dir("r1"), command="a")


def test_results_cannot_be_written_under_another_releases_folder(env):
    with pytest.raises(pv.ProvenanceError, match="under results/r1/"):
        pv.stamp(paths.results_dir("r1") / "x", paths.release_dir("r2"), command="a")


def test_a_directory_without_a_manifest_is_not_a_release(env, tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(pv.ProvenanceError, match="not a benchmark release"):
        pv.stamp(tmp_path / "o", tmp_path / "empty", command="a")


def test_audit_finds_unstamped_mismatched_and_foreign_files(env):
    ok = paths.results_dir("r1") / "ok"
    pv.stamp(ok, paths.release_dir("r1"), command="a")
    (ok / "result.json").write_text("{}")
    assert pv.audit_results() == []
    stray = paths.results_dir("r2") / "stray"
    stray.mkdir(parents=True)
    (stray / "table.csv").write_text("a\n1\n")
    assert any("table.csv: no provenance.json" in p for p in pv.audit_results())
    pv.stamp(paths.results_dir("r2") / "stray", paths.release_dir("r2"), command="b")
    assert pv.audit_results() == []
    stamp_file = paths.results_dir("r2") / pv.PROVENANCE_FILE
    doc = json.loads(stamp_file.read_text())
    doc["manifest_sha256"] = "0" * 64
    stamp_file.write_text(json.dumps(doc))
    (paths.results_dir("r2") / "stray" / pv.PROVENANCE_FILE).unlink()  # leaves only the tampered root stamp
    assert any("does not match the manifest" in p for p in pv.audit_results())


def test_stamp_existing_marks_results_as_retroactive(env):
    (paths.results_dir("r1")).mkdir(parents=True)
    (paths.results_dir("r1") / "old.json").write_text("{}")
    pv.stamp(paths.results_dir("r1"), paths.release_dir("r1"), command="stamp-existing", retroactive=True, note="made before stamping")
    doc = json.loads((paths.results_dir("r1") / pv.PROVENANCE_FILE).read_text())
    assert doc["retroactive"] is True and doc["note"] == "made before stamping" and pv.audit_results() == []


ENTRY_POINTS = [
    "polarity/models/kge/cli.py", "polarity/models/twotower.py", "polarity/experiments/baselines_cpu.py",
    "polarity/experiments/symbolic_cpu.py", "polarity/experiments/prospective_cpu.py",
    "polarity/experiments/prospective_models.py", "polarity/data/label_audit.py", "polarity/data/source_coverage.py",
    "polarity/models/llm/probe.py",
    "polarity/eval/decision_gate.py",
]


@pytest.mark.parametrize("module", ENTRY_POINTS)
def test_every_result_writing_entry_point_stamps_its_output(module):
    """A new script that writes results must call ``provenance.stamp``; add it to ENTRY_POINTS when you add one."""
    src = (config.ROOT / module).read_text(encoding="utf-8")
    assert re.search(r"provenance\.stamp\(", src), f"{module} writes results but never calls provenance.stamp"


@pytest.mark.parametrize("module", ENTRY_POINTS)
def test_stamping_name_is_the_provenance_module_not_shadowed(module):
    """``provenance.stamp(...)`` must reach the module: a local function or variable of the same name would hide it."""
    import importlib

    mod = importlib.import_module(module.removesuffix(".py").replace("/", "."))
    if hasattr(mod, "provenance"):  # modules that import it inside main() have no module-level name to shadow
        assert hasattr(mod.provenance, "stamp"), f"{module}: the name `provenance` is shadowed and has no stamp()"


def test_kge_epoch_bench_leaves_a_stamp(env):
    from polarity.models.kge import cli

    out = paths.results_dir("r1") / "bench"
    cli.main(["epoch-bench", "--bench", str(paths.release_dir("r1")), "--out", str(out), "--preset", "smoke", "--device", "cpu"])
    doc = json.loads((out / pv.PROVENANCE_FILE).read_text())
    assert doc["release"] == "r1" and doc["runs"][0]["command"].startswith("polarity.models.kge.cli")
    assert doc["runs"][0]["preset"] == "smoke"
    assert json.loads((out / "epoch_bench.json").read_text())["resume_ok"] is True and not (out / "epoch_bench_ckpt").exists()
    assert set(doc["runs"][0]["config_sha256"]) >= {"training.yaml", "benchmark.yaml"}


def test_the_repository_results_are_all_stamped_and_match_their_manifests():
    """Fails when a result file is committed without provenance, or after a release is rebuilt under the same name."""
    root = config.ROOT / "results"
    problems = pv.audit_results(root, config.ROOT / "data" / "releases")
    assert problems == [], "\n".join(problems)


def _rewrite_line_endings(path, crlf: bool):
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    path.write_bytes(raw.replace(b"\n", b"\r\n") if crlf else raw)


def test_a_stamp_survives_a_checkout_with_the_other_line_endings(env):
    """Stamped on Linux (LF), audited on a Windows checkout with autocrlf (CRLF), and the other way round."""
    manifest = paths.release_dir("r1") / "manifest.json"
    _rewrite_line_endings(manifest, crlf=False)
    out = paths.results_dir("r1") / "grid"
    doc = pv.stamp(out, paths.release_dir("r1"), command="polarity.test lf")
    (out / "result.json").write_text("{}", encoding="utf-8")
    assert pv.audit_results() == []
    _rewrite_line_endings(manifest, crlf=True)
    assert pv.release_stamp(paths.release_dir("r1"))["manifest_sha256"] == doc["manifest_sha256"] and pv.audit_results() == []
    pv.stamp(out, paths.release_dir("r1"), command="polarity.test crlf")  # a second run from the other checkout joins the same folder
    assert len(json.loads((out / pv.PROVENANCE_FILE).read_text(encoding="utf-8"))["runs"]) == 2


def test_text_hash_ignores_only_line_endings(tmp_path):
    (tmp_path / "a").write_bytes(b"x: 1\ny: 2\n")
    (tmp_path / "b").write_bytes(b"x: 1\r\ny: 2\r\n")
    (tmp_path / "c").write_bytes(b"x: 1\ny: 3\n")
    assert pv.text_sha256(tmp_path / "a") == pv.text_sha256(tmp_path / "b") != pv.text_sha256(tmp_path / "c")
    assert pv._sha256(tmp_path / "a") != pv._sha256(tmp_path / "b")  # binary files are still hashed as they are


def test_config_hashes_do_not_depend_on_the_checkout(tmp_path, monkeypatch):
    cfg = tmp_path / "config"
    cfg.mkdir()
    (cfg / "one.yaml").write_bytes(b"a: 1\nb: 2\n")
    monkeypatch.setattr(pv.config, "config_dir", lambda: cfg)
    lf = pv.config_hashes()
    (cfg / "one.yaml").write_bytes(b"a: 1\r\nb: 2\r\n")
    assert pv.config_hashes() == lf


def test_old_windows_stamps_are_migrated_but_only_when_the_content_is_provably_the_same(env):
    manifest = paths.release_dir("r1") / "manifest.json"
    _rewrite_line_endings(manifest, crlf=False)
    out = paths.results_dir("r1") / "grid"
    pv.stamp(out, paths.release_dir("r1"), command="polarity.test new")
    (out / "result.json").write_text("{}", encoding="utf-8")
    stamp_file = out / pv.PROVENANCE_FILE
    doc = json.loads(stamp_file.read_text(encoding="utf-8"))
    import hashlib

    good = doc["manifest_sha256"]
    doc["manifest_sha256"] = hashlib.sha256(manifest.read_bytes().replace(b"\n", b"\r\n")).hexdigest()  # what the old code recorded on Windows
    stamp_file.write_text(json.dumps(doc), encoding="utf-8")
    assert pv.audit_results() != []
    assert pv.migrate_line_ending_stamps() == ["r1/grid/provenance.json"] and pv.audit_results() == []
    migrated = json.loads(stamp_file.read_text(encoding="utf-8"))
    assert migrated["manifest_sha256"] == good and migrated["manifest_hash_migrated"] == "line endings normalised"
    assert pv.migrate_line_ending_stamps() == []  # nothing left to do
    migrated["manifest_sha256"] = "0" * 64  # a stamp for a different build is never touched
    stamp_file.write_text(json.dumps(migrated), encoding="utf-8")
    assert pv.migrate_line_ending_stamps() == [] and pv.audit_results() != []
