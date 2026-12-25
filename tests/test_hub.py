import json
import tarfile

import polars as pl
import pytest

from polarity.core import config, paths
from polarity.data import hub
from polarity.data.mock import build_mock_benchmark, make_mock_raw


@pytest.fixture()
def data_root(tmp_path, monkeypatch):
    monkeypatch.setenv(paths.ENV_DATA, str(tmp_path / "data"))
    monkeypatch.setenv(paths.ENV_RESULTS, str(tmp_path / "results"))
    monkeypatch.setenv(paths.ENV_VERSION, "t1")
    monkeypatch.setenv(config.ENV_CONFIG_DIR, str(tmp_path / "config"))
    (tmp_path / "config").mkdir()
    for f in config.ROOT.joinpath("config").glob("*.yaml"):
        (tmp_path / "config" / f.name).write_text(f.read_text(encoding="utf-8"), encoding="utf-8")
    config.reload()
    yield tmp_path
    config.reload()


def test_paths_follow_environment_and_version(data_root):
    assert paths.release_dir() == data_root / "data" / "releases" / "t1"
    assert paths.results_dir("x") == data_root / "results" / "x"


def test_build_release_from_subgraph_is_immutable(data_root):
    raw = make_mock_raw(0)
    sub = paths.subgraph_dir()
    sub.mkdir(parents=True)
    raw.nodes.write_parquet(sub / "nodes.parquet")
    raw.edges.write_parquet(sub / "edges.parquet")
    m = hub.build_release()
    assert m["label_sources"]["enabled"] == []  # leakage on real data is checked by the build itself; mock has no SMILES
    assert set(m["inputs"]) == {"nodes.parquet", "edges.parquet"}  # inputs are hashed into the manifest
    assert all(hub.verify_release().values())
    with pytest.raises(SystemExit):
        hub.build_release()
    assert hub.build_release(force=True)["files"] == m["files"]  # deterministic rebuild


def test_stray_external_files_do_not_change_a_build(data_root):
    raw = make_mock_raw(0)
    sub = paths.subgraph_dir()
    sub.mkdir(parents=True)
    raw.nodes.write_parquet(sub / "nodes.parquet")
    raw.edges.write_parquet(sub / "edges.parquet")
    before = hub.build_release("a")
    (paths.external_dir()).mkdir(parents=True)
    pl.DataFrame({"drug_name": ["x"], "disease_name": ["y"]}).write_csv(paths.external_dir() / "sidekick.csv")  # not enabled
    after = hub.build_release("b")
    assert before["files"] == after["files"]


def test_package_unpack_and_tamper_detection(data_root):
    build_mock_benchmark(paths.release_dir())
    archive = hub.package_release()
    assert tarfile.is_tarfile(archive)
    manifest_bytes = (paths.release_dir() / "manifest.json").read_bytes()
    for f in paths.release_dir().glob("*.parquet"):
        f.unlink()
    res = hub.unpack_release(archive)
    assert all(res.values()) and (paths.release_dir() / "manifest.json").read_bytes() == manifest_bytes
    (paths.release_dir() / "labels_safety.parquet").write_bytes(b"corrupt")
    assert not all(hub.verify_release().values())


def test_lock_detects_changed_and_missing_inputs(data_root):
    ext = paths.external_dir()
    ext.mkdir(parents=True)
    (ext / "a.csv").write_text("x\n1\n")
    (ext / "b.csv").write_text("y\n2\n")
    lock = hub.lock_sources()
    sub = paths.subgraph_dir()
    sub.mkdir(parents=True)
    (sub / "nodes.parquet").write_bytes(b"n")
    lock = hub.lock_sources()
    assert set(lock["files"]) == {"external/a.csv", "external/b.csv", "processed/subgraph/nodes.parquet"}
    assert set(hub.verify_sources().values()) == {"ok"}
    (ext / "a.csv").write_text("x\n999\n")
    (ext / "b.csv").unlink()
    assert hub.verify_sources() == {"external/a.csv": "changed", "external/b.csv": "missing", "processed/subgraph/nodes.parquet": "ok"}


def test_status_reports_release_and_sources(data_root):
    build_mock_benchmark(paths.release_dir())
    s = hub.status()
    assert s["active_release"] == "t1" and s["releases"]["t1"]["verifies"] and s["subgraph_present"] is False
    json.dumps(s)
