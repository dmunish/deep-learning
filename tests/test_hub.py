import json
import tarfile
import types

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
    _label_sources(tmp_path)  # these tests build from a mock graph with no external files: only OptimusKG is on
    yield tmp_path
    config.reload()


def _label_sources(root, **on):
    """Rewrite the temporary copy of config/benchmark.yaml so only the named external sources are on."""
    import re

    f = root / "config" / "benchmark.yaml"
    t = f.read_text(encoding="utf-8")
    for name in ("drugcentral_contraindications", "sidekick", "sider_adr", "chembl_withdrawn", "atc"):
        t = re.sub(rf"(\n  {name}: )(true|false)", rf"\g<1>{str(on.get(name, False)).lower()}", t)
    f.write_text(t, encoding="utf-8")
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


def test_a_switched_on_source_without_its_file_stops_the_build(data_root):
    _label_sources(data_root, sidekick=True)
    raw = make_mock_raw(0)
    sub = paths.subgraph_dir()
    sub.mkdir(parents=True)
    raw.nodes.write_parquet(sub / "nodes.parquet")
    raw.edges.write_parquet(sub / "edges.parquet")
    with pytest.raises(FileNotFoundError, match="sidekick.csv"):
        hub.build_release()
    paths.external_dir().mkdir(parents=True)
    pl.DataFrame({"drug_name": ["x"], "disease_name": ["y"]}).write_csv(paths.external_dir() / "sidekick.csv")
    m = hub.build_release()
    assert m["label_sources"]["enabled"] == ["sidekick"] and "sidekick.csv" in m["inputs"]


def test_stray_external_files_do_not_change_a_build(data_root):
    raw = make_mock_raw(0)
    sub = paths.subgraph_dir()
    sub.mkdir(parents=True)
    raw.nodes.write_parquet(sub / "nodes.parquet")
    raw.edges.write_parquet(sub / "edges.parquet")
    before = hub.build_release("a")
    assert before["version"] == "a"  # the manifest names the release that was built, not the configured default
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


# ----------------------------------------------------------------------------- hosted subgraph


def _release_with_subgraph():
    raw = make_mock_raw(0)
    sub = paths.subgraph_dir()
    sub.mkdir(parents=True)
    raw.nodes.write_parquet(sub / "nodes.parquet")
    raw.edges.write_parquet(sub / "edges.parquet")
    return hub.build_release()


def test_expected_hashes_come_from_manifest_then_lock_and_are_required(data_root):
    m = _release_with_subgraph()
    assert hub.expected_subgraph_hashes() == {"nodes.parquet": m["inputs"]["nodes.parquet"], "edges.parquet": m["inputs"]["edges.parquet"]}
    assert all(hub.subgraph_matches().values())
    # a release without recorded inputs (built before that field existed) falls back to the committed lock
    manifest = paths.release_dir() / "manifest.json"
    doc = json.loads(manifest.read_text(encoding="utf-8"))
    del doc["inputs"]
    manifest.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(SystemExit, match="no recorded hash"):
        hub.expected_subgraph_hashes()
    hub.lock_sources()
    assert hub.expected_subgraph_hashes()["nodes.parquet"] == m["inputs"]["nodes.parquet"]
    assert hub.expected_subgraph_hashes(strict=False) == hub.expected_subgraph_hashes()


def test_subgraph_round_trip_restores_the_files(data_root):
    _release_with_subgraph()
    archive = hub.package_subgraph()
    sub = paths.subgraph_dir()
    before = {f: (sub / f).read_bytes() for f in hub.SUBGRAPH_FILES}
    for f in hub.SUBGRAPH_FILES:
        (sub / f).unlink()
    assert all(hub.unpack_subgraph(archive).values())
    assert {f: (sub / f).read_bytes() for f in hub.SUBGRAPH_FILES} == before
    assert [p.name for p in sub.iterdir() if p.name.startswith(".incoming")] == []  # scratch folder is gone


def test_bad_download_never_replaces_a_good_local_subgraph(data_root, tmp_path):
    _release_with_subgraph()
    sub = paths.subgraph_dir()
    good = {f: (sub / f).read_bytes() for f in hub.SUBGRAPH_FILES}
    forged = tmp_path / "forged.tar.gz"
    other = tmp_path / "other"
    other.mkdir()
    for f in hub.SUBGRAPH_FILES:
        (other / f).write_bytes(b"not the subgraph")
    with tarfile.open(forged, "w:gz") as tar:
        for f in hub.SUBGRAPH_FILES:
            tar.add(other / f, arcname=f)
    res = hub.unpack_subgraph(forged)
    assert not any(res.values())
    assert {f: (sub / f).read_bytes() for f in hub.SUBGRAPH_FILES} == good


def test_archive_with_unexpected_entries_is_rejected(data_root, tmp_path):
    _release_with_subgraph()
    evil = tmp_path / "evil.tar.gz"
    (tmp_path / "x.txt").write_text("x")
    with tarfile.open(evil, "w:gz") as tar:
        tar.add(tmp_path / "x.txt", arcname="../escape.txt")
    with pytest.raises(SystemExit, match="unexpected entries"):
        hub.unpack_subgraph(evil)


def test_local_subgraph_that_differs_from_the_release_is_not_packaged(data_root):
    _release_with_subgraph()
    (paths.subgraph_dir() / "nodes.parquet").write_bytes(b"edited after the release was built")
    with pytest.raises(SystemExit, match="does not match"):
        hub.package_subgraph()
    assert hub.status()["subgraph_matches_recorded_hashes"] is False


def test_publish_uploads_release_and_subgraph_only_with_yes(data_root, monkeypatch):
    _release_with_subgraph()
    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd)
        return types.SimpleNamespace(returncode=1 if cmd[:3] == ["gh", "release", "view"] else 0)

    monkeypatch.setattr(hub.subprocess, "run", fake_run)
    with pytest.raises(SystemExit, match="re-run with --yes"):
        hub.publish_release()
    assert calls == []  # nothing is contacted without --yes
    assets = hub.publish_release(yes=True)
    assert [a.name for a in assets] == ["release-t1.tar.gz", "subgraph-t1.tar.gz"]  # no snapshots on disk in this test
    upload = next(c for c in calls if c[:3] == ["gh", "release", "upload"])
    assert upload[3] == "data-t1" and upload[4].endswith("release-t1.tar.gz") and upload[5].endswith("subgraph-t1.tar.gz")
    assert any(c[:3] == ["gh", "release", "create"] for c in calls)  # tag did not exist yet


def test_publish_without_a_local_subgraph_uploads_the_release_alone(data_root, monkeypatch, capsys):
    build_mock_benchmark(paths.release_dir())
    monkeypatch.setattr(hub.subprocess, "run", lambda cmd, **kw: types.SimpleNamespace(returncode=0))
    assets = hub.publish_release(yes=True)
    out = capsys.readouterr().out
    assert [a.name for a in assets] == ["release-t1.tar.gz"] and "no local subgraph" in out and "no Open Targets snapshots" in out


# ----------------------------------------------------------------------------- hosted Open Targets snapshots


def _snapshots(data_root):
    """Two small stand-ins for the snapshot files, locked the way `hub lock` records trusted inputs."""
    ot = paths.external_dir() / "ot"
    ot.mkdir(parents=True)
    for f in hub.ot_files():
        pl.DataFrame({"drugId": [f], "warningType": ["Withdrawn"]}).write_parquet(ot / f)
    hub.lock_sources()
    return ot


def test_snapshot_names_follow_the_configured_versions(data_root):
    assert hub.ot_files() == ("warn_25.03.parquet", "warn_26.06.parquet")


def test_snapshot_hashes_must_be_locked_before_anything_is_packaged(data_root):
    ot = paths.external_dir() / "ot"
    ot.mkdir(parents=True)
    for f in hub.ot_files():
        pl.DataFrame({"x": [1]}).write_parquet(ot / f)
    with pytest.raises(SystemExit, match="no recorded hash for the Open Targets snapshot"):
        hub.package_ot()


def test_snapshot_round_trip_restores_the_files_and_status_reports_them(data_root):
    ot = _snapshots(data_root)
    assert hub.status()["ot_snapshots_match_lock"] is True
    archive = hub.package_ot()
    assert archive.name == "ot-snapshots-t1.tar.gz"
    before = {f: (ot / f).read_bytes() for f in hub.ot_files()}
    for f in hub.ot_files():
        (ot / f).unlink()
    assert hub.status()["ot_snapshots_match_lock"] is None  # absent
    assert all(hub.unpack_ot(archive).values())
    assert {f: (ot / f).read_bytes() for f in hub.ot_files()} == before
    assert [p.name for p in ot.iterdir() if p.name.startswith(".incoming")] == []


def test_bad_snapshot_download_never_replaces_a_good_local_copy(data_root, tmp_path):
    ot = _snapshots(data_root)
    good = {f: (ot / f).read_bytes() for f in hub.ot_files()}
    forged = tmp_path / "forged.tar.gz"
    src = tmp_path / "forged_src"
    src.mkdir()
    for f in hub.ot_files():
        (src / f).write_bytes(b"not the snapshot")
    with tarfile.open(forged, "w:gz") as tar:
        for f in hub.ot_files():
            tar.add(src / f, arcname=f)
    assert not any(hub.unpack_ot(forged).values())
    assert {f: (ot / f).read_bytes() for f in hub.ot_files()} == good


def test_snapshot_archive_with_other_entries_is_rejected(data_root, tmp_path):
    _snapshots(data_root)
    evil = tmp_path / "evil.tar.gz"
    (tmp_path / "x.txt").write_text("x")
    with tarfile.open(evil, "w:gz") as tar:
        tar.add(tmp_path / "x.txt", arcname="../escape.txt")
    with pytest.raises(SystemExit, match="unexpected entries in the Open Targets snapshot archive"):
        hub.unpack_ot(evil)


def test_snapshot_edited_after_locking_is_not_packaged(data_root):
    ot = _snapshots(data_root)
    (ot / hub.ot_files()[0]).write_bytes(b"edited")
    with pytest.raises(SystemExit, match="do not match"):
        hub.package_ot()
    assert hub.status()["ot_snapshots_match_lock"] is False


def test_publish_includes_the_snapshots_when_they_are_locked(data_root, monkeypatch):
    _release_with_subgraph()
    _snapshots(data_root)
    monkeypatch.setattr(hub.subprocess, "run", lambda cmd, **kw: types.SimpleNamespace(returncode=0))
    assets = hub.publish_release(yes=True)
    assert [a.name for a in assets] == ["release-t1.tar.gz", "ot-snapshots-t1.tar.gz", "subgraph-t1.tar.gz"]


def test_lock_skips_files_named_in_lock_exclude(data_root):
    ext = paths.external_dir()
    (ext / "raw").mkdir(parents=True)
    (ext / "a.csv").write_text("x\n1\n")
    (ext / "raw" / "unused.csv.gz").write_bytes(b"explored, not adopted")
    f = data_root / "config" / "sources.yaml"
    f.write_text(f.read_text(encoding="utf-8").replace("external/raw/CTD_chemicals_diseases.csv.gz", "external/raw/unused.*"), encoding="utf-8")
    config.reload()
    assert sorted(hub.lock_sources()["files"]) == ["external/a.csv"]
    (ext / "raw" / "unused.csv.gz").unlink()  # another machine does not have it: nothing is reported missing
    assert set(hub.verify_sources().values()) == {"ok"}


def test_release_notes_carry_the_licence_and_the_sources_the_release_used(data_root):
    _release_with_subgraph()
    notes = hub.release_notes("t1")
    assert "CC BY-NC-SA 4.0" in notes and "non-commercial" in notes and "release-t1.tar.gz" in notes and "ot-snapshots-t1" in notes
    assert "- open_targets: CC0" in notes and "- optimuskg:" in notes
    assert "sidekick" not in notes  # only the sources this release was built with are listed (the mock enables none)


def test_publish_creates_the_release_with_those_notes(data_root, monkeypatch):
    _release_with_subgraph()
    calls = []
    monkeypatch.setattr(hub.subprocess, "run", lambda cmd, **kw: calls.append(cmd) or types.SimpleNamespace(returncode=1 if cmd[:3] == ["gh", "release", "view"] else 0))
    hub.publish_release(yes=True)
    create = next(c for c in calls if c[:3] == ["gh", "release", "create"])
    assert create[create.index("--notes") + 1] == hub.release_notes("t1")


# ----------------------------------------------------------------------------- downloading without `gh` (a fresh Colab machine has none)


def test_download_is_a_plain_public_download_and_needs_neither_gh_nor_a_login(data_root, monkeypatch):
    got = []
    monkeypatch.setattr(hub, "_fetch", lambda url, dest, **kw: got.append(url) or dest.write_bytes(b"archive"))
    monkeypatch.setattr(hub, "_gh", lambda *a: pytest.fail("gh must not be needed for a public release"))
    monkeypatch.setattr(hub.shutil, "which", lambda name: None)  # no gh on this machine
    path = hub._download("t1", hub.ASSET_FMT)
    assert path.name == "release-t1.tar.gz" and path.read_bytes() == b"archive"
    assert got == ["https://github.com/dmunish/deep-learning/releases/download/data-t1/release-t1.tar.gz"]


def test_download_falls_back_to_gh_when_the_repository_is_private(data_root, monkeypatch):
    def refused(url, dest, **kw):
        raise OSError("HTTP Error 404: Not Found")

    calls = []
    monkeypatch.setattr(hub, "_fetch", refused)
    monkeypatch.setattr(hub.shutil, "which", lambda name: "/usr/bin/gh")
    monkeypatch.setattr(hub, "_gh", lambda *a: calls.append(a))
    path = hub._download("t1", hub.OT_ASSET_FMT)
    assert path.name == "ot-snapshots-t1.tar.gz"
    (cmd,) = calls
    assert cmd[:2] == ("release", "download") and "data-t1" in cmd and cmd[cmd.index("--repo") + 1] == hub.REPO


def test_download_failure_says_what_to_do_when_there_is_no_gh_either(data_root, monkeypatch):
    def refused(url, dest, **kw):
        raise OSError("name resolution failed")

    monkeypatch.setattr(hub, "_fetch", refused)
    monkeypatch.setattr(hub.shutil, "which", lambda name: None)
    with pytest.raises(SystemExit) as err:
        hub._download("t1", hub.ASSET_FMT)
    msg = str(err.value)
    assert "release-t1.tar.gz" in msg and "name resolution failed" in msg and "gh auth login" in msg
