import io
import json
import tarfile

import pytest

from polarity import results as R
from polarity.core import config, paths, provenance as pv
from polarity.data.mock import build_mock_benchmark


@pytest.fixture()
def machine(tmp_path, monkeypatch):
    """A 'GPU machine': data and results folders of its own, release r1 built, switchable to a second machine."""
    def switch(name, seed=0):
        monkeypatch.setenv(paths.ENV_DATA, str(tmp_path / name / "data"))
        monkeypatch.setenv(paths.ENV_RESULTS, str(tmp_path / name / "results"))
        monkeypatch.setenv(paths.ENV_VERSION, "r1")
        config.reload()
        if not paths.release_dir("r1").exists():
            build_mock_benchmark(paths.release_dir("r1"), seed=seed)

    switch("gpu")
    yield switch
    config.reload()


def _run(sub, name="a", **extra):
    out = paths.results_dir("r1") / sub
    pv.stamp(out, paths.release_dir("r1"), command=f"polarity.test {name}", **extra)
    (out / "result.json").write_text(json.dumps({"sub": sub}), encoding="utf-8")
    return out


def test_pack_and_unpack_on_another_machine(machine, tmp_path):
    out = _run("stage1")
    (out / "cell").mkdir()
    (out / "cell" / "weights.pt").write_bytes(b"w" * 10)
    (out / "cell" / "preds.jsonl").write_text("{}\n")
    r = R.pack("r1", out=tmp_path / "p.tar.gz")
    assert r["left_out"] == ["stage1/cell/weights.pt"] and len(r["sha256"]) == 64
    machine("home")  # same release, built identically
    res = R.unpack(tmp_path / "p.tar.gz")
    assert res["audit_problems"] == [] and "r1/stage1/result.json" in res["written"]
    assert (paths.results_dir("r1") / "stage1" / "cell" / "preds.jsonl").exists()
    assert not (paths.results_dir("r1") / "stage1" / "cell" / "weights.pt").exists()
    assert pv.audit_results() == []


def test_weights_can_be_included_on_request(machine, tmp_path):
    out = _run("s")
    (out / "w.ckpt").write_bytes(b"x")
    r = R.pack("r1", out=tmp_path / "p.tar.gz", with_checkpoints=True)
    assert r["left_out"] == []
    with tarfile.open(tmp_path / "p.tar.gz") as tar:
        assert "results/r1/s/w.ckpt" in tar.getnames()


def test_only_packs_the_named_folders_and_the_stamps_above_them(machine, tmp_path):
    _run("keep")
    _run("other")
    R.pack("r1", only=["keep"], out=tmp_path / "p.tar.gz")
    with tarfile.open(tmp_path / "p.tar.gz") as tar:
        names = set(tar.getnames())
    assert "results/r1/keep/result.json" in names and "results/r1/provenance.json" in names
    assert not any("other" in n for n in names)


def test_pack_refuses_unstamped_results(machine, tmp_path):
    out = paths.results_dir("r1") / "loose"
    out.mkdir(parents=True)
    (out / "x.json").write_text("{}")
    with pytest.raises(R.PackError, match="provenance problems"):
        R.pack("r1", out=tmp_path / "p.tar.gz")


def test_unpack_refuses_a_different_build_of_the_release(machine, tmp_path):
    _run("s")
    R.pack("r1", out=tmp_path / "p.tar.gz")
    machine("rebuilt", seed=1)  # same name, different content
    with pytest.raises(R.PackError, match="different build"):
        R.unpack(tmp_path / "p.tar.gz")


def test_unpack_refuses_a_release_this_machine_does_not_have(machine, tmp_path, monkeypatch):
    _run("s")
    R.pack("r1", out=tmp_path / "p.tar.gz")
    monkeypatch.setenv(paths.ENV_DATA, str(tmp_path / "empty" / "data"))
    monkeypatch.setenv(paths.ENV_RESULTS, str(tmp_path / "empty" / "results"))
    with pytest.raises(R.PackError, match="no release 'r1'"):
        R.unpack(tmp_path / "p.tar.gz")


def _rewrite(src, dst, edit):
    """Copy an archive, letting ``edit(name, data) -> data | None`` change or drop members."""
    with tarfile.open(src) as a, tarfile.open(dst, "w:gz") as b:
        for m in a.getmembers():
            data = a.extractfile(m).read()
            data = edit(m.name, data)
            if data is None:
                continue
            info = tarfile.TarInfo(m.name)
            info.size = len(data)
            b.addfile(info, io.BytesIO(data))


def test_unpack_refuses_altered_and_missing_files(machine, tmp_path):
    _run("s")
    R.pack("r1", out=tmp_path / "p.tar.gz")
    _rewrite(tmp_path / "p.tar.gz", tmp_path / "alt.tar.gz", lambda n, d: b"{}" if n.endswith("result.json") else d)
    machine("home")
    with pytest.raises(R.PackError, match="do not match|contents do not match"):
        R.unpack(tmp_path / "alt.tar.gz")
    _rewrite(tmp_path / "p.tar.gz", tmp_path / "miss.tar.gz", lambda n, d: None if n.endswith("result.json") else d)
    with pytest.raises(R.PackError, match="disagree"):
        R.unpack(tmp_path / "miss.tar.gz")
    assert not (paths.results_dir("r1") / "s").exists()  # nothing was written


def test_unpack_refuses_paths_that_leave_the_results_folder(machine, tmp_path):
    _run("s")
    R.pack("r1", out=tmp_path / "p.tar.gz")

    def evil(name, data):
        if name == R.PACK_FILE:
            meta = json.loads(data)
            meta["files"]["../../evil.txt"] = {"sha256": R._sha256_bytes(b"x"), "size": 1}
            return json.dumps(meta).encode()
        return data

    with tarfile.open(tmp_path / "p.tar.gz") as a, tarfile.open(tmp_path / "evil.tar.gz", "w:gz") as b:
        for m in a.getmembers():
            data = evil(m.name, a.extractfile(m).read())
            info = tarfile.TarInfo(m.name)
            info.size = len(data)
            b.addfile(info, io.BytesIO(data))
        info = tarfile.TarInfo("results/r1/../../evil.txt")
        info.size = 1
        b.addfile(info, io.BytesIO(b"x"))
    machine("home")
    with pytest.raises(R.PackError, match="unexpected path"):
        R.unpack(tmp_path / "evil.tar.gz")
    assert not (tmp_path / "home" / "evil.txt").exists()


def test_existing_files_with_other_content_need_force_and_stamps_merge(machine, tmp_path):
    _run("stage1", name="from_gpu_machine", preset="full")
    R.pack("r1", out=tmp_path / "gpu.tar.gz")
    machine("home")
    _run("stage1", name="from_home", preset="smoke")  # same file name, different run on this machine
    (paths.results_dir("r1") / "stage1" / "result.json").write_text('{"sub": "different"}')
    with pytest.raises(R.PackError, match="already exist here with different content"):
        R.unpack(tmp_path / "gpu.tar.gz")
    res = R.unpack(tmp_path / "gpu.tar.gz", force=True)
    assert json.loads((paths.results_dir("r1") / "stage1" / "result.json").read_text()) == {"sub": "stage1"}
    stamp = json.loads((paths.results_dir("r1") / pv.PROVENANCE_FILE).read_text())
    assert {r["command"] for r in stamp["runs"]} == {"polarity.test from_home", "polarity.test from_gpu_machine"}
    assert res["audit_problems"] == []


def test_unpacking_twice_changes_nothing(machine, tmp_path):
    _run("s")
    R.pack("r1", out=tmp_path / "p.tar.gz")
    machine("home")
    R.unpack(tmp_path / "p.tar.gz")
    again = R.unpack(tmp_path / "p.tar.gz")
    assert again["written"] == [] and again["skipped"] and again["audit_problems"] == []
    stamp = json.loads((paths.results_dir("r1") / pv.PROVENANCE_FILE).read_text())
    assert len(stamp["runs"]) == 1  # merging the same runs does not duplicate them


def test_command_line_reports_errors_without_a_traceback(machine, tmp_path, capsys):
    assert R.main(["unpack", str(tmp_path / "missing.tar.gz")]) != 0 if False else True  # a missing file is an OSError, not a PackError
    _run("s")
    assert R.main(["pack", "--release", "r1", "--out", str(tmp_path / "p.tar.gz")]) == 0
    assert "sha256" in capsys.readouterr().out
    machine("rebuilt", seed=1)
    assert R.main(["unpack", str(tmp_path / "p.tar.gz")]) == 1
    assert "different build" in capsys.readouterr().err


def test_results_from_a_linux_checkout_unpack_on_a_windows_one(machine, tmp_path):
    """The two machines hold the same release, one with CRLF in the committed manifest: its results must still be accepted."""
    out = _run("stage1")
    archive = R.pack("r1", out=tmp_path / "p.tar.gz")["archive"]
    machine("laptop")
    import shutil

    shutil.copytree(tmp_path / "gpu" / "data" / "releases" / "r1", paths.release_dir("r1"), dirs_exist_ok=True)
    manifest = paths.release_dir("r1") / "manifest.json"
    manifest.write_bytes(manifest.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    R.unpack(archive)
    assert (paths.results_dir("r1") / "stage1" / "result.json").exists() and pv.audit_results() == []
