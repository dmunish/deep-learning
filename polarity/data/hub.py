"""Data hub: the one entry point for obtaining, building, verifying and sharing data.

    python -m polarity.data.hub status               what is on disk and whether it verifies
    python -m polarity.data.hub fetch <source|all>   download an external source (see config/sources.yaml)
    python -m polarity.data.hub subgraph             build the drug-centric subgraph from OptimusKG
    python -m polarity.data.hub build [--version V]  build a benchmark release from config/benchmark.yaml
    python -m polarity.data.hub verify [--version V] re-hash a release against its manifest (+ recorded inputs)
    python -m polarity.data.hub lock                 record hashes of external inputs in config/sources.lock.json
    python -m polarity.data.hub pull [--version V] [--subgraph]   download the released build (and, to rebuild it
                                                     yourself, the subgraph it was built from) and verify it
    python -m polarity.data.hub publish [--version V] [--yes]   package and upload the release and its subgraph (asks first)

Two ways to get a release, with the same result: ``build`` it from sources, or ``pull`` the hosted copy. Either
way, the manifest committed under ``data/releases/<version>/manifest.json`` is the authority: files whose hashes
do not match it are rejected. Releases are immutable: ``build`` refuses to overwrite one unless ``--force``.

The subgraph is the root of the chain and its upstream (Harvard Dataverse) can be offline, so the hosted release also
carries it (``subgraph-<version>.tar.gz``). Its expected hashes come from the release manifest (``inputs``), or for
releases built before that field existed, from the committed ``config/sources.lock.json``. A downloaded subgraph that
does not match is never moved over a good local one.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path
from typing import Any, Sequence

import polars as pl

from polarity.core import config, paths
from polarity.core.schemas import MANIFEST_FILE
from polarity.data import build as build_mod
from polarity.data import inputs, sources
from polarity.data import subgraph as subgraph_mod

LOCK_FILE = "sources.lock.json"
TAG_FMT = "data-{version}"
ASSET_FMT = "release-{version}.tar.gz"
SUBGRAPH_ASSET_FMT = "subgraph-{version}.tar.gz"
SUBGRAPH_FILES = ("nodes.parquet", "edges.parquet")


# ----------------------------------------------------------------------------- lock of external inputs


def _lock_path() -> Path:
    return config.config_dir() / LOCK_FILE


def _input_files() -> list[Path]:
    """Everything a build can read: the subgraph and every external file."""
    files: list[Path] = []
    for root in (paths.subgraph_dir(), paths.external_dir()):
        files += [p for p in root.rglob("*") if p.is_file()] if root.exists() else []
    return sorted(files)


def lock_sources() -> dict[str, Any]:
    """Record sha256 and size of the subgraph and every external file (committed, so inputs are comparable across machines)."""
    base = paths.data_dir()
    files = {p.relative_to(base).as_posix(): {"sha256": inputs.file_sha256(p), "size": p.stat().st_size} for p in _input_files()}
    lock = {"files": files}
    _lock_path().write_text(json.dumps(lock, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return lock


def verify_sources() -> dict[str, str]:
    """``{file: 'ok' | 'changed' | 'missing'}`` for every locked input (extra untracked files are not an error)."""
    if not _lock_path().exists():
        return {}
    base = paths.data_dir()
    out: dict[str, str] = {}
    for rel, meta in json.loads(_lock_path().read_text(encoding="utf-8")).get("files", {}).items():
        f = base / rel
        out[rel] = "missing" if not f.exists() else ("ok" if inputs.file_sha256(f) == meta["sha256"] else "changed")
    return out


# ----------------------------------------------------------------------------- releases


def build_release(version: str | None = None, *, force: bool = False) -> dict[str, Any]:
    out = paths.release_dir(version)
    if (out / MANIFEST_FILE).exists() and not force:
        raise SystemExit(f"release {out.name} already exists and is immutable; use --force to rebuild it (or bump benchmark_version)")
    raw = inputs.load_inputs(paths.subgraph_dir(), paths.external_dir(), config.section("benchmark")["label_sources"])
    return build_mod.build_benchmark(raw, out, build_mod.BuildConfig())


def verify_release(version: str | None = None) -> dict[str, bool]:
    return build_mod.verify_manifest(paths.release_dir(version))


def package_release(version: str | None = None) -> Path:
    src = paths.release_dir(version)
    archive = src.parent / ASSET_FMT.format(version=src.name)
    with tarfile.open(archive, "w:gz") as tar:
        for f in sorted(src.iterdir()):
            tar.add(f, arcname=f.name)
    return archive


def unpack_release(archive: Path, version: str | None = None) -> dict[str, bool]:
    """Extract into the release directory and check every file against the (already committed) manifest."""
    dest = paths.release_dir(version)
    committed = (dest / MANIFEST_FILE).read_bytes() if (dest / MANIFEST_FILE).exists() else None
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as tar:
        for m in tar.getmembers():
            if m.name != Path(m.name).name:  # flat archives only: no path traversal
                raise SystemExit(f"unexpected path in archive: {m.name}")
        tar.extractall(dest, filter="data")
    if committed is not None:
        (dest / MANIFEST_FILE).write_bytes(committed)  # the committed manifest, not the archive's, is the authority
    return build_mod.verify_manifest(dest)


# ----------------------------------------------------------------------------- subgraph (the release's root input)


def expected_subgraph_hashes(version: str | None = None, *, strict: bool = True) -> dict[str, str | None]:
    """sha256 the subgraph files must have for this release.

    Taken from the release manifest's recorded inputs; for a release built before that field existed, from the
    committed lock file. With ``strict`` a missing hash is an error, otherwise it is ``None``.
    """
    mpath = paths.release_dir(version) / MANIFEST_FILE
    recorded = json.loads(mpath.read_text(encoding="utf-8")).get("inputs", {}) if mpath.exists() else {}
    locked: dict[str, Any] = {}
    if _lock_path().exists():
        locked = json.loads(_lock_path().read_text(encoding="utf-8")).get("files", {})
    try:
        rel = paths.subgraph_dir().relative_to(paths.data_dir()).as_posix()
    except ValueError:
        rel = "processed/subgraph"
    out: dict[str, str | None] = {}
    for f in SUBGRAPH_FILES:
        h = recorded.get(f) or locked.get(f"{rel}/{f}", {}).get("sha256")
        if h is None and strict:
            raise SystemExit(f"no recorded hash for the subgraph file {f}: neither the manifest of release "
                             f"{paths.release_dir(version).name} nor {LOCK_FILE} has one (run `hub lock` on a trusted copy)")
        out[f] = h
    return out


def subgraph_matches(version: str | None = None) -> dict[str, bool]:
    """Do the local subgraph files exist and match the recorded hashes?"""
    expected = expected_subgraph_hashes(version)
    sub = paths.subgraph_dir()
    return {f: (sub / f).exists() and inputs.file_sha256(sub / f) == expected[f] for f in SUBGRAPH_FILES}


def package_subgraph(version: str | None = None) -> Path:
    """Archive the local subgraph, but only if it is exactly the one the release was built from."""
    bad = [f for f, ok in subgraph_matches(version).items() if not ok]
    if bad:
        raise SystemExit(f"the local subgraph does not match the recorded hashes ({bad}); refusing to package it")
    name = paths.release_dir(version).name
    archive = paths.release_dir(version).parent / SUBGRAPH_ASSET_FMT.format(version=name)
    with tarfile.open(archive, "w:gz") as tar:
        for f in SUBGRAPH_FILES:
            tar.add(paths.subgraph_dir() / f, arcname=f)
    return archive


def unpack_subgraph(archive: Path, version: str | None = None) -> dict[str, bool]:
    """Extract to a scratch folder, check the hashes, and only then replace the local files (never on a mismatch)."""
    expected = expected_subgraph_hashes(version)
    dest = paths.subgraph_dir()
    dest.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=".incoming-", dir=dest))
    try:
        with tarfile.open(archive) as tar:
            unexpected = [m.name for m in tar.getmembers() if m.name not in SUBGRAPH_FILES or not m.isfile()]
            if unexpected:
                raise SystemExit(f"unexpected entries in the subgraph archive: {unexpected}")
            tar.extractall(tmp, filter="data")
        result = {f: (tmp / f).exists() and inputs.file_sha256(tmp / f) == expected[f] for f in SUBGRAPH_FILES}
        if all(result.values()):
            for f in SUBGRAPH_FILES:
                os.replace(tmp / f, dest / f)
        return result
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ----------------------------------------------------------------------------- hosting (GitHub release assets)


def _gh(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["gh", *args], check=True, text=True)


def _download(version: str | None, asset_fmt: str) -> Path:  # pragma: no cover - network
    v = paths.release_dir(version).name
    dest = paths.release_dir(version).parent
    dest.mkdir(parents=True, exist_ok=True)
    _gh("release", "download", TAG_FMT.format(version=v), "--pattern", asset_fmt.format(version=v), "--dir", str(dest), "--clobber")
    return dest / asset_fmt.format(version=v)


def pull_release(version: str | None = None) -> dict[str, bool]:  # pragma: no cover - network
    return unpack_release(_download(version, ASSET_FMT), version)


def pull_subgraph(version: str | None = None) -> dict[str, bool]:  # pragma: no cover - network
    return unpack_subgraph(_download(version, SUBGRAPH_ASSET_FMT), version)


def publish_release(version: str | None = None, *, yes: bool = False) -> list[Path]:
    """Upload the release and, when it is on disk, the subgraph it was built from (both verified first)."""
    v = paths.release_dir(version).name
    bad = [f for f, ok in verify_release(version).items() if not ok]
    if bad:
        raise SystemExit(f"refusing to publish a release that does not verify: {bad}")
    assets = [package_release(version)]
    sub = paths.subgraph_dir()
    if all((sub / f).exists() for f in SUBGRAPH_FILES):
        assets.append(package_subgraph(version))  # refuses when it differs from what the release recorded
    else:
        print(f"note: no local subgraph in {sub}; publishing the release without it")
    tag = TAG_FMT.format(version=v)
    if not yes:
        raise SystemExit(f"would upload {[a.name for a in assets]} to GitHub release {tag}; re-run with --yes "
                         "(check the licences in config/sources.yaml first: OptimusKG is CC BY-NC-SA 4.0, so keep the "
                         "repository private or the use non-commercial with attribution; raw external sources are never uploaded)")
    if subprocess.run(["gh", "release", "view", tag], capture_output=True).returncode != 0:
        _gh("release", "create", tag, "--title", f"Benchmark data {v}", "--notes", f"Release files for benchmark {v}; see manifest.json")
    _gh("release", "upload", tag, *map(str, assets), "--clobber")
    return assets


# ----------------------------------------------------------------------------- status


def _subgraph_state() -> bool | None:
    """True/False when a local subgraph can be compared with recorded hashes, None when it cannot (absent or no hash)."""
    try:
        if not all((paths.subgraph_dir() / f).exists() for f in SUBGRAPH_FILES):
            return None
        return all(subgraph_matches().values())
    except SystemExit:
        return None


def status() -> dict[str, Any]:
    sub = paths.subgraph_dir()
    releases = paths.release_dir().parent
    rel: dict[str, Any] = {}
    for d in sorted(releases.glob("*")) if releases.exists() else []:
        if d.is_dir() and (d / MANIFEST_FILE).exists():
            m = json.loads((d / MANIFEST_FILE).read_text(encoding="utf-8"))
            ok = all(build_mod.verify_manifest(d).values())
            rel[d.name] = {"verifies": ok, "leakage_all_pass": m.get("leakage_all_pass"),
                           "label_sources": m.get("label_sources", {}).get("enabled", m.get("label_sources", {}).get("external"))}
    return {
        "active_release": paths.benchmark_version(),
        "subgraph_present": all((sub / f).exists() for f in SUBGRAPH_FILES),
        "subgraph_matches_recorded_hashes": _subgraph_state(),
        "external_files": len(_input_files()),
        "enabled_label_sources": [k for k, v in config.section("benchmark")["label_sources"].items() if v],
        "releases": rel,
        "locked_inputs": {k: sum(1 for v in verify_sources().values() if v == k) for k in ("ok", "changed", "missing")},
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["status", "fetch", "subgraph", "build", "verify", "lock", "pull", "publish"])
    ap.add_argument("what", nargs="?", default=None, help="fetch: sider|kegg|ot|drugcentral|withdrawn|sidekick|all")
    ap.add_argument("--version", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--subgraph", action="store_true", help="pull: also download the subgraph the release was built from")
    a = ap.parse_args(argv)
    if a.cmd == "status":
        print(json.dumps(status(), indent=2))
    elif a.cmd == "fetch":
        return sources.main([a.what or "all"])
    elif a.cmd == "subgraph":
        return subgraph_mod.main([])
    elif a.cmd == "build":
        m = build_release(a.version, force=a.force)
        print(json.dumps({k: m[k] for k in ("version", "tier_counts", "leakage_all_pass")}, indent=2))
        return 0 if m["leakage_all_pass"] else 2
    elif a.cmd == "verify":
        res = verify_release(a.version)
        for f, ok in res.items():
            print(("OK   " if ok else "FAIL ") + f)
        src = verify_sources()
        for f, s in src.items():
            if s != "ok":
                print(f"INPUT {s.upper():8s} {f}")
        return 0 if all(res.values()) and all(s == "ok" for s in src.values()) else 1
    elif a.cmd == "lock":
        print(f"locked {len(lock_sources()['files'])} files -> {_lock_path()}")
    elif a.cmd == "pull":
        ok = True
        for name, fn in (("release", pull_release), *((("subgraph", pull_subgraph),) if a.subgraph else ())):
            res = fn(a.version)
            ok &= all(res.values())
            print(f"{name}: " + ("verified" if all(res.values()) else f"MISMATCH {[f for f, good in res.items() if not good]}"))
        return 0 if ok else 1
    elif a.cmd == "publish":
        for asset in publish_release(a.version, yes=a.yes):
            print("uploaded", asset)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
