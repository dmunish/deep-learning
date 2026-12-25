"""Data hub: the one entry point for obtaining, building, verifying and sharing data.

    python -m polarity.data.hub status               what is on disk and whether it verifies
    python -m polarity.data.hub fetch <source|all>   download an external source (see config/sources.yaml)
    python -m polarity.data.hub subgraph             build the drug-centric subgraph from OptimusKG
    python -m polarity.data.hub build [--version V]  build a benchmark release from config/benchmark.yaml
    python -m polarity.data.hub verify [--version V] re-hash a release against its manifest (+ recorded inputs)
    python -m polarity.data.hub lock                 record hashes of external inputs in config/sources.lock.json
    python -m polarity.data.hub pull [--version V]   download the released build from GitHub and verify it
    python -m polarity.data.hub publish [--version V] [--yes]   package and upload a release (asks first)

Two ways to get a release, with the same result: ``build`` it from sources, or ``pull`` the hosted copy. Either
way, the manifest committed under ``data/releases/<version>/manifest.json`` is the authority: files whose hashes
do not match it are rejected. Releases are immutable: ``build`` refuses to overwrite one unless ``--force``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tarfile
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


def _gh(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["gh", *args], check=True, text=True)


def pull_release(version: str | None = None) -> dict[str, bool]:  # pragma: no cover - network
    v = paths.release_dir(version).name
    dest = paths.release_dir(version).parent
    dest.mkdir(parents=True, exist_ok=True)
    _gh("release", "download", TAG_FMT.format(version=v), "--pattern", ASSET_FMT.format(version=v), "--dir", str(dest), "--clobber")
    return unpack_release(dest / ASSET_FMT.format(version=v), version)


def publish_release(version: str | None = None, *, yes: bool = False) -> Path:  # pragma: no cover - network
    v = paths.release_dir(version).name
    bad = [f for f, ok in verify_release(version).items() if not ok]
    if bad:
        raise SystemExit(f"refusing to publish a release that does not verify: {bad}")
    archive = package_release(version)
    if not yes:
        raise SystemExit(f"would upload {archive} to GitHub release {TAG_FMT.format(version=v)}; re-run with --yes "
                         "(check the licences in config/sources.yaml first: some inputs are not redistributable)")
    tag = TAG_FMT.format(version=v)
    if subprocess.run(["gh", "release", "view", tag], capture_output=True).returncode != 0:
        _gh("release", "create", tag, "--title", f"Benchmark data {v}", "--notes", f"Release files for benchmark {v}; see manifest.json")
    _gh("release", "upload", tag, str(archive), "--clobber")
    return archive


# ----------------------------------------------------------------------------- status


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
        "subgraph_present": (sub / "nodes.parquet").exists() and (sub / "edges.parquet").exists(),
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
        res = pull_release(a.version)
        print("verified" if all(res.values()) else f"MISMATCH: {[f for f, ok in res.items() if not ok]}")
        return 0 if all(res.values()) else 1
    elif a.cmd == "publish":
        print(publish_release(a.version, yes=a.yes))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
