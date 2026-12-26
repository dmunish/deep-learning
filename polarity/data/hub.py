"""Data hub: the one entry point for obtaining, building, verifying and sharing data.

    python -m polarity.data.hub status               what is on disk and whether it verifies
    python -m polarity.data.hub fetch <source|all>   download an external source (see config/sources.yaml)
    python -m polarity.data.hub subgraph             build the drug-centric subgraph from OptimusKG
    python -m polarity.data.hub build [--version V]  build a benchmark release from config/benchmark.yaml
    python -m polarity.data.hub verify [--version V] re-hash a release against its manifest (+ recorded inputs)
    python -m polarity.data.hub lock                 record hashes of external inputs in config/sources.lock.json
    python -m polarity.data.hub pull [--version V] [--subgraph] [--no-ot]   download the released build and the two Open
                                                     Targets snapshots the temporal test needs (and, to rebuild the
                                                     release yourself, the subgraph it was built from) and verify them
    python -m polarity.data.hub publish [--version V] [--yes]   package and upload the release, its Open Targets
                                                     snapshots and its subgraph (asks first)

Two ways to get a release, with the same result: ``build`` it from sources, or ``pull`` the hosted copy. Either
way, the manifest committed under ``data/releases/<version>/manifest.json`` is the authority: files whose hashes
do not match it are rejected. Releases are immutable: ``build`` refuses to overwrite one unless ``--force``.

The subgraph is the root of the chain and its upstream (Harvard Dataverse) can be offline, so the hosted release also
carries it (``subgraph-<version>.tar.gz``). Its expected hashes come from the release manifest (``inputs``), or for
releases built before that field existed, from the committed ``config/sources.lock.json``. A downloaded subgraph that
does not match is never moved over a good local one.

Every deep-model run scores the temporal test itself, so a machine that only pulls the release also needs the two Open Targets
snapshots (CC0, under 1 MB). They travel as a third asset (``ot-snapshots-<version>.tar.gz``) and are checked against the
hashes in the committed ``config/sources.lock.json``, with the same never-replace-a-good-copy rule.
"""

from __future__ import annotations

import argparse
import http.client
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
REPO = "dmunish/deep-learning"
TAG_FMT = "data-{version}"
ASSET_URL = "https://github.com/{repo}/releases/download/{tag}/{asset}"
ASSET_FMT = "release-{version}.tar.gz"
SUBGRAPH_ASSET_FMT = "subgraph-{version}.tar.gz"
OT_ASSET_FMT = "ot-snapshots-{version}.tar.gz"
SUBGRAPH_FILES = ("nodes.parquet", "edges.parquet")


# ----------------------------------------------------------------------------- lock of external inputs


def _lock_path() -> Path:
    return config.config_dir() / LOCK_FILE


def _input_files() -> list[Path]:
    """The subgraph and every external file, except those named in ``lock_exclude`` of config/sources.yaml.

    Excluded files (a downloaded source that was explored and not adopted, for example) stay on disk but are neither
    locked nor required to exist on another machine."""
    import fnmatch

    skip = config.section("sources").get("lock_exclude") or []
    base = paths.data_dir()

    def kept(p: Path) -> bool:
        rel = p.relative_to(base).as_posix() if p.is_relative_to(base) else p.as_posix()
        return not any(fnmatch.fnmatch(rel, pat) for pat in skip)

    files: list[Path] = []
    for root in (paths.subgraph_dir(), paths.external_dir()):
        files += [p for p in root.rglob("*") if p.is_file() and kept(p)] if root.exists() else []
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


def _unpack_verified(archive: Path, dest: Path, expected: dict[str, str | None], what: str) -> dict[str, bool]:
    """Extract a flat archive to a scratch folder, check every file's hash, and only then replace the local files."""
    dest.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=".incoming-", dir=dest))
    try:
        with tarfile.open(archive) as tar:
            unexpected = [m.name for m in tar.getmembers() if m.name not in expected or not m.isfile()]
            if unexpected:
                raise SystemExit(f"unexpected entries in the {what} archive: {unexpected}")
            tar.extractall(tmp, filter="data")
        result = {f: (tmp / f).exists() and inputs.file_sha256(tmp / f) == expected[f] for f in expected}
        if all(result.values()):
            for f in expected:
                os.replace(tmp / f, dest / f)
        return result
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def unpack_subgraph(archive: Path, version: str | None = None) -> dict[str, bool]:
    """Extract to a scratch folder, check the hashes, and only then replace the local files (never on a mismatch)."""
    return _unpack_verified(archive, paths.subgraph_dir(), expected_subgraph_hashes(version), "subgraph")


# ----------------------------------------------------------------------------- Open Targets snapshots (temporal test)


def ot_dir() -> Path:
    return paths.external_dir() / "ot"


def ot_files() -> tuple[str, ...]:
    """The two snapshot files the temporal test reads (versions in config/sources.yaml)."""
    v = config.section("sources")["sources"]["open_targets"]["versions"]
    return tuple(f"warn_{v[k]}.parquet" for k in ("old", "new"))


def expected_ot_hashes(*, strict: bool = True) -> dict[str, str | None]:
    """sha256 the snapshots must have, from the committed lock file (run ``hub lock`` on a trusted copy to record them)."""
    locked: dict[str, Any] = {}
    if _lock_path().exists():
        locked = json.loads(_lock_path().read_text(encoding="utf-8")).get("files", {})
    try:
        rel = ot_dir().relative_to(paths.data_dir()).as_posix()
    except ValueError:
        rel = "external/ot"
    out: dict[str, str | None] = {}
    for f in ot_files():
        h = locked.get(f"{rel}/{f}", {}).get("sha256")
        if h is None and strict:
            raise SystemExit(f"no recorded hash for the Open Targets snapshot {f} in {LOCK_FILE} (run `hub lock` on a trusted copy)")
        out[f] = h
    return out


def ot_matches() -> dict[str, bool]:
    expected = expected_ot_hashes()
    return {f: (ot_dir() / f).exists() and inputs.file_sha256(ot_dir() / f) == expected[f] for f in ot_files()}


def package_ot(version: str | None = None) -> Path:
    """Archive the local snapshots, but only if they are exactly the locked ones."""
    bad = [f for f, ok in ot_matches().items() if not ok]
    if bad:
        raise SystemExit(f"the local Open Targets snapshots do not match the recorded hashes ({bad}); refusing to package them")
    archive = paths.release_dir(version).parent / OT_ASSET_FMT.format(version=paths.release_dir(version).name)
    archive.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "w:gz") as tar:
        for f in ot_files():
            tar.add(ot_dir() / f, arcname=f)
    return archive


def unpack_ot(archive: Path) -> dict[str, bool]:
    return _unpack_verified(archive, ot_dir(), expected_ot_hashes(), "Open Targets snapshot")


# ----------------------------------------------------------------------------- hosting (GitHub release assets)


def _gh(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["gh", *args], check=True, text=True)


def _fetch(url: str, dest: Path, tries: int = 3) -> None:  # pragma: no cover - network
    """Download ``url`` to ``dest``: the file appears whole or not at all, and a dropped connection is retried."""
    import time
    import urllib.error
    import urllib.request

    part = dest.with_name(dest.name + ".part")
    for attempt in range(1, tries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "polarity-hub"})
            with urllib.request.urlopen(req, timeout=60) as resp, open(part, "wb") as out:
                shutil.copyfileobj(resp, out, 1 << 20)
            part.replace(dest)
            return
        except (OSError, http.client.HTTPException) as err:  # URLError and HTTPError are OSErrors
            denied = isinstance(err, urllib.error.HTTPError) and err.code in (401, 403, 404)
            if denied or attempt == tries:
                raise
            time.sleep(2 * attempt)


def _download(version: str | None, asset_fmt: str) -> Path:
    """Get one release asset. The release is public, so a plain download works anywhere (no login, no ``gh``);
    ``gh`` is the fallback for a private repository."""
    v = paths.release_dir(version).name
    dest = paths.release_dir(version).parent
    dest.mkdir(parents=True, exist_ok=True)
    name, tag = asset_fmt.format(version=v), TAG_FMT.format(version=v)
    url = ASSET_URL.format(repo=REPO, tag=tag, asset=name)
    print(f"downloading {name}", flush=True)
    try:
        _fetch(url, dest / name)
        return dest / name
    except (OSError, http.client.HTTPException) as err:
        reason = f"{url}: {err}"
    if shutil.which("gh"):
        _gh("release", "download", tag, "--repo", REPO, "--pattern", name, "--dir", str(dest), "--clobber")
        return dest / name
    raise SystemExit(f"could not download {name} ({reason}). If the repository is private, install the GitHub CLI and run "
                     f"`gh auth login`; otherwise check the network, or download the file by hand into {dest}")


def pull_release(version: str | None = None) -> dict[str, bool]:  # pragma: no cover - network
    return unpack_release(_download(version, ASSET_FMT), version)


def pull_subgraph(version: str | None = None) -> dict[str, bool]:  # pragma: no cover - network
    return unpack_subgraph(_download(version, SUBGRAPH_ASSET_FMT), version)


def pull_ot(version: str | None = None) -> dict[str, bool]:  # pragma: no cover - network
    return unpack_ot(_download(version, OT_ASSET_FMT))


_LABEL_SOURCE_TO_CONFIG = {"sidekick": "sidekick", "chembl_withdrawn": "chembl_withdrawn", "atc": "drugcentral",
                           "sider_adr": "sider", "drugcentral_contraindications": "drugcentral"}


def release_notes(version: str) -> str:
    """Text of the GitHub release: what the files are, the attribution, and the licences of every source in them.

    The release derives from OptimusKG (non-commercial, share-alike), so anyone downloading it must be told."""
    srcs = config.section("sources")["sources"]
    mpath = paths.release_dir(version).parent / version / MANIFEST_FILE
    enabled = json.loads(mpath.read_text(encoding="utf-8")).get("label_sources", {}).get("enabled", []) if mpath.exists() else []
    used = ["optimuskg", *dict.fromkeys(_LABEL_SOURCE_TO_CONFIG[e] for e in enabled if e in _LABEL_SOURCE_TO_CONFIG), "open_targets"]
    lines = [f"Benchmark data {version} for the polarity project (https://github.com/dmunish/deep-learning).", "",
             f"- `release-{version}.tar.gz`: the benchmark release; check it against `data/releases/{version}/manifest.json` in the repository "
             "(`python -m polarity.data.hub pull` does this).",
             f"- `ot-snapshots-{version}.tar.gz`: the two Open Targets drug-warning snapshots the temporal test reads.",
             f"- `subgraph-{version}.tar.gz`: the drug-centred subgraph of OptimusKG the release was built from.", "",
             "**Licence and attribution.** This data is derived from OptimusKG (Harvard Dataverse; arXiv 2604.27269). It is shared for "
             "non-commercial use, with attribution, under the same terms (CC BY-NC-SA 4.0). Changes: a drug-centred subgraph, labels, "
             "splits and features built as described in `docs/datasheet.md`. Sources and their licences:", ""]
    lines += [f"- {k}: {srcs[k].get('license', 'see config/sources.yaml')}" for k in used if k in srcs]
    return "\n".join(lines)


def publish_release(version: str | None = None, *, yes: bool = False) -> list[Path]:
    """Upload the release, its Open Targets snapshots and, when it is on disk, the subgraph it was built from (all verified first)."""
    v = paths.release_dir(version).name
    bad = [f for f, ok in verify_release(version).items() if not ok]
    if bad:
        raise SystemExit(f"refusing to publish a release that does not verify: {bad}")
    assets = [package_release(version)]
    if all((ot_dir() / f).exists() for f in ot_files()):
        assets.append(package_ot(version))  # refuses when they differ from the locked copies
    else:
        print(f"note: no Open Targets snapshots in {ot_dir()}; machines that pull this release will need `hub fetch ot`")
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
        _gh("release", "create", tag, "--title", f"Benchmark data {v}", "--notes", release_notes(v))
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


def _ot_state() -> bool | None:
    """True/False when the snapshots can be compared with the lock, None when absent or unlocked."""
    try:
        if not all((ot_dir() / f).exists() for f in ot_files()):
            return None
        return all(ot_matches().values())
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
        "ot_snapshots_match_lock": _ot_state(),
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
    ap.add_argument("--no-ot", action="store_true", help="pull: skip the Open Targets snapshots (only if the temporal test is switched off)")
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
        for name, fn in (("release", pull_release), *((("ot snapshots", pull_ot),) if not a.no_ot else ()),
                         *((("subgraph", pull_subgraph),) if a.subgraph else ())):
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
