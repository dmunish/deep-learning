"""Pack results to send back from a GPU machine, and unpack them somewhere else with the stamps checked.

    python -m polarity.results pack   [--release V] [--only SUBFOLDER ...] [--out FILE] [--with-checkpoints]
    python -m polarity.results unpack ARCHIVE [--force]

``pack`` bundles ``results/<release>/`` (or only the named sub-folders, plus the stamps above them) into one archive with a
``PACK.json`` that lists every file's sha256, and prints the archive's sha256 so the receiver can compare it. It refuses
when anything it would pack is unstamped or stamped for another build (the same audit as ``polarity.core.provenance audit``).
Model weights (``*.pt``, ``*.pth``, ``*.ckpt``) are left out unless asked for: runs delete them by default anyway.

``unpack`` refuses an archive for a release this machine does not have, one whose build differs from this machine's (manifest
hash), one whose files do not match ``PACK.json``, or one whose paths leave ``results/<release>/``. A file that already exists
with different content is an error unless ``--force``; the stamp files are merged instead (the runs from both are kept), so
results from two machines can sit in one release folder. Nothing is written until every check has passed.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path, PurePosixPath
from typing import Any, Sequence

from polarity.core import paths, provenance
from polarity.core.provenance import PROVENANCE_FILE
from polarity.core.schemas import MANIFEST_FILE

PACK_FILE = "PACK.json"
FORMAT = 1
WEIGHT_SUFFIXES = (".pt", ".pth", ".ckpt")
CHECKPOINT_DIR_NAMES = ("checkpoints", "ckpt", "epoch_bench_ckpt")


class PackError(RuntimeError):
    """The archive or the folder to pack is not acceptable; nothing was written."""


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_weights(rel: PurePosixPath) -> bool:
    return rel.suffix in WEIGHT_SUFFIXES or any(p in CHECKPOINT_DIR_NAMES or p.endswith("_ckpt") for p in rel.parts[:-1])


# ----------------------------------------------------------------------------- pack


def _collect(root: Path, only: Sequence[str] | None, with_checkpoints: bool) -> tuple[list[Path], list[str]]:
    """Files to pack under ``root`` (a release's results folder), plus the weights that were left out."""
    chosen = [root / o for o in only] if only else [root]
    missing = [str(c) for c in chosen if not c.exists()]
    if missing:
        raise PackError(f"nothing to pack at {missing}")
    files: set[Path] = set()
    for c in chosen:
        files |= {c} if c.is_file() else {f for f in c.rglob("*") if f.is_file()}
        p = c if c.is_dir() else c.parent  # the stamps above the chosen folder travel with it
        while True:
            if (p / PROVENANCE_FILE).exists():
                files.add(p / PROVENANCE_FILE)
            if p == root or p.parent == p:
                break
            p = p.parent
    left_out: list[str] = []
    keep: list[Path] = []
    for f in sorted(files):
        rel = PurePosixPath(f.relative_to(root).as_posix())
        if not with_checkpoints and _is_weights(rel):
            left_out.append(rel.as_posix())
        else:
            keep.append(f)
    if not keep:
        raise PackError(f"{root} has no files to pack")
    return keep, left_out


def pack(release: str | None = None, *, only: Sequence[str] | None = None, out: Path | str | None = None,
         with_checkpoints: bool = False) -> dict[str, Any]:
    """Write the archive and return ``{"archive", "sha256", "files", "left_out", ...}``."""
    release = release or paths.benchmark_version()
    root = paths.results_dir(release)
    if not root.exists():
        raise PackError(f"no results for release {release!r} under {paths.results_root()}")
    problems = [p for p in provenance.audit_results() if p.split("/", 1)[0] == release]
    if problems:
        raise PackError("refusing to pack results with provenance problems:\n  " + "\n  ".join(problems))
    stamp = provenance.release_stamp(paths.release_dir(release))
    files, left_out = _collect(root, only, with_checkpoints)
    listing = {f.relative_to(root).as_posix(): {"sha256": provenance._sha256(f), "size": f.stat().st_size} for f in files}
    meta = {"format": FORMAT, "release": release, "manifest_sha256": stamp["manifest_sha256"],
            "benchmark_version": stamp["benchmark_version"], **provenance.git_state(), "files": listing}
    archive = Path(out) if out else Path.cwd() / f"results-{release}-{_sha256_bytes(json.dumps(listing, sort_keys=True).encode())[:10]}.tar.gz"
    archive.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "w:gz") as tar:
        body = (json.dumps(meta, indent=1, sort_keys=True) + "\n").encode()
        info = tarfile.TarInfo(PACK_FILE)
        info.size = len(body)
        tar.addfile(info, io.BytesIO(body))
        for f in files:
            tar.add(f, arcname=f"results/{release}/{f.relative_to(root).as_posix()}")
    return {"archive": archive, "sha256": provenance._sha256(archive), "release": release, "files": len(files),
            "left_out": left_out}


# ----------------------------------------------------------------------------- unpack


def _read_pack(tar: tarfile.TarFile) -> dict[str, Any]:
    try:
        member = tar.getmember(PACK_FILE)
    except KeyError:
        raise PackError(f"not a results pack: no {PACK_FILE}") from None
    meta = json.loads(tar.extractfile(member).read().decode("utf-8"))  # type: ignore[union-attr]
    if meta.get("format") != FORMAT:
        raise PackError(f"unsupported pack format {meta.get('format')!r}")
    return meta


def _target(release: str, name: str) -> Path:
    """Where an archive member goes, refusing anything that leaves ``results/<release>/``."""
    parts = PurePosixPath(name).parts
    if len(parts) < 3 or parts[0] != "results" or parts[1] != release or ".." in parts or PurePosixPath(name).is_absolute():
        raise PackError(f"unexpected path in archive: {name}")
    dest = paths.results_dir(release).joinpath(*parts[2:])
    try:
        dest.resolve().relative_to(paths.results_dir(release).resolve())
    except ValueError:
        raise PackError(f"unexpected path in archive: {name}") from None
    return dest


def _merge_stamps(old: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    merged = {**new, **old}
    merged["runs"] = list(old.get("runs", [])) + [r for r in new.get("runs", []) if r not in old.get("runs", [])]
    return merged


def unpack(archive: Path | str, *, force: bool = False) -> dict[str, Any]:
    """Check everything, then write. Returns ``{"release", "written", "merged", "skipped"}``."""
    with tarfile.open(archive) as tar:
        meta = _read_pack(tar)
        release = meta["release"]
        manifest = paths.release_dir(release) / MANIFEST_FILE
        if not manifest.exists():
            raise PackError(f"this machine has no release {release!r} (pull or build it first: python -m polarity.data.hub pull)")
        local = provenance.text_sha256(manifest)
        if local != meta["manifest_sha256"]:
            raise PackError(f"the pack was made on a different build of release {release!r} "
                            f"(manifest {meta['manifest_sha256'][:12]}, this machine has {local[:12]})")
        members = {m.name: m for m in tar.getmembers() if m.name != PACK_FILE}
        bad_type = [n for n, m in members.items() if not m.isfile()]
        if bad_type:
            raise PackError(f"unexpected entries in the archive (only plain files are allowed): {bad_type}")
        listed = {f"results/{release}/{rel}" for rel in meta["files"]}
        if set(members) != listed:
            raise PackError(f"the archive and {PACK_FILE} disagree: extra {sorted(set(members) - listed)}, "
                            f"missing {sorted(listed - set(members))}")
        payload: dict[str, bytes] = {}
        for name, m in members.items():
            data = tar.extractfile(m).read()  # type: ignore[union-attr]
            rel = name.split("/", 2)[2]
            if _sha256_bytes(data) != meta["files"][rel]["sha256"]:
                raise PackError(f"{name}: contents do not match {PACK_FILE} (damaged or altered)")
            _target(release, name)
            payload[name] = data
    for name, data in payload.items():  # stamps must belong to this build too
        if name.endswith("/" + PROVENANCE_FILE):
            doc = json.loads(data.decode("utf-8"))
            if doc.get("manifest_sha256") != local:
                raise PackError(f"{name}: stamped for another build of the release")
    conflicts = []
    for name, data in payload.items():
        dest = _target(release, name)
        if dest.exists() and dest.name != PROVENANCE_FILE and dest.read_bytes() != data:
            conflicts.append(dest.relative_to(paths.results_root()).as_posix())
    if conflicts and not force:
        raise PackError("these files already exist here with different content (use --force to overwrite):\n  " + "\n  ".join(conflicts))
    written, merged, skipped = [], [], []
    for name, data in payload.items():
        dest = _target(release, name)
        rel = dest.relative_to(paths.results_root()).as_posix()
        if dest.exists() and dest.name == PROVENANCE_FILE:
            both = _merge_stamps(json.loads(dest.read_text(encoding="utf-8")), json.loads(data.decode("utf-8")))
            dest.write_text(json.dumps(both, indent=2) + "\n", encoding="utf-8")
            merged.append(rel)
        elif dest.exists() and dest.read_bytes() == data:
            skipped.append(rel)
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            written.append(rel)
    problems = [p for p in provenance.audit_results() if p.split("/", 1)[0] == release]
    return {"release": release, "written": written, "merged": merged, "skipped": skipped, "audit_problems": problems}


# ----------------------------------------------------------------------------- command line


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pk = sub.add_parser("pack")
    pk.add_argument("--release", default=None)
    pk.add_argument("--only", nargs="*", default=None, help="sub-folders of results/<release>/ to pack (default: all)")
    pk.add_argument("--out", default=None)
    pk.add_argument("--with-checkpoints", action="store_true")
    up = sub.add_parser("unpack")
    up.add_argument("archive")
    up.add_argument("--force", action="store_true")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    try:
        if a.cmd == "pack":
            r = pack(a.release, only=a.only, out=a.out, with_checkpoints=a.with_checkpoints)
            print(f"packed {r['files']} files for release {r['release']} -> {r['archive']}")
            if r["left_out"]:
                print(f"left out {len(r['left_out'])} weight files (use --with-checkpoints to include them)")
            print(f"sha256 {r['sha256']}   (send this with the archive; the receiver can compare it)")
            return 0
        r = unpack(a.archive, force=a.force)
    except PackError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    print(f"release {r['release']}: wrote {len(r['written'])} files, merged {len(r['merged'])} stamps, "
          f"skipped {len(r['skipped'])} identical files")
    if r["audit_problems"]:
        print("provenance problems after unpacking:\n  " + "\n  ".join(r["audit_problems"]), file=sys.stderr)
        return 1
    print("results are stamped and match this machine's release")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
