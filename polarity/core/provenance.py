"""Provenance: bind every results folder to the exact benchmark release it was computed on.

Two failures this prevents, both of which happened in the pilot: a number quoted from a build other than the one the
other results used, and a folder that quietly mixes outputs from two builds.

* ``stamp(out_dir, bench_dir, command=...)`` is called once by every entry point that writes results. It writes
  ``<out_dir>/provenance.json`` (release name, sha256 of the release manifest, git commit, command) and **refuses** if
  the folder already holds results stamped with a different manifest hash, or if ``out_dir`` sits under another
  release's results folder.
* ``audit_results`` checks that every file under ``results/<release>/`` has a stamp on its path (its own folder or an
  ancestor) and that the stamp matches the committed manifest of that release. A test runs it on the repository, so an
  unstamped or mismatching result fails the build.

    python -m polarity.core.provenance audit                       # exit 1 on any problem
    python -m polarity.core.provenance stamp-existing --release pilot --note "..."   # one-off, for results made before stamping
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

from polarity.core import config, paths
from polarity.core.schemas import MANIFEST_FILE

PROVENANCE_FILE = "provenance.json"


class ProvenanceError(RuntimeError):
    """Raised when results would be written next to results from a different release."""


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def text_sha256(path: Path | str) -> str:
    """Hash of a text file that git manages, with Windows line endings read as Unix ones.

    A checkout with ``core.autocrlf`` changes the bytes of the same committed file, so a hash of the raw bytes differs between
    a Windows and a Linux machine and a stamp made on one would be rejected on the other. Binary files keep ``_sha256``."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def release_stamp(bench_dir: Path | str) -> dict[str, Any]:
    """Identity of a release: its folder name, the version it declares, and the hash of its manifest."""
    bench = Path(bench_dir).resolve()
    manifest = bench / MANIFEST_FILE
    if not manifest.exists():
        raise ProvenanceError(f"{bench} has no {MANIFEST_FILE}: not a benchmark release (build or pull one first)")
    return {"release": bench.name, "benchmark_version": json.loads(manifest.read_text(encoding="utf-8")).get("version"),
            "manifest_sha256": text_sha256(manifest)}


def git_state() -> dict[str, Any]:
    """Commit and whether the working tree had uncommitted changes (``None`` outside a git checkout)."""
    def run(*args: str) -> str | None:
        try:
            r = subprocess.run(["git", *args], cwd=config.ROOT, capture_output=True, text=True, timeout=20)
            return r.stdout.strip() if r.returncode == 0 else None
        except (OSError, subprocess.SubprocessError):
            return None

    commit, dirty = run("rev-parse", "HEAD"), run("status", "--porcelain")
    return {"git_commit": commit, "git_dirty": None if dirty is None else bool(dirty)}


def config_hashes() -> dict[str, str]:
    """sha256 of every ``config/*.yaml``: runs made under different settings are visible as such."""
    return {f.name: text_sha256(f)[:16] for f in sorted(config.config_dir().glob("*.yaml"))}


def _results_release_of(path: Path) -> str | None:
    """Name of the release folder under ``results/`` that ``path`` lives in (``None`` if it is elsewhere)."""
    try:
        rel = path.resolve().relative_to(paths.results_root().resolve())
    except ValueError:
        return None
    return rel.parts[0] if rel.parts else None


def _write_or_check(folder: Path, rel: dict[str, Any], run: dict[str, Any], *, retroactive: bool = False,
                    note: str | None = None) -> dict[str, Any]:
    folder.mkdir(parents=True, exist_ok=True)
    f = folder / PROVENANCE_FILE
    if f.exists():
        doc = json.loads(f.read_text(encoding="utf-8"))
        if doc.get("manifest_sha256") != rel["manifest_sha256"]:
            raise ProvenanceError(
                f"{folder} holds results for release {doc.get('release')!r} (manifest {str(doc.get('manifest_sha256'))[:12]}); "
                f"refusing to add results for release {rel['release']!r} (manifest {rel['manifest_sha256'][:12]}). "
                "Write to a different folder, or delete the old results first.")
    else:
        doc = {**rel, "runs": []}
    if retroactive:
        doc["retroactive"] = True
    if note:
        doc["note"] = note
    if run not in doc["runs"]:
        doc["runs"].append(run)
    f.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return doc


def stamp(out_dir: Path | str, bench_dir: Path | str, *, command: str, retroactive: bool = False, note: str | None = None,
          **extra: Any) -> dict[str, Any]:
    """Bind ``out_dir`` (and, if it is under ``results/<release>/``, that folder too) to the release in ``bench_dir``.

    ``command`` names the entry point (a module name, not a command line: absolute paths do not belong in results).
    ``extra`` records what shaped the run (preset, seeds, split) and must be JSON-serialisable.
    """
    rel = release_stamp(bench_dir)
    out = Path(out_dir)
    area = _results_release_of(out)
    if area is not None and area != rel["release"] and Path(bench_dir).resolve().parent == paths.release_dir().resolve().parent:
        raise ProvenanceError(f"{out} is under results/{area}/ but the benchmark is release {rel['release']!r}: "
                              "set POLARITY_BENCHMARK_VERSION or pass the matching --out")
    run = {"command": command, **git_state(), "config_sha256": config_hashes(), **extra}
    doc = _write_or_check(out, rel, run, retroactive=retroactive, note=note)
    if area is not None:
        root = paths.results_root() / area
        if root.resolve() != out.resolve():
            _write_or_check(root, rel, run, retroactive=retroactive, note=note)
    return doc


# ----------------------------------------------------------------------------- audit


def find_stamp(path: Path, stop: Path) -> Path | None:
    """Nearest ``provenance.json`` on the way from ``path`` up to ``stop`` (inclusive)."""
    p = path if path.is_dir() else path.parent
    stop = stop.resolve()
    while True:
        cand = p / PROVENANCE_FILE
        if cand.exists():
            return cand
        if p.resolve() == stop or p.parent == p:
            return None
        p = p.parent


def audit_results(results_root: Path | str | None = None, releases_dir: Path | str | None = None) -> list[str]:
    """Problems found under ``results/<release>/``: unstamped files, other-release stamps, stale manifest hashes."""
    root = Path(results_root) if results_root else paths.results_root()
    rel_dir = Path(releases_dir) if releases_dir else paths.release_dir().parent
    problems: list[str] = []
    for release_folder in sorted(p for p in root.glob("*") if p.is_dir()) if root.exists() else []:
        manifest = rel_dir / release_folder.name / MANIFEST_FILE
        expected = text_sha256(manifest) if manifest.exists() else None
        for f in sorted(p for p in release_folder.rglob("*") if p.is_file() and p.name != PROVENANCE_FILE):
            st = find_stamp(f, release_folder)
            where = f.relative_to(root).as_posix()
            if st is None:
                problems.append(f"{where}: no {PROVENANCE_FILE} on its path")
                continue
            doc = json.loads(st.read_text(encoding="utf-8"))
            if doc.get("release") != release_folder.name:
                problems.append(f"{where}: stamped for release {doc.get('release')!r}, lives under {release_folder.name!r}")
            elif expected is None:
                problems.append(f"{where}: release {release_folder.name!r} has no manifest to check the stamp against")
            elif doc.get("manifest_sha256") != expected:
                problems.append(f"{where}: stamp does not match the manifest of release {release_folder.name!r}")
    return sorted(set(problems))


def migrate_line_ending_stamps(results_root: Path | str | None = None, releases_dir: Path | str | None = None) -> list[str]:
    """Rewrite stamps made before manifests were hashed with normalised line endings.

    A stamp is changed only when its hash is exactly the hash of this release's manifest with Windows line endings, which
    shows that the content is the same and only the checkout differed. Any other mismatch is left for ``audit`` to report."""
    root = Path(results_root) if results_root else paths.results_root()
    rel_dir = Path(releases_dir) if releases_dir else paths.release_dir().parent
    changed: list[str] = []
    for f in sorted(root.rglob(PROVENANCE_FILE)) if root.exists() else []:
        doc = json.loads(f.read_text(encoding="utf-8"))
        manifest = rel_dir / str(doc.get("release")) / MANIFEST_FILE
        if not manifest.exists() or not doc.get("manifest_sha256"):
            continue
        unix = manifest.read_bytes().replace(b"\r\n", b"\n")
        new, windows = hashlib.sha256(unix).hexdigest(), hashlib.sha256(unix.replace(b"\n", b"\r\n")).hexdigest()
        if doc["manifest_sha256"] == windows != new:
            doc["manifest_sha256"] = new
            doc["manifest_hash_migrated"] = "line endings normalised"
            f.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
            changed.append(f.relative_to(root).as_posix())
    return changed


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["audit", "stamp-existing", "migrate-line-endings"])
    ap.add_argument("--release", default=None)
    ap.add_argument("--note", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "audit":
        problems = audit_results()
        print("\n".join(problems) if problems else "all results are stamped and match their release manifests")
        return 1 if problems else 0
    if a.cmd == "migrate-line-endings":
        changed = migrate_line_ending_stamps()
        print(f"rewrote {len(changed)} stamp(s) made on a checkout with other line endings" if changed else "no stamp needed rewriting")
        return 0
    release = a.release or paths.benchmark_version()
    stamp(paths.results_root() / release, paths.release_dir(release), command="polarity.core.provenance stamp-existing",
          retroactive=True, note=a.note)
    print(f"stamped {paths.results_root() / release}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
