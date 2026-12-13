"""Gate 2 manifest: SHA-256 of the frozen benchmark v1 files, and a check against a local copy.

The benchmark data lives on Drive, not in git, so teammates cannot tell by eye whether their
``train_subgraph/`` or ``harm_benefit_sets.parquet`` is the frozen one (``DEC-013`` and ``DEC-014`` both
changed files after a first share). ``results/gate2_manifest.json`` records the hash, size and row count of
each frozen file. Anyone can run ``--verify`` against their own data folder before running ``M6``/``M8``/``M11``.

Write the manifest (B, after any change to the frozen files)::

    python -m src.data.gate2_manifest --data-dir data --out results/gate2_manifest.json

Check a local copy (everyone else)::

    python -m src.data.gate2_manifest --data-dir <your data folder> --verify results/gate2_manifest.json

Hashes are of the parquet *bytes*, so a copy that was re-written by another library version will not match
even if the rows are identical: download the Drive copy instead of rebuilding it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import polars as pl

from src.config import add_config_arg, get_config, load_config

FROZEN_FILES: tuple[str, ...] = (
    "harm_benefit_sets.parquet",
    "splits_v1.parquet",
    "matched_pairs_v1.parquet",
    "matched_pairs_tier2_v1.parquet",
    "train_subgraph/nodes.parquet",
    "train_subgraph/edges.parquet",
    "drug_centric_subgraph/nodes.parquet",
    "drug_centric_subgraph/edges.parquet",
)
REQUIRED_FILES = frozenset(FROZEN_FILES) - {"matched_pairs_tier2_v1.parquet"}


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def describe(path: Path) -> dict[str, Any]:
    return {
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
        "rows": int(pl.scan_parquet(path).select(pl.len()).collect().item()),
    }


def build_manifest(data_dir: Path, files: Sequence[str] = FROZEN_FILES) -> dict[str, Any]:
    present: dict[str, Any] = {}
    missing_required: list[str] = []
    for rel in files:
        p = data_dir / rel
        if p.is_file():
            present[rel] = describe(p)
        elif rel in REQUIRED_FILES:
            missing_required.append(rel)
    if missing_required:
        raise FileNotFoundError(f"required frozen files missing under {data_dir}: {missing_required}")
    return {"benchmark_version": "v1", "files": present}


def verify(data_dir: Path, manifest: dict[str, Any]) -> list[str]:
    """Return a list of problems (empty = the local copy matches the manifest)."""
    problems: list[str] = []
    for rel, want in manifest["files"].items():
        p = data_dir / rel
        if not p.is_file():
            problems.append(f"MISSING  {rel}")
            continue
        got = describe(p)
        if got["sha256"] != want["sha256"]:
            problems.append(f"CHANGED  {rel}: rows {got['rows']:,} (frozen {want['rows']:,}), sha256 differs")
    return problems


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_config_arg(p)
    p.add_argument("--data-dir", type=Path, default=None)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--verify", type=Path, default=None, help="manifest to check --data-dir against")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    app_cfg = load_config(args.config) if args.config else get_config()
    data_dir = args.data_dir or app_cfg.paths.data_dir
    out_path = args.out or (app_cfg.paths.results_dir / "gate2_manifest.json")

    if args.verify is not None:
        manifest = json.loads(args.verify.read_text(encoding="utf-8"))
        problems = verify(data_dir, manifest)
        for line in problems:
            print(line)
        print("OK: local copy matches the frozen v1 manifest" if not problems else f"{len(problems)} file(s) differ from the frozen v1 manifest")
        return 1 if problems else 0
    manifest = build_manifest(data_dir)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for rel, d in manifest["files"].items():
        print(f"{rel:40s} {d['rows']:>10,} rows  {d['sha256'][:16]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
