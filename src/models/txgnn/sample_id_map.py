"""ID-map validation, stratified 50-row review sampler, and test-pool coverage check (M9).

Designed to consume `data/id_map_primekg_optimuskg.csv` produced by
`src/models/txgnn/build_id_map.py` (columns: `entity_type`, `optimuskg_id`,
`optimuskg_name`, `primekg_id`, `primekg_name`, `match_type`).
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence


EXPECTED_COLUMNS: tuple[str, ...] = (
    "entity_type",
    "optimuskg_id",
    "optimuskg_name",
    "primekg_id",
    "primekg_name",
    "match_type",
)


def load_id_map_rows(map_csv: Path) -> list[dict[str, str]]:
    """Read `data/id_map_primekg_optimuskg.csv` and verify required columns exist."""
    with map_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None or not set(EXPECTED_COLUMNS).issubset(reader.fieldnames):
            raise ValueError(
                f"ID map {map_csv} missing required columns {EXPECTED_COLUMNS}; got {reader.fieldnames}"
            )
        return [{k: str(row[k]) for k in EXPECTED_COLUMNS} for row in reader]


def validate_id_map_uniqueness(rows: Sequence[dict[str, str]]) -> list[str]:
    """Return duplicate `(entity_type, optimuskg_id)` keys that would overwrite in `load_id_map`."""
    seen: set[tuple[str, str]] = set()
    duplicates: list[str] = []
    for row in rows:
        key = (row["entity_type"], row["optimuskg_id"])
        if key in seen:
            duplicates.append(f"{key[0]}:{key[1]}")
        seen.add(key)
    return duplicates


def sample_id_map_for_review(
    rows: Sequence[dict[str, str]],
    *,
    n_samples: int = 50,
    seed: int = 42,
) -> list[dict[str, str]]:
    """Deterministically sample `n_samples` rows stratified by `(entity_type, match_type)`.

    Adds blank `verdict` (`correct|wrong|ambiguous`) and `note` columns for Person A's
    M9 Step 3 spot-check (`docs/id_map_check.csv`).
    """
    if n_samples <= 0 or not rows:
        return []

    rng = random.Random(seed)
    strata: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        strata[(row["entity_type"], row["match_type"])].append(row)

    # Sort strata keys deterministically and shuffle within each stratum.
    ordered_keys = sorted(strata.keys())
    for key in ordered_keys:
        rng.shuffle(strata[key])

    total = len(rows)
    target = min(n_samples, total)
    picked: list[dict[str, str]] = []
    cursors: dict[tuple[str, str], int] = {k: 0 for k in ordered_keys}

    # Proportional initial allocation with at least 1 per non-empty stratum if target allows.
    for key in ordered_keys:
        if len(picked) >= target:
            break
        share = max(1, round(target * len(strata[key]) / total))
        take = min(share, len(strata[key]), target - len(picked))
        picked.extend(strata[key][:take])
        cursors[key] = take

    # Fill any rounding remainder round-robin across strata.
    while len(picked) < target:
        progressed = False
        for key in ordered_keys:
            if len(picked) >= target:
                break
            idx = cursors[key]
            if idx < len(strata[key]):
                picked.append(strata[key][idx])
                cursors[key] = idx + 1
                progressed = True
        if not progressed:
            break

    out: list[dict[str, str]] = []
    for row in picked:
        out.append({**row, "verdict": "", "note": ""})
    return out


def compute_test_pool_coverage(
    rows: Sequence[dict[str, str]],
    diseases: Sequence[str],
    candidate_drugs: Sequence[str],
) -> dict[str, Any]:
    """Compute M9 Step 2 coverage specifically over eligible test diseases and test pool drugs."""
    mapped_dis = {r["optimuskg_id"]: r["match_type"] for r in rows if r["entity_type"] == "disease"}
    mapped_drg = {r["optimuskg_id"]: r["match_type"] for r in rows if r["entity_type"] == "drug"}

    dis_hits = [d for d in diseases if d in mapped_dis]
    drg_hits = [d for d in candidate_drugs if d in mapped_drg]

    def _pct(part: int, total: int) -> float:
        return round((100.0 * part / total), 2) if total > 0 else 0.0

    return {
        "eligible_test_diseases_total": len(diseases),
        "eligible_test_diseases_mapped": len(dis_hits),
        "eligible_test_diseases_coverage_pct": _pct(len(dis_hits), len(diseases)),
        "test_pool_drugs_total": len(candidate_drugs),
        "test_pool_drugs_mapped": len(drg_hits),
        "test_pool_drugs_coverage_pct": _pct(len(drg_hits), len(candidate_drugs)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample PrimeKG<->OptimusKG ID map for A's M9 check.")
    parser.add_argument("--id-map", type=Path, default=Path("data/id_map_primekg_optimuskg.csv"))
    parser.add_argument("--out-sample", type=Path, default=Path("docs/id_map_check.csv"))
    parser.add_argument("--n-samples", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--diseases", type=Path, default=None, help="Optional test diseases .txt for coverage JSON.")
    parser.add_argument("--pool", type=Path, default=None, help="Optional test pool .txt for coverage JSON.")
    parser.add_argument("--out-coverage", type=Path, default=None)
    args = parser.parse_args()

    rows = load_id_map_rows(args.id_map)
    dups = validate_id_map_uniqueness(rows)
    if dups:
        raise ValueError(f"Duplicate optimuskg_id entries found: {dups[:5]} (total {len(dups)})")

    sample = sample_id_map_for_review(rows, n_samples=args.n_samples, seed=args.seed)
    args.out_sample.parent.mkdir(parents=True, exist_ok=True)
    with args.out_sample.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(EXPECTED_COLUMNS) + ["verdict", "note"])
        writer.writeheader()
        writer.writerows(sample)

    if args.diseases is not None and args.pool is not None and args.out_coverage is not None:
        dis_list = [x.strip() for x in args.diseases.read_text(encoding="utf-8").splitlines() if x.strip()]
        drg_list = [x.strip() for x in args.pool.read_text(encoding="utf-8").splitlines() if x.strip()]
        cov = compute_test_pool_coverage(rows, dis_list, drg_list)
        args.out_coverage.parent.mkdir(parents=True, exist_ok=True)
        args.out_coverage.write_text(json.dumps(cov, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
