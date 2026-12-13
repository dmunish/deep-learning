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

from src.config import add_config_arg, get_config, load_config


EXPECTED_COLUMNS: tuple[str, ...] = (
    "entity_type",
    "optimuskg_id",
    "optimuskg_name",
    "primekg_id",
    "primekg_name",
    "match_type",
)

REVIEW_VERDICT_ALIASES: dict[str, str] = {
    "": "",
    "correct": "correct",
    "ok": "correct",
    "yes": "correct",
    "wrong": "wrong",
    "bad": "wrong",
    "no": "wrong",
    "ambiguous": "ambiguous",
    "unsure": "ambiguous",
    "uncertain": "ambiguous",
}


def normalize_review_verdict(raw: str | None) -> str:
    """Normalize M9 spot-check verdicts (`correct|wrong|ambiguous` or blank)."""
    key = (raw or "").strip().lower()
    if key not in REVIEW_VERDICT_ALIASES:
        raise ValueError(f"Unsupported review verdict {raw!r}; expected one of correct, wrong, ambiguous, or blank.")
    return REVIEW_VERDICT_ALIASES[key]


def _read_review_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        required = set(EXPECTED_COLUMNS) | {"verdict"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"Review CSV {path} missing required columns {sorted(required)}; got {reader.fieldnames}")
        rows: list[dict[str, str]] = []
        for row in reader:
            cleaned = {k: str(row[k]) for k in EXPECTED_COLUMNS}
            cleaned["verdict"] = normalize_review_verdict(row.get("verdict"))
            cleaned["note"] = str(row.get("note") or "")
            rows.append(cleaned)
        return rows


def load_review_verdicts(
    review_csv: Path | None = None,
    fallback_review_csv: Path | None = None,
) -> tuple[list[dict[str, str]], set[tuple[str, str]], dict[str, Any]]:
    """Load ID-map spot-check verdicts where `review_csv` overrides `fallback_review_csv` row-by-row.

    Keeping provisional ontology/name checks in a separate fallback CSV allows Person A
    to replace or override any row cleanly by filling `docs/id_map_check.csv`.
    """
    merged_by_key: dict[tuple[str, str], dict[str, str]] = {}
    ordered_keys: list[tuple[str, str]] = []

    if fallback_review_csv is not None and fallback_review_csv.exists():
        for row in _read_review_csv(fallback_review_csv):
            key = (row["entity_type"], row["optimuskg_id"])
            if key not in merged_by_key:
                ordered_keys.append(key)
            merged_by_key[key] = {
                **row,
                "verdict_source": "provisional" if row["verdict"] else "pending",
            }

    primary_overrides = 0
    if review_csv is not None and review_csv.exists():
        for row in _read_review_csv(review_csv):
            key = (row["entity_type"], row["optimuskg_id"])
            if key not in merged_by_key:
                ordered_keys.append(key)
                merged_by_key[key] = {
                    **row,
                    "verdict_source": "primary" if row["verdict"] else "pending",
                }
                if row["verdict"]:
                    primary_overrides += 1
            elif row["verdict"]:
                merged_by_key[key] = {**row, "verdict_source": "primary"}
                primary_overrides += 1

    merged_rows = [merged_by_key[k] for k in ordered_keys]
    excluded_pairs = {(r["entity_type"], r["optimuskg_id"]) for r in merged_rows if r["verdict"] == "wrong"}

    counts = {"correct": 0, "wrong": 0, "ambiguous": 0, "pending": 0}
    provisional_used = 0
    for row in merged_rows:
        v = row["verdict"] or "pending"
        counts[v] += 1
        if row["verdict_source"] == "provisional":
            provisional_used += 1

    decided_clear = counts["correct"] + counts["wrong"]
    reviewed = decided_clear + counts["ambiguous"]
    summary: dict[str, Any] = {
        "total": len(merged_rows),
        "reviewed": reviewed,
        "correct": counts["correct"],
        "wrong": counts["wrong"],
        "ambiguous": counts["ambiguous"],
        "pending": counts["pending"],
        "primary_overrides": primary_overrides,
        "provisional_used": provisional_used,
        "excluded_count": len(excluded_pairs),
        "precision_excl_ambiguous": round(counts["correct"] / decided_clear, 4) if decided_clear else None,
        "precision_strict": round(counts["correct"] / reviewed, 4) if reviewed else None,
    }
    return merged_rows, excluded_pairs, summary


def filter_id_map_rows(
    rows: Sequence[dict[str, str]],
    excluded_pairs: set[tuple[str, str]],
) -> list[dict[str, str]]:
    """Drop rows explicitly flagged as `wrong` during M9 spot-check review."""
    if not excluded_pairs:
        return list(rows)
    return [r for r in rows if (r["entity_type"], r["optimuskg_id"]) not in excluded_pairs]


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


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sample PrimeKG<->OptimusKG ID map for A's M9 check.")
    add_config_arg(parser)
    parser.add_argument("--id-map", type=Path, default=None)
    parser.add_argument("--out-sample", type=Path, default=None)
    parser.add_argument("--n-samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--diseases", type=Path, default=None, help="Optional test diseases .txt for coverage JSON.")
    parser.add_argument("--pool", type=Path, default=None, help="Optional test pool .txt for coverage JSON.")
    parser.add_argument("--out-coverage", type=Path, default=None)
    parser.add_argument("--summarize-review", type=Path, default=None, help="Primary M9 review CSV (e.g., docs/id_map_check.csv).")
    parser.add_argument("--fallback-review", type=Path, default=None, help="Optional provisional review CSV overridden by primary.")
    parser.add_argument("--out-review-summary", type=Path, default=None, help="Optional JSON path for merged M9 review summary.")
    args = parser.parse_args(argv)

    app_cfg = load_config(args.config) if args.config else get_config()
    tc = app_cfg.models.txgnn
    pc = app_cfg.paths
    id_map = args.id_map or (pc.data_dir / "id_map_primekg_optimuskg.csv")
    out_sample = args.out_sample or (pc.docs_dir / "id_map_check.csv")
    n_samples = args.n_samples if args.n_samples is not None else tc.review_n_samples
    seed = args.seed if args.seed is not None else tc.review_seed

    if args.summarize_review is not None or args.fallback_review is not None:
        _, _, summary = load_review_verdicts(args.summarize_review, args.fallback_review)
        payload = json.dumps(summary, indent=2)
        if args.out_review_summary is not None:
            args.out_review_summary.parent.mkdir(parents=True, exist_ok=True)
            args.out_review_summary.write_text(payload, encoding="utf-8")
        print(payload)
        return 0

    rows = load_id_map_rows(id_map)
    dups = validate_id_map_uniqueness(rows)
    if dups:
        raise ValueError(f"Duplicate optimuskg_id entries found: {dups[:5]} (total {len(dups)})")

    sample = sample_id_map_for_review(rows, n_samples=n_samples, seed=seed)
    out_sample.parent.mkdir(parents=True, exist_ok=True)
    with out_sample.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(EXPECTED_COLUMNS) + ["verdict", "note"])
        writer.writeheader()
        writer.writerows(sample)

    if args.diseases is not None and args.pool is not None and args.out_coverage is not None:
        dis_list = [x.strip() for x in args.diseases.read_text(encoding="utf-8").splitlines() if x.strip()]
        drg_list = [x.strip() for x in args.pool.read_text(encoding="utf-8").splitlines() if x.strip()]
        cov = compute_test_pool_coverage(rows, dis_list, drg_list)
        args.out_coverage.parent.mkdir(parents=True, exist_ok=True)
        args.out_coverage.write_text(json.dumps(cov, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
