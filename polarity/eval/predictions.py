from __future__ import annotations

import argparse
import gzip
import io
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

REQUIRED_KEYS = {"disease_id", "drug_id", "score", "model_name", "split_id"}


def open_text(path: Path, mode: str = "r") -> Any:
    """Open a prediction file as text; a name ending in ``.gz`` is compressed (about 12 times smaller).

    Compressed files are written with a fixed timestamp, so the same rows always give the same bytes.
    """
    path = Path(path)
    if path.suffix != ".gz":
        return path.open(mode, encoding="utf-8")
    if mode == "w":
        raw = path.open("wb")
        return io.TextIOWrapper(gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=6, mtime=0, filename=""), encoding="utf-8", write_through=False)
    return gzip.open(path, "rt", encoding="utf-8")


def validate_file(
    pred_path: Path,
    candidate_pool: set[str] | None = None,
    strict_pool: bool = False,
) -> tuple[list[str], dict]:
    """Validate a prediction JSONL file against the M3 schema."""
    errors: list[str] = []
    seen_keys: set[tuple[str, str, str, str]] = set()
    drugs_by_disease: dict[str, set[str]] = defaultdict(set)
    n_rows = 0

    with open_text(pred_path) as fh:
        for line_no, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            n_rows += 1

            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(f"Line {line_no}: invalid JSON ({exc})")
                continue

            if not isinstance(row, dict):
                errors.append(f"Line {line_no}: expected JSON object")
                continue

            missing = REQUIRED_KEYS - row.keys()
            if missing:
                errors.append(f"Line {line_no}: missing keys {sorted(missing)}")
                continue

            for key in ("disease_id", "drug_id", "model_name", "split_id"):
                val = row[key]
                if not isinstance(val, str) or not val.strip():
                    errors.append(f"Line {line_no}: '{key}' must be a non-empty string")

            score = row["score"]
            if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
                errors.append(f"Line {line_no}: 'score' must be a finite number, got {score!r}")

            dup_key = (str(row["disease_id"]), str(row["drug_id"]), str(row["model_name"]), str(row["split_id"]))
            if dup_key in seen_keys:
                errors.append(f"Line {line_no}: duplicate row for {dup_key}")
            seen_keys.add(dup_key)

            drugs_by_disease[str(row["disease_id"])].add(str(row["drug_id"]))

            if candidate_pool is not None and str(row["drug_id"]) not in candidate_pool:
                errors.append(f"Line {line_no}: drug_id {row['drug_id']!r} not in candidate pool")

    if n_rows == 0:
        errors.append("File contains zero prediction rows")

    if candidate_pool is not None and strict_pool:
        for dis_id, scored_drugs in drugs_by_disease.items():
            missing_drugs = len(candidate_pool - scored_drugs)
            if missing_drugs > 0:
                errors.append(
                    f"Disease {dis_id}: missing {missing_drugs}/{len(candidate_pool)} candidate pool drugs"
                )

    summary = {
        "rows": n_rows,
        "diseases": len(drugs_by_disease),
        "unique_drugs": len({d for ds in drugs_by_disease.values() for d in ds}),
    }
    return errors, summary


def write_predictions_jsonl(
    rows: Iterable[Mapping[str, object]],
    out_path: Path,
) -> int:
    """Write M3 prediction rows to JSONL, skipping any non-finite scores."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open_text(out_path, "w") as fh:
        for row in rows:
            score = float(row["score"])  # type: ignore[arg-type]
            if not math.isfinite(score):
                continue
            fh.write(json.dumps(dict(row)) + "\n")
            count += 1
    return count


def load_validated_predictions(
    pred_paths: Sequence[Path],
    *,
    candidate_pool: set[str] | None = None,
    strict_pool: bool = False,
    error_label: str = "schema validation",
) -> Any:
    """Validate every prediction JSONL file up front and return a concatenated Polars DataFrame."""
    import polars as pl

    if not pred_paths:
        raise ValueError("pred_paths must contain at least one prediction JSONL file.")
    for path in pred_paths:
        errs, _ = validate_file(path, candidate_pool=candidate_pool, strict_pool=strict_pool)
        if errs:
            raise ValueError(f"{path} failed {error_label}: {errs[:5]}")
    frames = [pl.read_ndjson(io.BytesIO(gzip.open(path).read()) if Path(path).suffix == ".gz" else path) for path in pred_paths]
    return pl.concat(frames, how="vertical_relaxed") if len(frames) > 1 else frames[0]


def load_pool(pool_path: Path) -> set[str]:
    if pool_path.suffix == ".parquet":
        import polars as pl
        df = pl.read_parquet(pool_path)
        col = "drug_id" if "drug_id" in df.columns else "id"
        return set(df[col].cast(pl.String).to_list())
    return {line.strip() for line in pool_path.read_text(encoding="utf-8").splitlines() if line.strip()}


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate prediction JSONL files (M3).")
    parser.add_argument("files", nargs="+", type=Path, help="Prediction JSONL files to check.")
    parser.add_argument("--pool", type=Path, default=None, help="Optional candidate drug pool (.txt or .parquet).")
    parser.add_argument("--strict-pool", action="store_true", help="Fail if a covered disease omits pool drugs.")
    args = parser.parse_args()

    pool = load_pool(args.pool) if args.pool else None
    failed = False

    for path in args.files:
        errors, summary = validate_file(path, candidate_pool=pool, strict_pool=args.strict_pool)
        if errors:
            failed = True
            print(f"[FAIL] {path}: {len(errors)} error(s)")
            for err in errors[:10]:
                print(f"  - {err}")
        else:
            print(f"[PASS] {path}: {summary}")

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())