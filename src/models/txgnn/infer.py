"""Export TxGNN predictions from `full_graph_split1_eval.pkl` in M3 JSONL format (M9).

Omits unmapped `(disease_id, drug_id)` pairs per `docs/prediction_schema.md` and logs
coverage statistics. `--stream` reads only the wanted diseases (see `stream_pickle.py`) because a
plain `pickle.load` of the 3.65 GiB file needs about 14 GiB of RAM. Note: `TxGNNExplorer` weights were pretrained on full PrimeKG
(documented leakage caveat in `docs/feasibility.md` and `project.md` M9 Step 4).
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
from pathlib import Path
from typing import Any, Sequence

from src.config import add_config_arg, get_config, load_config
from src.data.io import add_data_dir_arg, resolve_data_paths, resolve_targets
from src.eval.validate_predictions import validate_file, write_predictions_jsonl
from src.models.txgnn.sample_id_map import (
    compute_test_pool_coverage,
    filter_id_map_rows,
    load_id_map_rows,
    load_review_verdicts,
    validate_id_map_uniqueness,
)


def _rows_to_id_dicts(rows: list[dict[str, str]]) -> tuple[dict[str, str], dict[str, str]]:
    dis_map: dict[str, str] = {}
    drg_map: dict[str, str] = {}
    for row in rows:
        if row["entity_type"] == "disease":
            dis_map[row["optimuskg_id"]] = row["primekg_id"]
        elif row["entity_type"] == "drug":
            drg_map[row["optimuskg_id"]] = row["primekg_id"]
    return dis_map, drg_map


def load_id_map(
    map_csv: Path,
    excluded_pairs: set[tuple[str, str]] | None = None,
) -> tuple[dict[str, str], dict[str, str]]:
    """Return `(opt_disease_to_primekg, opt_drug_to_primekg)`, asserting 1-to-1 keys."""
    rows = load_id_map_rows(map_csv)
    dups = validate_id_map_uniqueness(rows)
    if dups:
        raise ValueError(f"Duplicate optimuskg_id entries in {map_csv}: {dups[:5]} (total {len(dups)})")
    if excluded_pairs:
        rows = filter_id_map_rows(rows, excluded_pairs)
    return _rows_to_id_dicts(rows)


def export_txgnn_predictions(
    predictions_by_prime_pair: dict[str, dict[str, float]],
    dis_map: dict[str, str],
    drg_map: dict[str, str],
    diseases: Sequence[str],
    candidate_drugs: Sequence[str],
    out_jsonl: Path,
    split_id: str = "test_v1",
    model_name: str = "txgnn_explorer_full_graph",
) -> dict[str, int]:
    """Write M3-compliant JSONL for all mapped `(disease, drug)` pairs."""
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    rows_written = 0
    covered_diseases = 0
    covered_drugs_set: set[str] = set()

    def _iter_rows():
        nonlocal covered_diseases
        for dis_id in diseases:
            prime_dis = dis_map.get(dis_id)
            if not prime_dis or prime_dis not in predictions_by_prime_pair:
                continue
            dis_scores = predictions_by_prime_pair[prime_dis]
            disease_had_row = False
            for drg_id in candidate_drugs:
                prime_drg = drg_map.get(drg_id)
                if not prime_drg or prime_drg not in dis_scores:
                    continue
                score = float(dis_scores[prime_drg])
                if not math.isfinite(score):
                    continue
                disease_had_row = True
                covered_drugs_set.add(drg_id)
                yield {
                    "disease_id": dis_id,
                    "drug_id": drg_id,
                    "score": score,
                    "model_name": model_name,
                    "split_id": split_id,
                }
            if disease_had_row:
                covered_diseases += 1

    rows_written = write_predictions_jsonl(_iter_rows(), out_jsonl)

    return {
        "total_diseases": len(diseases),
        "covered_diseases": covered_diseases,
        "total_candidate_drugs": len(candidate_drugs),
        "covered_drugs": len(covered_drugs_set),
        "rows_written": rows_written,
    }


def export_and_report_coverage(
    eval_pkl_path: Path,
    id_map_csv: Path,
    diseases: Sequence[str],
    candidate_drugs: Sequence[str],
    out_jsonl: Path,
    out_coverage_json: Path | None = None,
    split_id: str = "test_v1",
    model_name: str = "txgnn_explorer_full_graph",
    review_csv: Path | None = None,
    fallback_review_csv: Path | None = None,
    stream: bool = False,
) -> dict[str, Any]:
    """Export TxGNN predictions, validate JSONL schema, and optionally write test-pool coverage JSON.

    With `stream=True` the pickle is not loaded whole: only the mapped test diseases are decoded.
    """
    rows = load_id_map_rows(id_map_csv)
    dups = validate_id_map_uniqueness(rows)
    if dups:
        raise ValueError(f"Duplicate optimuskg_id entries in {id_map_csv}: {dups[:5]} (total {len(dups)})")

    excluded_pairs: set[tuple[str, str]] = set()
    review_summary: dict[str, Any] | None = None
    if (review_csv is not None and review_csv.exists()) or (
        fallback_review_csv is not None and fallback_review_csv.exists()
    ):
        _, excluded_pairs, review_summary = load_review_verdicts(review_csv, fallback_review_csv)
        rows = filter_id_map_rows(rows, excluded_pairs)

    dis_map, drg_map = _rows_to_id_dicts(rows)

    stream_stats: dict[str, Any] | None = None
    if stream:
        from src.models.txgnn.stream_pickle import _print_progress, load_prediction_subset

        wanted = {dis_map[d] for d in diseases if d in dis_map}
        preds, stream_stats = load_prediction_subset(eval_pkl_path, wanted, progress=_print_progress)
        if stream_stats["wanted_missing"]:
            print(
                f"WARNING: {stream_stats['wanted_missing']} of {stream_stats['wanted']} mapped PrimeKG diseases "
                "were not found in the pickle.",
                flush=True,
            )
    else:
        with eval_pkl_path.open("rb") as fh:
            payload = pickle.load(fh)
        preds = payload["prediction"] if isinstance(payload, dict) and "prediction" in payload else payload

    export_stats = export_txgnn_predictions(
        predictions_by_prime_pair=preds,
        dis_map=dis_map,
        drg_map=drg_map,
        diseases=diseases,
        candidate_drugs=candidate_drugs,
        out_jsonl=out_jsonl,
        split_id=split_id,
        model_name=model_name,
    )
    errs, _ = validate_file(out_jsonl, candidate_pool=set(candidate_drugs), strict_pool=False)
    if errs:
        raise ValueError(f"Generated TxGNN file {out_jsonl} failed schema check: {errs[:5]}")

    pool_cov = compute_test_pool_coverage(rows, diseases, candidate_drugs)
    combined: dict[str, Any] = {**pool_cov, **export_stats}
    if review_summary is not None:
        combined["review_summary"] = review_summary
    if stream_stats is not None:
        combined["stream"] = stream_stats
    if out_coverage_json is not None:
        out_coverage_json.parent.mkdir(parents=True, exist_ok=True)
        out_coverage_json.write_text(json.dumps(combined, indent=2), encoding="utf-8")
    return combined


def main(argv: Sequence[str] | None = None) -> int:
    cfg = get_config()
    parser = argparse.ArgumentParser(description="Export TxGNN predictions to M3 JSONL (M9).")
    add_config_arg(parser)
    add_data_dir_arg(parser)
    parser.add_argument("--eval-pkl", type=Path, required=True, help="Path to full_graph_split1_eval.pkl")
    parser.add_argument("--id-map", type=Path, default=None, help="Optional ID map CSV (defaults to data-dir/id_map_primekg_optimuskg.csv)")
    parser.add_argument("--diseases", type=Path, default=None)
    parser.add_argument("--pool", type=Path, default=None)
    parser.add_argument("--sets", type=Path, default=None, help="Optional data/harm_benefit_sets.parquet")
    parser.add_argument("--splits", type=Path, default=None, help="Optional data/splits_v1.parquet")
    parser.add_argument("--split-name", choices=["train", "cal", "test"], default=None)
    parser.add_argument("--out-jsonl", type=Path, default=None)
    parser.add_argument("--out-coverage", type=Path, default=None)
    parser.add_argument("--split-id", type=str, default=None)
    parser.add_argument(
        "--review-csv",
        type=Path,
        default=None,
        help="Primary M9 spot-check CSV (Person A's non-empty verdicts override provisional).",
    )
    parser.add_argument(
        "--fallback-review-csv",
        type=Path,
        default=None,
        help="Optional provisional M9 review CSV used when primary verdicts are blank.",
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Decode only the mapped test diseases instead of loading the whole pickle (needs about 1 GB of RAM, not 14 GiB).",
    )
    parser.add_argument(
        "--no-review-filter",
        action="store_true",
        help="Skip dropping `wrong` rows from M9 review CSVs.",
    )
    args = parser.parse_args(argv)

    app_cfg = load_config(args.config) if args.config else cfg
    tc = app_cfg.models.txgnn
    pc = app_cfg.paths
    split_name = args.split_name or app_cfg.eval.split
    out_jsonl = args.out_jsonl or (pc.preds_dir / "txgnn.jsonl")
    out_coverage = args.out_coverage or (pc.results_dir / "id_map_coverage_test.json")
    split_id = args.split_id or tc.split_id
    review_csv = args.review_csv or (pc.docs_dir / "id_map_check.csv")
    fallback_csv = args.fallback_review_csv or (pc.docs_dir / "id_map_check_provisional.csv")

    id_map_csv = args.id_map or resolve_data_paths(args.data_dir, config=app_cfg).id_map
    try:
        diseases, pool, _, _ = resolve_targets(
            sets_path=args.sets,
            splits_path=args.splits,
            diseases_path=args.diseases,
            pool_path=args.pool,
            data_dir=args.data_dir,
            config=app_cfg,
            split_name=split_name,
        )
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))

    summary = export_and_report_coverage(
        eval_pkl_path=args.eval_pkl,
        id_map_csv=id_map_csv,
        diseases=diseases,
        candidate_drugs=pool,
        out_jsonl=out_jsonl,
        out_coverage_json=out_coverage,
        split_id=split_id,
        model_name=tc.model_name,
        review_csv=None if args.no_review_filter else review_csv,
        fallback_review_csv=None if args.no_review_filter else fallback_csv,
        stream=args.stream,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
