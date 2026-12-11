"""Export TxGNN predictions from `full_graph_split1_eval.pkl` in M3 JSONL format (M9).

Omits unmapped `(disease_id, drug_id)` pairs per `docs/prediction_schema.md` and logs
coverage statistics. Note: `TxGNNExplorer` weights were pretrained on full PrimeKG
(documented leakage caveat in `docs/feasibility.md` and `project.md` M9 Step 4).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import pickle
from pathlib import Path
from typing import Sequence


def load_id_map(map_csv: Path) -> tuple[dict[str, str], dict[str, str]]:
    """Return `(opt_disease_to_primekg, opt_drug_to_primekg)` dictionaries."""
    dis_map: dict[str, str] = {}
    drg_map: dict[str, str] = {}
    with map_csv.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            if row["entity_type"] == "disease":
                dis_map[row["optimuskg_id"]] = row["primekg_id"]
            elif row["entity_type"] == "drug":
                drg_map[row["optimuskg_id"]] = row["primekg_id"]
    return dis_map, drg_map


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

    with out_jsonl.open("w", encoding="utf-8") as fh:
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
                row = {
                    "disease_id": dis_id,
                    "drug_id": drg_id,
                    "score": score,
                    "model_name": model_name,
                    "split_id": split_id,
                }
                fh.write(json.dumps(row) + "\n")
                rows_written += 1
                disease_had_row = True
                covered_drugs_set.add(drg_id)

            if disease_had_row:
                covered_diseases += 1

    return {
        "total_diseases": len(diseases),
        "covered_diseases": covered_diseases,
        "total_candidate_drugs": len(candidate_drugs),
        "covered_drugs": len(covered_drugs_set),
        "rows_written": rows_written,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export TxGNN predictions to M3 JSONL (M9).")
    parser.add_argument("--eval-pkl", type=Path, required=True, help="Path to full_graph_split1_eval.pkl")
    parser.add_argument("--id-map", type=Path, default=Path("data/id_map_primekg_optimuskg.csv"))
    parser.add_argument("--diseases", type=Path, required=True)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--out-jsonl", type=Path, default=Path("results/preds/txgnn.jsonl"))
    parser.add_argument("--split-id", type=str, default="test_v1")
    args = parser.parse_args()

    dis_map, drg_map = load_id_map(args.id_map)
    diseases = [x.strip() for x in args.diseases.read_text(encoding="utf-8").splitlines() if x.strip()]
    pool = [x.strip() for x in args.pool.read_text(encoding="utf-8").splitlines() if x.strip()]

    with args.eval_pkl.open("rb") as fh:
        payload = pickle.load(fh)
    preds = payload["prediction"] if isinstance(payload, dict) and "prediction" in payload else payload

    summary = export_txgnn_predictions(
        predictions_by_prime_pair=preds,
        dis_map=dis_map,
        drg_map=drg_map,
        diseases=diseases,
        candidate_drugs=pool,
        out_jsonl=args.out_jsonl,
        split_id=args.split_id,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
