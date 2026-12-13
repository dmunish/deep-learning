"""Build PrimeKG <-> OptimusKG v3.2 ID mapping table (M9 Step 1 & 2).

Uses `data/raw/txgnn/name_mapping.pkl` and `data/raw/optimuskg_v3_2/` to produce
`data/id_map_primekg_optimuskg.csv` with explicit `match_type` (`exact_id`, `name`,
`synonym`) and `results/id_map_coverage.json`.
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
from pathlib import Path
from typing import Any

import polars as pl

from src.data.taxonomy import normalize_name, parse_properties
from src.models.txgnn.check_feasibility import (
    expand_primekg_disease_id,
    extract_drugbank_ids_from_props,
    extract_mondo_ids_from_props,
)


def build_primekg_optimuskg_map(
    name_mapping: dict[str, dict[Any, str]],
    dis_df: pl.DataFrame,
    drg_df: pl.DataFrame,
    drg_dis_df: pl.DataFrame | None = None,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Build deterministic 1-to-1 PrimeKG <-> OptimusKG mapping rows and coverage summary."""
    id2name_drug: dict[str, str] = name_mapping["id2name_drug"]
    id2name_disease: dict[str, str] = name_mapping["id2name_disease"]

    prime_drug_by_id = {str(k).upper(): (str(k), str(v)) for k, v in id2name_drug.items()}
    prime_drug_by_name: dict[str, tuple[str, str]] = {}
    for k, v in id2name_drug.items():
        nn = normalize_name(v)
        if nn and nn not in prime_drug_by_name:
            prime_drug_by_name[nn] = (str(k), str(v))

    prime_dis_by_mondo: dict[str, tuple[str, str]] = {}
    prime_dis_by_name: dict[str, tuple[str, str]] = {}
    for raw_id, name in id2name_disease.items():
        sid = str(raw_id)
        sname = str(name)
        for mondo in expand_primekg_disease_id(sid):
            if mondo not in prime_dis_by_mondo:
                prime_dis_by_mondo[mondo] = (sid, sname)
        nn = normalize_name(sname)
        if nn and nn not in prime_dis_by_name:
            prime_dis_by_name[nn] = (sid, sname)

    rows: list[dict[str, str]] = []
    drg_stats = {"total": drg_df.height, "exact_id": 0, "name": 0, "synonym": 0}

    if isinstance(drg_df.schema["properties"], pl.Struct):
        drg_iter_df = drg_df.select(
            [
                "id",
                pl.col("properties").struct.field("name").alias("name"),
                pl.col("properties").struct.field("synonyms").alias("synonyms"),
                pl.col("properties").struct.field("trade_names").alias("trade_names"),
                pl.col("properties").struct.field("accession_numbers").alias("accession_numbers"),
                pl.col("properties").struct.field("source_ids").alias("source_ids"),
            ]
        )
        drg_iter = (
            (
                str(r[0]),
                {
                    "name": r[1],
                    "synonyms": r[2],
                    "trade_names": r[3],
                    "accession_numbers": r[4],
                    "source_ids": r[5],
                },
            )
            for r in drg_iter_df.iter_rows()
        )
    else:
        drg_iter = ((str(r[0]), parse_properties(r[1])) for r in drg_df.select(["id", "properties"]).iter_rows())

    for opt_id, props in drg_iter:
        opt_name = str(props.get("name") or "")
        matched_prime: tuple[str, str] | None = None
        match_type = ""

        for db_id in sorted(extract_drugbank_ids_from_props(opt_id, props)):
            if db_id in prime_drug_by_id:
                matched_prime = prime_drug_by_id[db_id]
                match_type = "exact_id"
                break

        if matched_prime is None:
            nn = normalize_name(opt_name)
            if nn in prime_drug_by_name:
                matched_prime = prime_drug_by_name[nn]
                match_type = "name"

        if matched_prime is None:
            for field in ("synonyms", "trade_names"):
                vals = props.get(field)
                if isinstance(vals, list):
                    for syn in vals:
                        nn = normalize_name(syn if isinstance(syn, str) else "")
                        if nn in prime_drug_by_name:
                            matched_prime = prime_drug_by_name[nn]
                            match_type = "synonym"
                            break
                if matched_prime is not None:
                    break

        if matched_prime is not None:
            drg_stats[match_type] += 1
            rows.append(
                {
                    "entity_type": "drug",
                    "optimuskg_id": opt_id,
                    "optimuskg_name": opt_name,
                    "primekg_id": matched_prime[0],
                    "primekg_name": matched_prime[1],
                    "match_type": match_type,
                }
            )

    eligible_396: set[str] = set()
    if drg_dis_df is not None:
        ind = set(drg_dis_df.filter(pl.col("relation") == "INDICATION")["to"].to_list())
        con = set(drg_dis_df.filter(pl.col("relation") == "CONTRAINDICATION")["to"].to_list())
        eligible_396 = ind & con

    dis_stats = {
        "total": dis_df.height,
        "exact_id": 0,
        "name": 0,
        "synonym": 0,
        "eligible_396_total": len(eligible_396),
        "eligible_396_matched": 0,
    }

    for row in dis_df.select(["id", "properties"]).iter_rows():
        opt_id = str(row[0])
        props = parse_properties(row[1])
        opt_name = str(props.get("name") or "")
        matched_prime = None
        match_type = ""

        for mondo in sorted(extract_mondo_ids_from_props(opt_id, props)):
            if mondo in prime_dis_by_mondo:
                matched_prime = prime_dis_by_mondo[mondo]
                match_type = "exact_id"
                break

        if matched_prime is None:
            nn = normalize_name(opt_name)
            if nn in prime_dis_by_name:
                matched_prime = prime_dis_by_name[nn]
                match_type = "name"

        if matched_prime is None:
            for field in ("exact_synonyms", "concept_names"):
                vals = props.get(field)
                if isinstance(vals, list):
                    for syn in vals:
                        nn = normalize_name(syn if isinstance(syn, str) else "")
                        if nn in prime_dis_by_name:
                            matched_prime = prime_dis_by_name[nn]
                            match_type = "synonym"
                            break
                if matched_prime is not None:
                    break

        if matched_prime is not None:
            dis_stats[match_type] += 1
            if opt_id in eligible_396:
                dis_stats["eligible_396_matched"] += 1
            rows.append(
                {
                    "entity_type": "disease",
                    "optimuskg_id": opt_id,
                    "optimuskg_name": opt_name,
                    "primekg_id": matched_prime[0],
                    "primekg_name": matched_prime[1],
                    "match_type": match_type,
                }
            )

    summary = {
        "drugs": drg_stats,
        "diseases": dis_stats,
        "total_mapped_rows": len(rows),
    }
    return rows, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build PrimeKG<->OptimusKG mapping CSV (M9).")
    parser.add_argument("--name-mapping", type=Path, default=Path("data/raw/txgnn/name_mapping.pkl"))
    parser.add_argument("--optimus-dir", type=Path, default=Path("data/raw/optimuskg_v3_2"))
    parser.add_argument("--out-csv", type=Path, default=Path("data/id_map_primekg_optimuskg.csv"))
    parser.add_argument("--out-json", type=Path, default=Path("results/id_map_coverage.json"))
    args = parser.parse_args()

    name_mapping = pickle.loads(args.name_mapping.read_bytes())
    dis_df = pl.read_parquet(args.optimus_dir / "nodes/disease.parquet")
    drg_df = pl.read_parquet(args.optimus_dir / "nodes/drug.parquet")
    drg_dis_path = args.optimus_dir / "edges/drug_disease.parquet"
    drg_dis_df = pl.read_parquet(drg_dis_path) if drg_dis_path.exists() else None

    rows, summary = build_primekg_optimuskg_map(name_mapping, dis_df, drg_df, drg_dis_df)

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["entity_type", "optimuskg_id", "optimuskg_name", "primekg_id", "primekg_name", "match_type"],
        )
        writer.writeheader()
        writer.writerows(rows)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
