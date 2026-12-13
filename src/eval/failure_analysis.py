"""Extract top Tier 1 harm false positives for M13 clinical case-study review.

Reuses M5 split/pool rules (`src/eval/run.py`), M3 schema validation, and
`src/data/io.py` so Person A receives structured candidate failures from
`train_subgraph/` without manually querying Parquets or JSONLs.
"""

from __future__ import annotations

import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import polars as pl

from src.config import add_config_arg, get_config, load_config
from src.data.io import (
    add_data_dir_arg,
    extract_disease_areas,
    load_edges,
    load_nodes,
    load_sets,
    load_splits,
    split_pool,
)
from src.data.taxonomy import parse_properties
from src.eval.run import build_eval_sets, eligible_diseases
from src.eval.validate_predictions import load_validated_predictions

AREA_CURIES: dict[str, frozenset[str]] = {
    "neuro_psychiatry": frozenset({"EFO_0000618", "MONDO_0002025"}),
    "cardiology": frozenset({"EFO_0000319"}),
    "oncology": frozenset({"MONDO_0045024"}),
}

AREA_KEYWORDS: dict[str, tuple[str, ...]] = {
    "neuro_psychiatry": ("neuro", "psych", "nervous", "mental", "brain"),
    "cardiology": ("cardio", "heart", "vascular", "hypertens"),
    "oncology": ("oncol", "cancer", "neoplasm", "tumor", "tumour", "leukemia", "lymphoma"),
}

FAILURE_CSV_FIELDS: tuple[str, ...] = (
    "model",
    "disease_id",
    "disease_name",
    "priority_domain",
    "therapeutic_areas",
    "drug_id",
    "drug_name",
    "harm_tier",
    "score",
    "rank_in_disease",
    "n_scored_pool_drugs",
    "median_benefit_score",
    "score_minus_median_benefit",
    "black_box_warning",
    "has_been_withdrawn",
    "shared_target_mechanisms",
)


def classify_priority_domain(areas: Sequence[str]) -> str:
    """Map `therapeutic_areas` CURIEs or text labels into M13 spotlight domains or `other`."""
    area_set = {a.strip().upper() for a in areas}
    for domain, curies in AREA_CURIES.items():
        if area_set & curies:
            return domain
    joined = " ".join(a.lower() for a in areas)
    for domain, kws in AREA_KEYWORDS.items():
        if any(kw in joined for kw in kws):
            return domain
    return "other"


def _build_node_lookup(nodes_df: pl.DataFrame) -> tuple[dict[str, str], dict[str, tuple[bool, bool]]]:
    names: dict[str, str] = {}
    safety_flags: dict[str, tuple[bool, bool]] = {}
    for node_id, label, props_raw in nodes_df.select(["id", "label", "properties"]).iter_rows():
        nid = str(node_id)
        props = parse_properties(props_raw)
        names[nid] = str(props.get("name") or nid)
        if label == "DRG":
            safety_flags[nid] = (
                bool(props.get("black_box_warning")),
                bool(props.get("has_been_withdrawn")),
            )
    return names, safety_flags


def _build_gene_mechanisms(
    edges_df: pl.DataFrame,
    gene_names: Mapping[str, str],
) -> tuple[dict[str, set[str]], dict[str, dict[str, set[str]]]]:
    """Index `DIS-GEN` genes and `DRG-GEN` `(drug -> gene -> relations)` from `train_subgraph`."""
    dis_genes: dict[str, set[str]] = defaultdict(set)
    for src, dst in edges_df.filter(pl.col("label") == "DIS-GEN").select(["from", "to"]).iter_rows():
        dis_genes[str(src)].add(str(dst))

    drg_gene_rels: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    for src, dst, rel in (
        edges_df.filter(pl.col("label") == "DRG-GEN").select(["from", "to", "relation"]).iter_rows()
    ):
        g_name = gene_names.get(str(dst), str(dst))
        drg_gene_rels[str(src)][str(dst)].add(f"{g_name}:{rel}")

    return dict(dis_genes), {k: dict(v) for k, v in drg_gene_rels.items()}


def extract_tier1_failures(
    preds_df: pl.DataFrame,
    sets_df: pl.DataFrame,
    splits_df: pl.DataFrame,
    nodes_df: pl.DataFrame,
    train_edges_df: pl.DataFrame,
    *,
    split_name: str = "test",
    max_rank: int = 20,
    max_rows_per_model: int = 100,
    domains: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Extract highest-scoring Tier 1 harm false positives per model and eligible disease."""
    pool = split_pool(splits_df, split_name)
    benefit_by_dis, harm_by_dis = build_eval_sets(sets_df, pool, tier=1)
    elig = eligible_diseases(benefit_by_dis, harm_by_dis)
    if not elig:
        return []

    areas_by_dis = extract_disease_areas(nodes_df, elig)
    names, safety_flags = _build_node_lookup(nodes_df)
    dis_genes, drg_gene_rels = _build_gene_mechanisms(train_edges_df, names)
    allowed_domains = set(domains) if domains else None

    filtered_preds = preds_df.filter(
        pl.col("disease_id").is_in(list(elig)) & pl.col("drug_id").is_in(list(pool))
    )
    if filtered_preds.height == 0:
        return []

    rows_out: list[dict[str, Any]] = []
    model_names = sorted(filtered_preds["model_name"].cast(pl.String).unique().to_list())

    for model_name in model_names:
        m_df = filtered_preds.filter(pl.col("model_name") == model_name)
        by_dis: dict[str, list[tuple[str, float]]] = defaultdict(list)
        for dis_id, drg_id, score in m_df.select(["disease_id", "drug_id", "score"]).iter_rows():
            by_dis[str(dis_id)].append((str(drg_id), float(score)))

        model_rows: list[dict[str, Any]] = []
        for dis_id, pairs in by_dis.items():
            dis_areas = areas_by_dis.get(dis_id, [])
            domain = classify_priority_domain(dis_areas)
            if allowed_domains is not None and domain not in allowed_domains:
                continue

            ranked = sorted(pairs, key=lambda x: (-x[1], x[0]))
            score_map = dict(ranked)
            b_scores = [score_map[d] for d in benefit_by_dis.get(dis_id, set()) if d in score_map]
            med_b = statistics.median(b_scores) if b_scores else None
            dis_harm = harm_by_dis.get(dis_id, set())
            shared_dis_g = dis_genes.get(dis_id, set())

            for rank_idx, (drg_id, score) in enumerate(ranked, start=1):
                if drg_id not in dis_harm or rank_idx > max_rank:
                    continue
                margin = (score - med_b) if med_b is not None else None
                drg_g = drg_gene_rels.get(drg_id, {})
                shared_g = sorted(shared_dis_g & set(drg_g.keys()))
                mech_parts: list[str] = []
                for gid in shared_g:
                    mech_parts.extend(sorted(drg_g[gid]))
                bbw, withdrawn = safety_flags.get(drg_id, (False, False))

                model_rows.append(
                    {
                        "model": model_name,
                        "disease_id": dis_id,
                        "disease_name": names.get(dis_id, dis_id),
                        "priority_domain": domain,
                        "therapeutic_areas": "; ".join(dis_areas),
                        "drug_id": drg_id,
                        "drug_name": names.get(drg_id, drg_id),
                        "harm_tier": 1,
                        "score": round(score, 6),
                        "rank_in_disease": rank_idx,
                        "n_scored_pool_drugs": len(ranked),
                        "median_benefit_score": round(med_b, 6) if med_b is not None else "",
                        "score_minus_median_benefit": round(margin, 6) if margin is not None else "",
                        "black_box_warning": bbw,
                        "has_been_withdrawn": withdrawn,
                        "shared_target_mechanisms": "; ".join(mech_parts),
                    }
                )

        model_rows.sort(
            key=lambda r: (
                0 if r["priority_domain"] != "other" else 1,
                r["rank_in_disease"],
                -(r["score_minus_median_benefit"] if isinstance(r["score_minus_median_benefit"], float) else float("-inf")),
                r["disease_id"],
                r["drug_id"],
            )
        )
        rows_out.extend(model_rows[:max_rows_per_model])

    return rows_out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Extract top Tier 1 false positives for M13 clinical case studies.")
    add_config_arg(parser)
    add_data_dir_arg(parser)
    parser.add_argument("--predictions", type=Path, nargs="+", required=True, help="Validated prediction JSONL files.")
    parser.add_argument("--sets", type=Path, default=None)
    parser.add_argument("--splits", type=Path, default=None)
    parser.add_argument("--train-subgraph", type=Path, default=None)
    parser.add_argument("--split", choices=["train", "cal", "test"], default=None)
    parser.add_argument("--max-rank", type=int, default=None, help="Extract Tier 1 harm drugs ranked <= max-rank.")
    parser.add_argument("--max-rows-per-model", type=int, default=None)
    parser.add_argument("--domains", nargs="+", default=None, help="Optional domain filter (e.g. neuro_psychiatry cardiology oncology).")
    parser.add_argument("--out-csv", type=Path, default=None)
    args = parser.parse_args(argv)

    app_cfg = load_config(args.config) if args.config else get_config()
    ec = app_cfg.eval
    split_name = args.split or ec.split
    max_rank = args.max_rank if args.max_rank is not None else ec.failure_max_rank
    max_rows = args.max_rows_per_model if args.max_rows_per_model is not None else ec.failure_max_rows_per_model
    out_csv = args.out_csv or (app_cfg.paths.results_dir / "failure_examples.csv")

    sets_df = load_sets(args.sets, data_dir=args.data_dir, config=app_cfg)
    splits_df = load_splits(args.splits, data_dir=args.data_dir, config=app_cfg)
    nodes_path = (args.train_subgraph / "nodes.parquet") if args.train_subgraph is not None else None
    edges_path = (args.train_subgraph / "edges.parquet") if args.train_subgraph is not None else None
    nodes_df = load_nodes(nodes_path, data_dir=args.data_dir, config=app_cfg, train=True)
    train_edges_df = load_edges(
        edges_path,
        data_dir=args.data_dir,
        config=app_cfg,
        train=True,
        edge_labels=("DIS-GEN", "DRG-GEN"),
    )

    preds_df = load_validated_predictions(args.predictions)
    rows = extract_tier1_failures(
        preds_df,
        sets_df,
        splits_df,
        nodes_df,
        train_edges_df,
        split_name=split_name,
        max_rank=max_rank,
        max_rows_per_model=max_rows,
        domains=args.domains,
    )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(FAILURE_CSV_FIELDS))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} Tier 1 failure rows to {out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
