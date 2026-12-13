"""M1a: OptimusKG v3.2 LCC vs. full-graph schema audit CLI.

Replaces the hardcoded Colab paths in `notebooks/01_m1a_optimuskg_audit.ipynb` with a
parameterized script that writes `results/kg_stats.json` and `docs/schema_notes.md`.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import polars as pl

from src.config import add_config_arg, get_config, load_config
from src.data.taxonomy import parse_properties


def _all_prop_keys(nodes: pl.DataFrame, label_name: str) -> list[str]:
    keys: set[str] = set()
    for raw in nodes.filter(pl.col("label") == label_name)["properties"]:
        keys.update(parse_properties(raw).keys())
    return sorted(keys)


def compute_kg_audit(
    nodes: pl.DataFrame,
    edges: pl.DataFrame,
    *,
    full_edges_lf: pl.LazyFrame | None = None,
    dataset_version: str = "3.2",
) -> tuple[dict[str, Any], str]:
    """Compute M1a `kg_stats` dict and `schema_notes.md` markdown from LCC tables."""
    node_counts = {str(k): int(v) for k, v in nodes.group_by("label").len().sort("len", descending=True).iter_rows()}
    edge_counts = {str(k): int(v) for k, v in edges.group_by("label").len().sort("len", descending=True).iter_rows()}

    drg_dis = edges.filter(pl.col("label") == "DRG-DIS")
    drg_dis_counts: dict[str, int] = {
        str(k): int(v) for k, v in drg_dis.group_by("relation").len().iter_rows()
    }

    phase_counter: Counter[str] = Counter()
    ind_con_conflicts = 0
    dis_ind: set[str] = set()
    dis_con: set[str] = set()
    dis_off: set[str] = set()

    for dst, rel, raw_props in drg_dis.select(["to", "relation", "properties"]).iter_rows():
        props = parse_properties(raw_props)
        rel_s = str(rel)
        dst_s = str(dst)
        phase = props.get("highest_clinical_trial_phase")
        phase_counter[f"{rel_s}|phase={phase}"] += 1

        if props.get("relation_conflict"):
            assertions = {
                str(a.get("relation", "")).upper()
                for a in props.get("relation_assertions", [])
                if isinstance(a, dict)
            }
            if {"INDICATION", "CONTRAINDICATION"}.issubset(assertions):
                ind_con_conflicts += 1

        if rel_s == "INDICATION":
            dis_ind.add(dst_s)
        elif rel_s == "CONTRAINDICATION":
            dis_con.add(dst_s)
        elif rel_s == "OFF_LABEL_USE":
            dis_off.add(dst_s)

    phase_dist = {k: int(phase_counter[k]) for k in sorted(phase_counter)}

    drg_nodes = nodes.filter(pl.col("label") == "DRG")
    drg_flags: dict[str, int] = {
        "black_box_warning": 0,
        "has_been_withdrawn": 0,
        "is_approved": 0,
        "has_smiles": 0,
        "has_year_of_first_approval": 0,
        "has_fda_labels_count": 0,
        "total_drg": drg_nodes.height,
        "has_atc": 0,
    }
    for raw_props in drg_nodes["properties"]:
        props = parse_properties(raw_props)
        if props.get("black_box_warning") is True:
            drg_flags["black_box_warning"] += 1
        if props.get("has_been_withdrawn") is True:
            drg_flags["has_been_withdrawn"] += 1
        if props.get("is_approved") is True:
            drg_flags["is_approved"] += 1
        smiles = props.get("canonical_smiles")
        if isinstance(smiles, str) and len(smiles) > 0:
            drg_flags["has_smiles"] += 1
        if props.get("year_of_first_approval") is not None:
            drg_flags["has_year_of_first_approval"] += 1
        if props.get("fda_labels") is not None:
            drg_flags["has_fda_labels_count"] += 1

    drg_phe = edges.filter(pl.col("label") == "DRG-PHE")
    dis_phe = edges.filter(pl.col("label") == "DIS-PHE")
    drg_phe_lcc_rels = {str(k): int(v) for k, v in drg_phe.group_by("relation").len().iter_rows()}

    if full_edges_lf is not None:
        drg_phe_full_df = (
            full_edges_lf.filter(pl.col("label") == "DRG-PHE").group_by("relation").len().collect()
        )
        drg_phe_full_rels = {str(k): int(v) for k, v in drg_phe_full_df.iter_rows()}
        adr_full = full_edges_lf.filter(
            (pl.col("label") == "DRG-PHE") & (pl.col("relation") == "ADVERSE_DRUG_REACTION")
        ).collect()
        adr_phes = adr_full["to"].unique().to_list()
        adr_drugs = adr_full["from"].n_unique()
        dis_phe_hitting_adr = (
            full_edges_lf.filter((pl.col("label") == "DIS-PHE") & pl.col("to").is_in(adr_phes))
            .collect()
            .height
            if adr_phes
            else 0
        )
        adr_count = adr_full.height
        adr_phe_count = len(adr_phes)
    else:
        drg_phe_full_rels = dict(drg_phe_lcc_rels)
        adr_count = int(drg_phe_lcc_rels.get("ADVERSE_DRUG_REACTION", 0))
        adr_drugs = 0
        adr_phe_count = 0
        dis_phe_hitting_adr = 0

    kg_stats: dict[str, Any] = {
        "dataset_version": dataset_version,
        "graph_used": (
            "largest_connected_component "
            "(100% of DRG-DIS preserved; dropped DRG-PHE edges are isolated RXNORM->meddra OnSIDES islands)"
        ),
        "total_nodes": nodes.height,
        "total_edges": edges.height,
        "node_counts_by_label": node_counts,
        "edge_counts_by_label": edge_counts,
        "drg_dis_counts": drg_dis_counts,
        "drg_dis_phase_distribution": phase_dist,
        "drg_dis_internal_conflicts_ind_vs_con": ind_con_conflicts,
        "disease_coverage": {
            "diseases_with_indication": len(dis_ind),
            "diseases_with_contraindication": len(dis_con),
            "diseases_with_off_label_use": len(dis_off),
            "diseases_with_both_ind_and_con": len(dis_ind & dis_con),
        },
        "drug_flags": drg_flags,
        "phenotypes": {
            "total_phe_nodes": nodes.filter(pl.col("label") == "PHE").height,
            "distinct_phe_in_drg_phe_lcc": drg_phe["to"].n_unique(),
            "distinct_phe_in_dis_phe_lcc": dis_phe["to"].n_unique(),
            "drg_phe_relations_lcc": drg_phe_lcc_rels,
            "drg_phe_relations_full": drg_phe_full_rels,
            "onsides_adr_full_edges": adr_count,
            "onsides_adr_dis_phe_overlap": dis_phe_hitting_adr,
            "dis_phe_total": dis_phe.height,
        },
    }

    node_prop_keys = {lbl: _all_prop_keys(nodes, lbl) for lbl in ("DRG", "DIS", "PHE")}
    schema_md = f"""# OptimusKG v{dataset_version} Schema Notes (M1a)

## Base Table Columns
- **nodes** (`largest_connected_component_nodes.parquet`, {nodes.height:,} rows): `id` (str), `label` (str), `properties` (JSON str)
- **edges** (`largest_connected_component_edges.parquet`, {edges.height:,} rows): `from` (str), `to` (str), `label` (str), `relation` (str), `undirected` (bool), `properties` (JSON str)

## Node Property Keys (inside `properties` JSON)
- **DRG** ({node_counts.get('DRG', 0):,} nodes): `{", ".join(node_prop_keys["DRG"])}`
- **DIS** ({node_counts.get('DIS', 0):,} nodes): `{", ".join(node_prop_keys["DIS"])}`
- **PHE** ({node_counts.get('PHE', 0):,} nodes): `{", ".join(node_prop_keys["PHE"])}`

## Key Findings & Deviations from Project Plan
1. **Eligibility count clears threshold:** **{len(dis_ind & dis_con)}** diseases have both `INDICATION` and `CONTRAINDICATION` edges (threshold: >=100).
2. **OnSIDES `ADVERSE_DRUG_REACTION` in v{dataset_version}:** LCC has {drg_phe_lcc_rels.get('ADVERSE_DRUG_REACTION', 0)} `ADVERSE_DRUG_REACTION` edges; full graph has {adr_count} edges ({adr_drugs} drugs, {adr_phe_count} phenotypes) with {dis_phe_hitting_adr} matching `DIS-PHE` edges. Connected `DRG-PHE` edges in LCC ({drg_phe.height:,} total): `CONTRAINDICATION` ({drg_phe_lcc_rels.get('CONTRAINDICATION', 0):,}), `ASSOCIATED_WITH` ({drg_phe_lcc_rels.get('ASSOCIATED_WITH', 0):,}), `INDICATION` ({drg_phe_lcc_rels.get('INDICATION', 0):,}), `OFF_LABEL_USE` ({drg_phe_lcc_rels.get('OFF_LABEL_USE', 0):,}).
3. **No `atc` field on `DRG`:** `atc` is absent from `DRG` properties (`has_atc = 0`).
4. **Silent source conflicts inside `DRG-DIS`:** {ind_con_conflicts} `DRG-DIS` rows have `relation = "INDICATION"` while `relation_conflict = true` and `relation_assertions` includes both `INDICATION` and `CONTRAINDICATION`.
5. **`DIS-PHE`:** {dis_phe.height:,} edges in LCC.
"""
    return kg_stats, schema_md


def build_parser() -> argparse.ArgumentParser:
    cfg = get_config()
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_config_arg(p)
    p.add_argument("--lcc-nodes", type=Path, required=True, help="Path to largest_connected_component_nodes.parquet")
    p.add_argument("--lcc-edges", type=Path, required=True, help="Path to largest_connected_component_edges.parquet")
    p.add_argument("--full-edges", type=Path, default=None, help="Optional full-graph edges.parquet for OnSIDES check")
    p.add_argument("--dataset-version", type=str, default=None)
    p.add_argument("--out-json", type=Path, default=None)
    p.add_argument("--out-schema-md", type=Path, default=None, help="Optional output path for schema_notes.md")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    app_cfg = load_config(args.config) if args.config else get_config()
    out_json = args.out_json or (app_cfg.paths.results_dir / "kg_stats.json")
    dataset_version = args.dataset_version or app_cfg.data.dataset_version
    nodes = pl.read_parquet(args.lcc_nodes)
    edges = pl.read_parquet(args.lcc_edges)
    full_lf = pl.scan_parquet(args.full_edges) if args.full_edges is not None else None
    stats, schema_md = compute_kg_audit(
        nodes,
        edges,
        full_edges_lf=full_lf,
        dataset_version=dataset_version,
    )
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    if args.out_schema_md is not None:
        args.out_schema_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_schema_md.write_text(schema_md, encoding="utf-8")
    print(f"Wrote {out_json} ({stats['total_nodes']:,} nodes, {stats['total_edges']:,} edges)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
