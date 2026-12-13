"""M4a: extract the drug-centric subgraph from OptimusKG v3.2 LCC Parquets.

Replaces the hardcoded Colab paths in `notebooks/02_m4_subgraph_and_sets.ipynb` with a
parameterized CLI that writes `data/drug_centric_subgraph/{nodes,edges}.parquet`
and `results/subgraph_stats.json`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import polars as pl

from src.config import add_config_arg, get_config, load_config

DEFAULT_BASE_LABELS: tuple[str, ...] = get_config().data.subgraph.base_labels


def build_drug_centric_subgraph(
    nodes: pl.DataFrame,
    edges: pl.DataFrame,
    *,
    dis_gen_cutoff: float = 0.30,
    base_labels: Sequence[str] = DEFAULT_BASE_LABELS,
) -> tuple[pl.DataFrame, pl.DataFrame, dict[str, Any]]:
    """Filter LCC edges to the drug-centric subgraph and semi-join active nodes."""
    base_edges = edges.filter(pl.col("label").is_in(list(base_labels)))
    top_dis_gen = edges.filter(
        (pl.col("label") == "DIS-GEN")
        & (
            pl.col("properties")
            .str.json_path_match("$.evidence_score")
            .cast(pl.Float64)
            >= dis_gen_cutoff
        )
    )
    sub_edges = pl.concat([base_edges, top_dis_gen])

    active_ids = pl.concat(
        [
            sub_edges.select(pl.col("from").alias("id")),
            sub_edges.select(pl.col("to").alias("id")),
        ]
    ).unique()
    sub_nodes = nodes.join(active_ids, on="id", how="semi")

    edge_counts = {
        str(k): int(v)
        for k, v in sub_edges.group_by("label").len().sort("len", descending=True).iter_rows()
    }
    node_counts = {
        str(k): int(v)
        for k, v in sub_nodes.group_by("label").len().sort("len", descending=True).iter_rows()
    }

    stats: dict[str, Any] = {
        "source_graph": "OptimusKG v3.2 LCC",
        "dis_gen_cutoff": {
            "field": "evidence_score",
            "operator": ">=",
            "value": dis_gen_cutoff,
        },
        "total_nodes": sub_nodes.height,
        "total_edges": sub_edges.height,
        "node_counts_by_label": node_counts,
        "edge_counts_by_label": edge_counts,
    }
    return sub_nodes, sub_edges, stats


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_config_arg(p)
    p.add_argument("--lcc-nodes", type=Path, required=True, help="Path to largest_connected_component_nodes.parquet")
    p.add_argument("--lcc-edges", type=Path, required=True, help="Path to largest_connected_component_edges.parquet")
    p.add_argument("--dis-gen-cutoff", type=float, default=None, help="Minimum DIS-GEN evidence_score (DEC-002)")
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--stats-json", type=Path, default=None)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    app_cfg = load_config(args.config) if args.config else get_config()
    sg_cfg = app_cfg.data.subgraph
    cutoff = args.dis_gen_cutoff if args.dis_gen_cutoff is not None else sg_cfg.dis_gen_cutoff
    out_dir = args.out_dir or (app_cfg.paths.data_dir / "drug_centric_subgraph")
    stats_json = args.stats_json or (app_cfg.paths.results_dir / "subgraph_stats.json")

    nodes = pl.read_parquet(args.lcc_nodes)
    edges = pl.read_parquet(args.lcc_edges)
    sub_nodes, sub_edges, stats = build_drug_centric_subgraph(
        nodes,
        edges,
        dis_gen_cutoff=cutoff,
        base_labels=sg_cfg.base_labels,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    stats_json.parent.mkdir(parents=True, exist_ok=True)
    sub_nodes.write_parquet(out_dir / "nodes.parquet")
    sub_edges.write_parquet(out_dir / "edges.parquet")
    stats_json.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(f"Saved subgraph -> nodes: {sub_nodes.height:,}, edges: {sub_edges.height:,} ({out_dir})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
