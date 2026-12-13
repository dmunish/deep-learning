"""DEC-010 DRG-DRG relation inventory and split-bridge leakage inspector (M7 / M8).

Inspects `DRG-DRG` edges (1,344,922 edges, ~47% of the M4a subgraph) to:
1. Count edges per `relation` type and extract sample `sources` / `interaction_description`.
2. When `splits_v1.parquet` is supplied, report how many `DRG-DRG` edges bridge
   `train-train`, `train-heldout`, and `heldout-heldout` (`cal`/`test`) per relation.
3. Flag indication-like similarity relations that must be dropped before M8 training.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import polars as pl

from src.config import add_config_arg, get_config, load_config
from src.data.io import add_data_dir_arg, load_edges, load_splits, parse_properties, resolve_data_paths

INDICATION_LIKE_KEYWORDS: tuple[str, ...] = (
    "INDICATION",
    "THERAPEUT",
    "TREAT",
    "SIMILAR",
    "REPURPOS",
)


def _is_flagged_relation(relation: str, descriptions: list[str]) -> bool:
    rel_u = relation.upper()
    if any(kw in rel_u for kw in INDICATION_LIKE_KEYWORDS):
        return True
    for desc in descriptions:
        desc_u = desc.upper()
        if "INDICATION" in desc_u or "SAME DISEASE" in desc_u:
            return True
    return False


def inventory_drg_drg(
    edges_df: pl.DataFrame,
    splits_df: pl.DataFrame | None = None,
    *,
    max_samples_per_rel: int = 3,
) -> dict[str, Any]:
    """Inventory `DRG-DRG` relation types, metadata samples, and optional split bridges."""
    drg_drg = edges_df.filter(pl.col("label") == "DRG-DRG")
    total_edges = drg_drg.height
    has_props = "properties" in drg_drg.columns

    rel_counts: dict[str, int] = defaultdict(int)
    rel_sources: dict[str, set[str]] = defaultdict(set)
    rel_descriptions: dict[str, list[str]] = defaultdict(list)

    split_by_drug: dict[str, str] = {}
    if splits_df is not None:
        for d_id, sp in splits_df.select(["drug_id", "split"]).iter_rows():
            split_by_drug[str(d_id)] = "heldout" if str(sp) in ("cal", "test") else "train"

    bridge_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    cols = ["from", "to", "relation"] + (["properties"] if has_props else [])
    for row in drg_drg.select(cols).iter_rows():
        src, dst, rel = str(row[0]), str(row[1]), str(row[2])
        rel_counts[rel] += 1

        if has_props:
            props = parse_properties(row[3])
            srcs = props.get("sources")
            if isinstance(srcs, list):
                rel_sources[rel].update(str(s) for s in srcs[:5])
            elif isinstance(srcs, dict):
                for vals in srcs.values():
                    if isinstance(vals, list):
                        rel_sources[rel].update(str(s) for s in vals[:5])
            desc = props.get("interaction_description")
            if desc and len(rel_descriptions[rel]) < max_samples_per_rel:
                desc_str = str(desc).strip()
                if desc_str and desc_str not in rel_descriptions[rel]:
                    rel_descriptions[rel].append(desc_str)

        if split_by_drug:
            s1 = split_by_drug.get(src, "other")
            s2 = split_by_drug.get(dst, "other")
            pair_bucket = "-".join(sorted((s1, s2)))
            bridge_counts[rel][pair_bucket] += 1

    relations_summary: dict[str, dict[str, Any]] = {}
    flagged_relations: list[str] = []
    for rel, cnt in sorted(rel_counts.items(), key=lambda kv: kv[1], reverse=True):
        flagged = _is_flagged_relation(rel, rel_descriptions[rel])
        if flagged:
            flagged_relations.append(rel)
        entry: dict[str, Any] = {
            "count": cnt,
            "share_pct": round((100.0 * cnt / total_edges), 2) if total_edges > 0 else 0.0,
            "sample_sources": sorted(rel_sources[rel]),
            "sample_descriptions": rel_descriptions[rel],
            "flagged_indication_like": flagged,
        }
        if split_by_drug:
            entry["split_bridges"] = dict(sorted(bridge_counts[rel].items()))
        relations_summary[rel] = entry

    return {
        "total_edges_scanned": edges_df.height,
        "total_drg_drg_edges": total_edges,
        "drg_drg_share_of_graph_pct": round((100.0 * total_edges / edges_df.height), 2)
        if edges_df.height > 0
        else 0.0,
        "n_distinct_relations": len(rel_counts),
        "flagged_indication_like_relations": flagged_relations,
        "relations": relations_summary,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inventory DRG-DRG relation types and split bridges (DEC-010).")
    add_config_arg(parser)
    add_data_dir_arg(parser)
    parser.add_argument("--edges", type=Path, default=None, help="Path to subgraph/train_subgraph edges.parquet")
    parser.add_argument("--splits", type=Path, default=None, help="Optional data/splits_v1.parquet")
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args(argv)

    app_cfg = load_config(args.config) if args.config else get_config()
    out_json = args.out_json or (app_cfg.paths.results_dir / "drg_drg_inventory.json")

    edges_path = args.edges or resolve_data_paths(args.data_dir, config=app_cfg).subgraph_edges
    edges_df = load_edges(edges_path, config=app_cfg, columns=["from", "to", "label", "relation", "properties"])
    splits_df = load_splits(args.splits, config=app_cfg) if args.splits is not None else None
    report = inventory_drg_drg(edges_df, splits_df)

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
