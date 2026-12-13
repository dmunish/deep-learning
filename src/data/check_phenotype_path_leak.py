"""M10 ``KG-Signed`` leakage check: do drug-phenotype-disease paths restate the ``DRG-DIS`` label?

``DRG-PHE:CONTRAINDICATION`` is kept for held-out drugs (``DEC-013``), and the LLM serializer prints a
path ``drug --[CONTRAINDICATION]--> phenotype <--[PHENOTYPE_PRESENT]-- disease`` whenever the drug has a
phenotype contraindication that is also a phenotype of the queried disease. When the phenotype *is* the
disease (same name), the path is the Tier 1 label itself, recorded a second time.

This script counts, for every ``(disease, drug)`` pair of a split, whether such a path exists, and splits
the result by label (benefit / Tier 1 / Tier 2 / Tier 3). A large gap between benefit and Tier 1 means the
path is label information, not neutral context. It uses the same join as ``serialize.py``
(``_collect_paths``, path type 2) so the numbers describe what the model can actually be shown.

``DEC-015`` makes ``serialize.py`` drop the exact-name paths (``mask_exact_name_phenotype``, on by
default). ``path_after_mask`` counts the pairs that still have a path once those are dropped, so the
remaining related-phenotype signal is reported next to the raw one.

Example::

    python -m src.data.check_phenotype_path_leak --train-subgraph data/train_subgraph \\
        --sets data/harm_benefit_sets.parquet --splits data/splits_v1.parquet \\
        --matched-pairs data/matched_pairs_v1.parquet \\
        --out-json results/phenotype_path_leak.json --out-parquet data/phenotype_path_flags_v1.parquet
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import polars as pl

from src.config import add_config_arg, get_config, load_config
from src.data.io import add_data_dir_arg, load_edges, load_nodes, load_sets, load_splits, resolve_data_paths, split_pool
from src.data.taxonomy import normalize_name

DEFAULT_RELATION = get_config().data.phenotype_leak.relation


def node_names(nodes_df: pl.DataFrame) -> dict[str, str]:
    rows = nodes_df.select("id", pl.col("properties").str.json_path_match("$.name").alias("name"))
    return {str(i): normalize_name(n) for i, n in rows.iter_rows()}


def phenotype_path_flags(
    pairs_df: pl.DataFrame,
    edges_df: pl.DataFrame,
    nodes_df: pl.DataFrame,
    *,
    relation: str = DEFAULT_RELATION,
) -> pl.DataFrame:
    """Add ``has_path`` / ``exact_name`` to ``pairs_df`` (``disease_id``, ``drug_id``, ...).

    ``has_path``: the drug has a ``DRG-PHE:<relation>`` edge to a phenotype that the disease has through
    ``DIS-PHE``. ``exact_name``: at least one such phenotype has the same normalized name as the disease.
    ``path_after_mask``: a path is left once the exact-name ones are dropped (``DEC-015``).
    """
    names = node_names(nodes_df)
    dp = edges_df.filter((pl.col("label") == "DRG-PHE") & (pl.col("relation") == relation)).select(
        pl.col("from").alias("drug_id"), pl.col("to").alias("phe")
    )
    ds = edges_df.filter(pl.col("label") == "DIS-PHE").select(pl.col("from").alias("disease_id"), pl.col("to").alias("phe"))
    keys = pairs_df.select("disease_id", "drug_id").unique()
    hits = keys.join(dp, on="drug_id").join(ds, on=["disease_id", "phe"]).with_columns(
        pl.struct("disease_id", "phe")
        .map_elements(
            lambda r: names.get(r["disease_id"], "") != "" and names.get(r["disease_id"]) == names.get(r["phe"]),
            return_dtype=pl.Boolean,
        )
        .alias("same_name")
    )
    per_pair = hits.group_by("disease_id", "drug_id").agg(
        pl.len().alias("n_paths"),
        pl.col("same_name").any().alias("exact_name"),
        pl.col("same_name").sum().alias("n_exact_paths"),
    )
    out = pairs_df.join(per_pair, on=["disease_id", "drug_id"], how="left").with_columns(
        pl.col("n_paths").fill_null(0), pl.col("exact_name").fill_null(False), pl.col("n_exact_paths").fill_null(0)
    )
    return out.with_columns(
        (pl.col("n_paths") > 0).alias("has_path"),
        (pl.col("n_paths") > pl.col("n_exact_paths")).alias("path_after_mask"),
    )


def group_stats(flagged: pl.DataFrame, group_col: str) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for key, g in flagged.group_by(group_col, maintain_order=True):
        n = g.height
        with_path = int(g["has_path"].sum())
        exact = int(g["exact_name"].sum())
        after_mask = int(g["path_after_mask"].sum())
        out[str(key[0])] = {
            "n_pairs": n,
            "with_path": with_path,
            "frac_with_path": (with_path / n) if n else None,
            "with_exact_name_path": exact,
            "frac_exact_name": (exact / n) if n else None,
            "with_path_after_mask": after_mask,
            "frac_path_after_mask": (after_mask / n) if n else None,
        }
    return out


def split_pairs(sets_df: pl.DataFrame, splits_df: pl.DataFrame, split: str) -> pl.DataFrame:
    pool = sorted(split_pool(splits_df, split))
    s = sets_df.filter(pl.col("drug_id").is_in(pool))
    return s.with_columns(
        pl.when(pl.col("label") == "benefit").then(pl.lit("benefit")).otherwise(pl.concat_str([pl.lit("tier_"), pl.col("tier").cast(pl.Utf8)])).alias("group")
    ).select("disease_id", "drug_id", "group")


def check(
    sets_df: pl.DataFrame,
    splits_df: pl.DataFrame,
    edges_df: pl.DataFrame,
    nodes_df: pl.DataFrame,
    *,
    split: str = "test",
    relation: str = DEFAULT_RELATION,
    matched_df: pl.DataFrame | None = None,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    pairs = split_pairs(sets_df, splits_df, split)
    flagged = phenotype_path_flags(pairs, edges_df, nodes_df, relation=relation)
    by_group = group_stats(flagged, "group")
    stats: dict[str, Any] = {"split": split, "relation": relation, "by_label_group": by_group}
    ben, t1 = by_group.get("benefit"), by_group.get("tier_1")
    if ben and t1 and ben["frac_with_path"]:
        stats["tier1_vs_benefit_path_ratio"] = t1["frac_with_path"] / ben["frac_with_path"]
    if ben and t1 and ben["frac_path_after_mask"]:
        stats["tier1_vs_benefit_path_ratio_after_mask"] = t1["frac_path_after_mask"] / ben["frac_path_after_mask"]
    if matched_df is not None and matched_df.height:
        keyed = flagged.select("disease_id", "drug_id", "has_path", "exact_name", "path_after_mask").unique(subset=["disease_id", "drug_id"])
        harm = matched_df.select("disease_id", pl.col("harm_drug_id").alias("drug_id")).join(keyed, on=["disease_id", "drug_id"], how="left")
        ben_m = matched_df.select("disease_id", pl.col("benefit_drug_id").alias("drug_id")).join(keyed, on=["disease_id", "drug_id"], how="left")
        stats["matched_pairs"] = {
            "n_pairs": matched_df.height,
            "harm_side_with_path": int(harm["has_path"].fill_null(False).sum()),
            "benefit_side_with_path": int(ben_m["has_path"].fill_null(False).sum()),
            "harm_side_with_exact_name_path": int(harm["exact_name"].fill_null(False).sum()),
            "benefit_side_with_exact_name_path": int(ben_m["exact_name"].fill_null(False).sum()),
            "harm_side_with_path_after_mask": int(harm["path_after_mask"].fill_null(False).sum()),
            "benefit_side_with_path_after_mask": int(ben_m["path_after_mask"].fill_null(False).sum()),
            "pairs_with_any_path_on_either_side": int((harm["has_path"].fill_null(False) | ben_m["has_path"].fill_null(False)).sum()),
        }
    return flagged, stats


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_config_arg(p)
    add_data_dir_arg(p)
    p.add_argument("--train-subgraph", type=Path, default=None)
    p.add_argument("--sets", type=Path, default=None)
    p.add_argument("--splits", type=Path, default=None)
    p.add_argument("--matched-pairs", type=Path, default=None)
    p.add_argument("--split", default=None)
    p.add_argument("--relation", default=None)
    p.add_argument("--out-json", type=Path, default=None)
    p.add_argument("--out-parquet", type=Path, default=None, help="per-pair flags (for masking or stratified reporting)")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    app_cfg = load_config(args.config) if args.config else get_config()
    split = args.split or app_cfg.eval.split
    relation = args.relation or app_cfg.data.phenotype_leak.relation
    out_json = args.out_json or (app_cfg.paths.results_dir / "phenotype_path_leak.json")

    paths = resolve_data_paths(args.data_dir, config=app_cfg)
    edges_path = (args.train_subgraph / "edges.parquet") if args.train_subgraph is not None else paths.train_edges
    nodes_path = (args.train_subgraph / "nodes.parquet") if args.train_subgraph is not None else paths.train_nodes
    edges = load_edges(edges_path, columns=["from", "to", "label", "relation"])
    nodes = load_nodes(nodes_path, columns=["id", "label", "properties"])
    matched = pl.read_parquet(args.matched_pairs) if args.matched_pairs else None
    flagged, stats = check(
        load_sets(args.sets, data_dir=args.data_dir, config=app_cfg),
        load_splits(args.splits, data_dir=args.data_dir, config=app_cfg),
        edges,
        nodes,
        split=split,
        relation=relation,
        matched_df=matched,
    )
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.out_parquet is not None:
        args.out_parquet.parent.mkdir(parents=True, exist_ok=True)
        flagged.write_parquet(args.out_parquet)
    for g, s in stats["by_label_group"].items():
        print(
            f"{g:10s} pairs={s['n_pairs']:6d} with_path={s['frac_with_path']:.1%} exact_name={s['frac_exact_name']:.1%} "
            f"after_mask={s['frac_path_after_mask']:.1%}"
        )
    if "tier1_vs_benefit_path_ratio" in stats:
        print(f"Tier 1 / benefit path ratio: {stats['tier1_vs_benefit_path_ratio']:.1f}x")
    if "tier1_vs_benefit_path_ratio_after_mask" in stats:
        print(f"Tier 1 / benefit path ratio after DEC-015 mask: {stats['tier1_vs_benefit_path_ratio_after_mask']:.1f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
