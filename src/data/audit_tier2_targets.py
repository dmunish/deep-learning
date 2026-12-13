"""Audit how many Tier 2 pairs rest only on metabolism / transport genes (``DEC-009`` evidence).

``docs/harm_taxonomy.md`` defines Tier 2 through a shared *pharmacological* target gene, but the first
``build_sets`` run counted every ``DRG-GEN`` edge, including ``ENZYME``, ``TRANSPORTER`` and ``CARRIER``
relations (CYP3A4, UGTs, liver transporters). A Tier 2 pair whose shared genes are all of that kind has no
pharmacological link between the flagged drug and the disease's treatments (``DEC-014``).

``results/tier2_target_audit.json`` is that audit on the sets *before* ``DEC-014``. Run on the sets built
after it, the audit is a regression check: ``n_zero_pharmacological_both_sides`` must be 0 and the stored
``shared_targets`` must equal ``n_pharm_both`` (``stored_matches_pharmacological_fraction == 1``).

For every Tier 2 pair this counts the shared genes (the number ``build_sets`` stored), the shared genes on
which the flagged drug has a pharmacological relation, and the shared genes where both the flagged drug and
a benefit drug of the disease do. It reports, per shared-target stratum, the pairs with no pharmacological
shared gene, and how large Tier 2 would be under stricter cutoffs.

Example::

    python -m src.data.audit_tier2_targets --subgraph-dir data/drug_centric_subgraph \\
        --sets data/harm_benefit_sets.parquet --out-json results/tier2_target_audit.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import polars as pl

from src.config import add_config_arg, get_config, load_config
from src.data.io import add_data_dir_arg, load_edges, load_sets, resolve_data_paths
from src.data.taxonomy import PK_RELATIONS

STRATA = (("2", 2, 2), ("3-4", 3, 4), ("5+", 5, 10**9))


def tier2_target_counts(
    sets_df: pl.DataFrame,
    edges_df: pl.DataFrame,
    *,
    pk_relations: Sequence[str] = PK_RELATIONS,
) -> pl.DataFrame:
    """One row per Tier 2 pair with ``n_orig`` (stored), ``n_all``, ``n_pharm_drug`` and ``n_pharm_both``."""
    drug_gene = (
        edges_df.filter(pl.col("label") == "DRG-GEN")
        .select(pl.col("from").alias("drug_id"), pl.col("to").alias("gene"), "relation")
        .with_columns((~pl.col("relation").is_in(list(pk_relations))).alias("pharm"))
        .group_by("drug_id", "gene")
        .agg(pl.col("pharm").any())
    )
    dis_gene = (
        edges_df.filter(pl.col("label") == "DIS-GEN")
        .select(pl.col("from").alias("disease_id"), pl.col("to").alias("gene"))
        .unique()
    )
    benefit_genes = (
        sets_df.filter(pl.col("label") == "benefit")
        .select("disease_id", "drug_id")
        .join(drug_gene, on="drug_id")
        .group_by("disease_id", "gene")
        .agg(pl.col("pharm").any().alias("b_pharm"))
        .join(dis_gene, on=["disease_id", "gene"])
    )
    tier2 = sets_df.filter(pl.col("tier") == 2).select(
        "disease_id",
        "drug_id",
        pl.col("source_fields").str.extract(r"shared_targets=(\d+)", 1).cast(pl.Int64).alias("n_orig"),
    )
    shared = tier2.join(drug_gene, on="drug_id").join(benefit_genes, on=["disease_id", "gene"])
    agg = shared.group_by("disease_id", "drug_id").agg(
        pl.len().alias("n_all"),
        pl.col("pharm").sum().alias("n_pharm_drug"),
        (pl.col("pharm") & pl.col("b_pharm")).sum().alias("n_pharm_both"),
    )
    return tier2.join(agg, on=["disease_id", "drug_id"], how="left").with_columns(
        pl.col("n_all", "n_pharm_drug", "n_pharm_both").fill_null(0)
    )


def audit(counts: pl.DataFrame) -> dict[str, Any]:
    n = counts.height
    out: dict[str, Any] = {
        "n_tier2_pairs": n,
        "stored_count_matches_recomputed_fraction": float((counts["n_orig"] == counts["n_all"]).mean()) if n else None,
        "stored_matches_pharmacological_fraction": float((counts["n_orig"] == counts["n_pharm_both"]).mean()) if n else None,
        "n_zero_pharmacological_both_sides": int((counts["n_pharm_both"] == 0).sum()),
        "frac_zero_pharmacological_both_sides": float((counts["n_pharm_both"] == 0).mean()) if n else None,
        "n_zero_pharmacological_drug_side": int((counts["n_pharm_drug"] == 0).sum()),
        "by_stratum": {},
        "size_if_pharmacological_cutoff": {},
        "size_current_rule_all_genes": {},
    }
    for name, lo, hi in STRATA:
        g = counts.filter(pl.col("n_orig").is_between(lo, hi))
        out["by_stratum"][name] = {
            "n_pairs": g.height,
            "n_zero_pharmacological_both_sides": int((g["n_pharm_both"] == 0).sum()),
            "frac_zero_pharmacological_both_sides": float((g["n_pharm_both"] == 0).mean()) if g.height else None,
        }
    for k in (1, 2, 3, 5):
        out["size_if_pharmacological_cutoff"][f"k>={k}"] = int((counts["n_pharm_both"] >= k).sum())
        out["size_current_rule_all_genes"][f"k>={k}"] = int((counts["n_orig"] >= k).sum())
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_config_arg(p)
    add_data_dir_arg(p)
    p.add_argument("--subgraph-dir", type=Path, default=None)
    p.add_argument("--sets", type=Path, default=None)
    p.add_argument("--out-json", type=Path, default=None)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    app_cfg = load_config(args.config) if args.config else get_config()
    out_json = args.out_json or (app_cfg.paths.results_dir / "tier2_target_audit.json")
    paths = resolve_data_paths(args.data_dir, config=app_cfg)
    edges_path = (args.subgraph_dir / "edges.parquet") if args.subgraph_dir is not None else paths.subgraph_edges
    edges = load_edges(edges_path, columns=["from", "to", "label", "relation"])
    result = audit(
        tier2_target_counts(
            load_sets(args.sets, data_dir=args.data_dir, config=app_cfg),
            edges,
            pk_relations=app_cfg.data.sets.pk_relations,
        )
    )
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"Tier 2 pairs: {result['n_tier2_pairs']:,}; no pharmacological shared gene: "
        f"{result['n_zero_pharmacological_both_sides']:,} ({result['frac_zero_pharmacological_both_sides']:.1%})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
