"""M4b: build the benefit/harm ground-truth table from the drug-centric subgraph.

Implements the rules of ``docs/harm_taxonomy.md`` (executable pieces live in
``src/data/taxonomy.py``) and writes

* ``data/harm_benefit_sets.parquet``  (long table, one row per disease-drug pair)
* ``results/set_stats.csv``           (counts per tier, conflicts, eligibility)

Tier 2 counts only pharmacological shared targets (``DEC-014``): ``ENZYME`` / ``TRANSPORTER`` / ``CARRIER``
relations (metabolism and transport) do not link a flagged drug to a disease's treatments.

Output columns: ``disease_id, drug_id, label (benefit|harm), tier (0|1|2|3),
source_fields, all_tiers, phase``.  A pair appears once; if it qualifies for
several harm tiers it keeps the strongest (lowest number) and ``all_tiers`` /
``source_fields`` record every reason.

Run (``--subgraph-dir`` holds ``nodes.parquet`` and ``edges.parquet`` written by
the M4a notebook)::

    python -m src.data.build_sets --subgraph-dir data/drug_centric_subgraph
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Sequence

import polars as pl

from src.config import add_config_arg, get_config, load_config
from src.data.taxonomy import (
    DEFAULT_GENERIC_PHENOTYPES,
    PK_RELATIONS,
    classify_drg_dis_edge,
    is_generic_phenotype,
    normalize_phenotype_name,
    parse_properties,
    resolve_pair_conflicts,
)

NEEDED_EDGE_LABELS = ("DRG-DIS", "DRG-GEN", "DIS-GEN", "DRG-PHE", "DIS-PHE")
PAIR = ["disease_id", "drug_id"]
OUT_COLUMNS = ["disease_id", "drug_id", "label", "tier", "source_fields", "all_tiers", "phase"]


def _sources(values) -> str:
    return "|".join(sorted(set(values)))


def _empty_pairs() -> pl.DataFrame:
    return pl.DataFrame(schema={"disease_id": pl.Utf8, "drug_id": pl.Utf8})


def _pairs_frame(pairs) -> pl.DataFrame:
    pairs = sorted(pairs)
    if not pairs:
        return _empty_pairs()
    return pl.DataFrame({"disease_id": [p[0] for p in pairs], "drug_id": [p[1] for p in pairs]})


# ----------------------------------------------------------------------------
# Step 1: DRG-DIS edges -> benefit set and Tier 1 harm
# ----------------------------------------------------------------------------
def classify_drg_dis(edges: pl.DataFrame):
    """Return (benefit {pair: (sources, max_phase)}, tier1 {pair: sources}, conflict pairs)."""
    benefit: dict[tuple[str, str], tuple[set[str], float | None]] = {}
    tier1: dict[tuple[str, str], set[str]] = {}
    conflicts: set[tuple[str, str]] = set()
    sub = edges.filter(pl.col("label") == "DRG-DIS").select("from", "to", "relation", "properties")
    for drug, disease, relation, props in sub.iter_rows():
        pair = (disease, drug)
        c = classify_drg_dis_edge(relation, props)
        if c.label == "conflict":
            conflicts.add(pair)
        elif c.label == "benefit":
            srcs, phase = benefit.get(pair, (set(), None))
            srcs.add(c.source_field)
            if c.phase is not None:
                phase = c.phase if phase is None else max(phase, c.phase)
            benefit[pair] = (srcs, phase)
        elif c.label == "harm":
            tier1.setdefault(pair, set()).add(c.source_field)
    return benefit, tier1, conflicts


# ----------------------------------------------------------------------------
# Step 2: Tier 2 (safety flags) - vectorised form of qualifies_tier2_safety_flag
# ----------------------------------------------------------------------------
def tier2_candidates(nodes, drg_gen, dis_gen, benefit_pairs: pl.DataFrame) -> pl.DataFrame:
    """Flagged drugs sharing a target gene with a benefit drug of d AND associated with d.

    ``drg_gen`` decides what counts as a target: ``build_sets`` passes only pharmacological ``DRG-GEN``
    edges (``DEC-014``), so metabolism/transport genes never create a Tier 2 link.
    """
    flagged = (
        nodes.filter(pl.col("label") == "DRG")
        .select(
            pl.col("id").alias("drug_id"),
            (pl.col("properties").str.json_path_match("$.has_been_withdrawn") == "true").alias("w"),
            (pl.col("properties").str.json_path_match("$.black_box_warning") == "true").alias("b"),
        )
        .filter(pl.col("w") | pl.col("b"))
        .with_columns(
            pl.concat_str(
                [
                    pl.when(pl.col("w")).then(pl.lit("DRG:has_been_withdrawn")).otherwise(pl.lit("")),
                    pl.when(pl.col("w") & pl.col("b")).then(pl.lit(",")).otherwise(pl.lit("")),
                    pl.when(pl.col("b")).then(pl.lit("DRG:black_box_warning")).otherwise(pl.lit("")),
                ]
            ).alias("flags")
        )
        .select("drug_id", "flags")
    )
    benefit_targets = (
        benefit_pairs.join(drg_gen, on="drug_id").select("disease_id", "gene_id").unique()
    )
    eligible_genes = benefit_targets.join(dis_gen, on=["disease_id", "gene_id"])
    flagged_targets = drg_gen.join(flagged, on="drug_id")
    return (
        flagged_targets.join(eligible_genes, on="gene_id")
        .group_by(PAIR)
        .agg(pl.col("gene_id").n_unique().alias("n_shared"), pl.col("flags").first())
        .with_columns(
            pl.concat_str([pl.col("flags"), pl.lit(",shared_targets="), pl.col("n_shared").cast(pl.Utf8)]).alias(
                "source"
            )
        )
        .select(*PAIR, "n_shared", "source")
    )


# ----------------------------------------------------------------------------
# Step 3: Tier 3 (phenocopy)
# ----------------------------------------------------------------------------
def tier3_candidates(
    nodes,
    drg_phe,
    dis_phe,
    disease_ids: pl.DataFrame,
    *,
    min_shared: int,
    min_overlap: float,
    include_phe_contra: bool,
    generic_terms,
) -> pl.DataFrame:
    phe = nodes.filter(pl.col("label") == "PHE").select(
        pl.col("id").alias("phe_id"), pl.col("properties").str.json_path_match("$.name").alias("name")
    )
    specific = [
        (pid, normalize_phenotype_name(name or ""))
        for pid, name in phe.iter_rows()
        if not is_generic_phenotype(name or "", generic_terms=generic_terms)
    ]
    spec_df = pl.DataFrame(
        {"phe_id": [s[0] for s in specific], "key": [s[1] for s in specific]},
        schema={"phe_id": pl.Utf8, "key": pl.Utf8},
    )

    kinds = ["ASSOCIATED_WITH"] + (["CONTRAINDICATION"] if include_phe_contra else [])
    drug_phe = (
        drg_phe.filter(pl.col("relation").is_in(kinds))
        .join(spec_df.select("phe_id"), on="phe_id")
        .select("drug_id", "phe_id", pl.col("relation").alias("kind"))
        .unique()
    )
    dphe = dis_phe.join(disease_ids, on="disease_id").join(spec_df.select("phe_id"), on="phe_id").unique()
    n_dis = dphe.group_by("disease_id").agg(pl.len().alias("n_dis"))

    overlap = (
        drug_phe.join(dphe, on="phe_id")
        .group_by("drug_id", "disease_id", "kind")
        .agg(pl.col("phe_id").n_unique().alias("n_shared"))
        .join(n_dis, on="disease_id")
        .filter(
            (pl.col("n_shared") >= min_shared) & (pl.col("n_shared") / pl.col("n_dis") >= min_overlap)
        )
        .select(
            "drug_id",
            "disease_id",
            "kind",
            pl.format("overlap={}/{}", pl.col("n_shared"), pl.col("n_dis")).alias("how"),
        )
    )

    # (a) direct name match: disease name / exact synonym == a specific drug phenotype name
    dis_keys = []
    wanted = set(disease_ids["disease_id"].to_list())
    for did, props in nodes.filter(pl.col("label") == "DIS").select("id", "properties").iter_rows():
        if did not in wanted:
            continue
        p = parse_properties(props)
        names = [p.get("name")] + list(p.get("exact_synonyms") or [])
        for nm in names:
            key = normalize_phenotype_name(nm) if nm else ""
            if key:
                dis_keys.append((did, key))
    key_df = pl.DataFrame(
        {"disease_id": [k[0] for k in dis_keys], "key": [k[1] for k in dis_keys]},
        schema={"disease_id": pl.Utf8, "key": pl.Utf8},
    ).unique()
    direct = (
        key_df.join(spec_df, on="key")
        .join(drug_phe, on="phe_id")
        .select("drug_id", "disease_id", "kind", pl.lit("direct_name_match").alias("how"))
        .unique()
    )

    both = pl.concat([overlap, direct]).with_columns(
        pl.when(pl.col("kind") == "CONTRAINDICATION")
        .then(pl.lit("tier3_phe_contraindication:"))
        .otherwise(pl.lit("tier3:"))
        .alias("prefix")
    )
    return (
        both.with_columns(pl.concat_str([pl.col("prefix"), pl.col("how")]).alias("frag"))
        .group_by(PAIR)
        .agg(pl.col("frag").unique().sort().str.join("|").alias("source"))
        .select(*PAIR, "source")
    )


# ----------------------------------------------------------------------------
# Orchestration
# ----------------------------------------------------------------------------
def build_sets(
    nodes: pl.DataFrame,
    edges: pl.DataFrame,
    *,
    min_shared: int = 3,
    min_overlap: float = 0.30,
    include_phe_contra: bool = True,
    min_shared_targets: int = 2,
    tier2_pharmacological_only: bool = True,
    generic_terms=DEFAULT_GENERIC_PHENOTYPES,
    pk_relations: Sequence[str] = PK_RELATIONS,
) -> tuple[pl.DataFrame, dict]:
    """Build the long benefit/harm table and a stats dict.

    ``tier2_pharmacological_only`` (``DEC-014``, default on): a gene counts as a Tier 2 shared target only
    through a ``DRG-GEN`` relation that is not in ``PK_RELATIONS`` (``ENZYME`` / ``TRANSPORTER`` /
    ``CARRIER``), on both the flagged drug and the disease's benefit drug. Turn it off to reproduce the
    first run (every ``DRG-GEN`` edge counts).
    """
    # direction sanity: the first label part must be the 'from' node type
    id_label = dict(nodes.select("id", "label").iter_rows())
    for lab in ("DRG-DIS", "DRG-GEN", "DIS-GEN", "DRG-PHE", "DIS-PHE"):
        head = lab.split("-")[0]
        sample = edges.filter(pl.col("label") == lab).head(1000)["from"].to_list()
        bad = [i for i in sample if id_label.get(i) != head]
        if bad:
            raise ValueError(f"{lab}: 'from' column is not {head} nodes (e.g. {bad[:3]}); edge direction assumption broken")

    benefit, tier1, explicit_conflicts = classify_drg_dis(edges)
    clean_benefit, clean_harm, conflicts = resolve_pair_conflicts(
        set(benefit), {p: (1, "x") for p in tier1}, explicit_conflicts
    )
    benefit_pairs = _pairs_frame(clean_benefit)
    blocked = _pairs_frame(conflicts | clean_benefit | set(clean_harm))  # never re-enter as Tier 2/3

    drg_gen_any = (
        edges.filter(pl.col("label") == "DRG-GEN")
        .select(pl.col("from").alias("drug_id"), pl.col("to").alias("gene_id"), "relation")
    )
    drg_gen_all = drg_gen_any.select("drug_id", "gene_id").unique()
    drg_gen_pharm = (
        drg_gen_any.filter(~pl.col("relation").is_in(list(pk_relations))).select("drug_id", "gene_id").unique()
    )
    drg_gen = drg_gen_pharm if tier2_pharmacological_only else drg_gen_all
    dis_gen = (
        edges.filter(pl.col("label") == "DIS-GEN")
        .select(pl.col("from").alias("disease_id"), pl.col("to").alias("gene_id"))
        .unique()
    )
    drg_phe = edges.filter(pl.col("label") == "DRG-PHE").select(
        pl.col("from").alias("drug_id"), pl.col("to").alias("phe_id"), "relation"
    )
    dis_phe = (
        edges.filter(
            (pl.col("label") == "DIS-PHE")
            & (pl.col("relation") == "PHENOTYPE_PRESENT")
            & (pl.col("properties").str.json_path_match("$.qualifier_not") != "true").fill_null(True)
        )
        .select(pl.col("from").alias("disease_id"), pl.col("to").alias("phe_id"))
        .unique()
    )

    # Tier 2 / 3 are only computed for diseases that have at least one benefit drug.
    benefit_diseases = benefit_pairs.select("disease_id").unique()

    t2_all = tier2_candidates(nodes, drg_gen, dis_gen, benefit_pairs).join(blocked, on=PAIR, how="anti")
    t2 = t2_all.filter(pl.col("n_shared") >= min_shared_targets)
    # Pairs the first run (all DRG-GEN edges counted) would have kept but the pharmacological rule drops.
    t2_all_gene_rule = tier2_candidates(nodes, drg_gen_all, dis_gen, benefit_pairs).join(blocked, on=PAIR, how="anti")
    t2_all_gene_rule = t2_all_gene_rule.filter(pl.col("n_shared") >= min_shared_targets)
    t3 = tier3_candidates(
        nodes,
        drg_phe,
        dis_phe,
        benefit_diseases,
        min_shared=min_shared,
        min_overlap=min_overlap,
        include_phe_contra=include_phe_contra,
        generic_terms=generic_terms,
    ).join(blocked, on=PAIR, how="anti")

    harm_rows = pl.concat(
        [
            pl.DataFrame(
                {
                    "disease_id": [p[0] for p in sorted(clean_harm)],
                    "drug_id": [p[1] for p in sorted(clean_harm)],
                    "tier": [1] * len(clean_harm),
                    "source": [_sources(tier1[p]) for p in sorted(clean_harm)],
                },
                schema={"disease_id": pl.Utf8, "drug_id": pl.Utf8, "tier": pl.Int8, "source": pl.Utf8},
            ),
            t2.with_columns(pl.lit(2, dtype=pl.Int8).alias("tier")).select(*PAIR, "tier", "source"),
            t3.with_columns(pl.lit(3, dtype=pl.Int8).alias("tier")).select(*PAIR, "tier", "source"),
        ]
    )
    harm = (
        harm_rows.group_by(PAIR)
        .agg(
            pl.col("tier").min().alias("tier"),
            pl.col("tier").unique().sort().cast(pl.Utf8).str.join(",").alias("all_tiers"),
            pl.col("source").sort().str.join("|").alias("source_fields"),
        )
        .with_columns(pl.lit("harm").alias("label"), pl.lit(None, dtype=pl.Float64).alias("phase"))
    )

    ben = pl.DataFrame(
        {
            "disease_id": [p[0] for p in sorted(clean_benefit)],
            "drug_id": [p[1] for p in sorted(clean_benefit)],
            "source_fields": [_sources(benefit[p][0]) for p in sorted(clean_benefit)],
            "phase": [benefit[p][1] for p in sorted(clean_benefit)],
        },
        schema={"disease_id": pl.Utf8, "drug_id": pl.Utf8, "source_fields": pl.Utf8, "phase": pl.Float64},
    ).with_columns(
        pl.lit("benefit").alias("label"), pl.lit(0, dtype=pl.Int8).alias("tier"), pl.lit("0").alias("all_tiers")
    )

    sets = (
        pl.concat([ben.select(OUT_COLUMNS), harm.select(OUT_COLUMNS)])
        .with_columns(pl.col("tier").cast(pl.Int8))
        .sort(["disease_id", "drug_id"])
    )
    assert sets.select(PAIR).is_duplicated().sum() == 0, "duplicate (disease, drug) rows"

    stats = compute_stats(sets, benefit, tier1, explicit_conflicts, conflicts, len(clean_harm))
    stats["tier2_min_shared_targets"] = min_shared_targets
    stats["tier2_pharmacological_only"] = tier2_pharmacological_only
    stats["tier2_pairs_before_target_filter"] = t2_all.height
    stats["tier2_pairs_if_all_gene_edges_counted"] = t2_all_gene_rule.height
    stats["tier2_pairs_dropped_by_pharmacological_rule"] = (
        t2_all_gene_rule.join(t2, on=PAIR, how="anti").height if tier2_pharmacological_only else 0
    )
    # histogram of shared-target counts (before the filter) to choose the cutoff from data
    buckets = t2_all.select(
        pl.when(pl.col("n_shared") >= 10).then(pl.lit("10+"))
        .when(pl.col("n_shared") >= 5).then(pl.lit("5-9"))
        .otherwise(pl.col("n_shared").cast(pl.Utf8)).alias("b")
    ).group_by("b").len()
    stats["tier2_shared_targets_histogram"] = json.dumps(dict(sorted(buckets.iter_rows())))
    return sets, stats


def compute_stats(sets, benefit, tier1, explicit_conflicts, conflicts, n_tier1_clean) -> dict:
    stats: dict[str, object] = {}
    ben = sets.filter(pl.col("label") == "benefit")
    stats["benefit_pairs"] = ben.height
    stats["benefit_drugs"] = ben["drug_id"].n_unique()
    stats["diseases_with_benefit"] = ben["disease_id"].n_unique()
    stats["raw_benefit_pairs_before_conflicts"] = len(benefit)
    stats["raw_tier1_pairs_before_conflicts"] = len(tier1)
    stats["conflicts_relation_conflict_edges"] = len(explicit_conflicts)
    stats["conflicts_removed_total_pairs"] = len(conflicts)
    stats["conflicts_cross_set_pairs"] = len(set(benefit) & set(tier1))
    for t in (1, 2, 3):
        h = sets.filter((pl.col("label") == "harm") & (pl.col("tier") == t))
        stats[f"tier{t}_pairs"] = h.height
        stats[f"tier{t}_drugs"] = h["drug_id"].n_unique()
        stats[f"tier{t}_diseases"] = h["disease_id"].n_unique()
        both = set(ben["disease_id"].to_list()) & set(h["disease_id"].to_list())
        stats[f"diseases_benefit_and_tier{t}"] = len(both)
        per = (
            sets.filter(pl.col("disease_id").is_in(list(both)))
            .group_by("disease_id")
            .agg(
                (pl.col("label") == "benefit").sum().alias("nb"),
                ((pl.col("label") == "harm") & (pl.col("tier") == t)).sum().alias("nh"),
            )
        )
        stats[f"diseases_ge3_benefit_and_ge3_tier{t}"] = per.filter((pl.col("nb") >= 3) & (pl.col("nh") >= 3)).height
    harm_any = sets.filter(pl.col("label") == "harm")
    stats["harm_pairs_any_tier"] = harm_any.height
    stats["harm_pairs_multi_tier"] = harm_any.filter(pl.col("all_tiers").str.contains(",")).height
    both_any = set(ben["disease_id"].to_list()) & set(harm_any["disease_id"].to_list())
    stats["diseases_benefit_and_any_harm"] = len(both_any)
    return stats


def _load(subgraph_dir: Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    nodes = pl.read_parquet(subgraph_dir / "nodes.parquet")
    edges = (
        pl.scan_parquet(subgraph_dir / "edges.parquet")
        .filter(pl.col("label").is_in(list(NEEDED_EDGE_LABELS)))
        .select("from", "to", "label", "relation", "properties")
        .collect()
    )
    return nodes, edges


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_arg(ap)
    ap.add_argument("--subgraph-dir", type=Path, required=True, help="dir with nodes.parquet + edges.parquet (M4a)")
    ap.add_argument("--out-parquet", type=Path, default=None)
    ap.add_argument("--stats-csv", type=Path, default=None)
    ap.add_argument("--min-shared", type=int, default=None, help="Tier 3 min shared specific phenotypes")
    ap.add_argument("--min-overlap", type=float, default=None, help="Tier 3 min fraction of disease profile")
    ap.add_argument("--min-shared-targets", type=int, default=None, help="Tier 2 min shared target genes")
    ap.add_argument("--no-phe-contra", action="store_true", help="drop DRG-PHE CONTRAINDICATION from Tier 3")
    ap.add_argument(
        "--tier2-count-pk-genes",
        action="store_true",
        help="count ENZYME/TRANSPORTER/CARRIER DRG-GEN edges as Tier 2 shared targets (first-run behaviour, pre-DEC-014)",
    )
    args = ap.parse_args(argv)

    app_cfg = load_config(args.config) if args.config else get_config()
    sc = app_cfg.data.sets
    out_parquet = args.out_parquet or (app_cfg.paths.data_dir / "harm_benefit_sets.parquet")
    stats_csv = args.stats_csv or (app_cfg.paths.results_dir / "set_stats.csv")
    min_shared = args.min_shared if args.min_shared is not None else sc.min_shared_phenotypes
    min_overlap = args.min_overlap if args.min_overlap is not None else sc.min_disease_overlap
    min_shared_targets = args.min_shared_targets if args.min_shared_targets is not None else sc.min_shared_targets
    include_phe_contra = (not args.no_phe_contra) and sc.include_phe_contra
    tier2_pharm_only = (not args.tier2_count_pk_genes) and sc.tier2_pharmacological_only

    nodes, edges = _load(args.subgraph_dir)
    sets, stats = build_sets(
        nodes,
        edges,
        min_shared=min_shared,
        min_overlap=min_overlap,
        include_phe_contra=include_phe_contra,
        min_shared_targets=min_shared_targets,
        tier2_pharmacological_only=tier2_pharm_only,
        generic_terms=sc.generic_phenotypes,
        pk_relations=sc.pk_relations,
    )
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    stats_csv.parent.mkdir(parents=True, exist_ok=True)
    sets.write_parquet(out_parquet, compression="zstd", statistics=True)
    stats["parquet_sha256"] = hashlib.sha256(out_parquet.read_bytes()).hexdigest()
    stats["params"] = json.dumps(
        {"min_shared": min_shared, "min_overlap": min_overlap, "include_phe_contra": include_phe_contra,
         "min_shared_targets": min_shared_targets, "tier2_pharmacological_only": tier2_pharm_only}
    )
    pl.DataFrame({"metric": list(stats), "value": [str(v) for v in stats.values()]}).write_csv(stats_csv)
    for k, v in stats.items():
        print(f"{k:42s} {v}")
    print(f"wrote {out_parquet} ({sets.height:,} rows) and {stats_csv}")


if __name__ == "__main__":
    main()
