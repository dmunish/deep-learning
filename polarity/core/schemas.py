"""Frozen Phase 2 data contract (``data/releases/pilot/``, 7 files) and shared enums.

Every Phase 2 component (benchmark builder, KGE trainer, two-tower, eval harness, LLM probe)
imports column lists, enums and validators from here so the contract lives in one place.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

from polarity.core import paths
import polars as pl

BENCHMARK_VERSION = paths.benchmark_version()

# ----------------------------------------------------------------------------- enums

TIERS: tuple[str, ...] = (
    "indication",
    "contraindication_abs",
    "contraindication_rel",
    "warning_boxed",
    "adr_signal",
    "withdrawn",
    "dual_polarity_overlap",
    "unknown",
)
HARM_TIERS: tuple[str, ...] = (
    "contraindication_abs",
    "withdrawn",
    "contraindication_rel",
    "warning_boxed",
    "adr_signal",
)
# Highest severity first. ``adr_signal`` is auxiliary and never part of headline harm.
SEVERITY_ORDER: tuple[str, ...] = HARM_TIERS
HEADLINE_HARM_TIERS: frozenset[str] = frozenset(
    {"contraindication_abs", "withdrawn", "contraindication_rel", "warning_boxed"}
)
# Ordinal harm penalty weights (fixed in the plan, M3.1).
HARM_WEIGHTS: Mapping[str, int] = {
    "contraindication_abs": 3,
    "withdrawn": 3,
    "contraindication_rel": 2,
    "warning_boxed": 2,
    "adr_signal": 1,
    "unknown": 0,
    "indication": 0,
    "dual_polarity_overlap": 0,
}

SPLIT_NAMES: tuple[str, ...] = (
    "warm",
    "cold_drug_tanimoto",
    "cold_drug_umap",
    "cold_drug_target_atc",
    "double_cold",
)
SPLIT_COLUMNS: tuple[str, ...] = tuple(f"split_{n}" for n in SPLIT_NAMES)
PARTITIONS: tuple[str, ...] = ("train", "val", "cal", "test")
PARTITION_FRACTIONS: Mapping[str, float] = {"train": 0.6, "val": 0.1, "cal": 0.1, "test": 0.2}

# ----------------------------------------------------------------------------- columns

TRIPLES_COLUMNS = ("head_id", "relation", "tail_id", "source", "edge_polarity", "is_inverse", "is_drug_drug")
NODES_COLUMNS = ("node_id", "node_type", "name", "aliases_json")
LABELS_COLUMNS = ("drug_id", "disease_id", "tier", "source", *SPLIT_COLUMNS)
MATCHED_COLUMNS = (
    "pair_id",
    "split_name",
    "split_partition",
    "disease_id",
    "benefit_drug_id",
    "harm_drug_id",
    "degree_bin",
    "train_degree_diff",
    "target_count_diff",
    "harm_tier",
    "is_reachable_but_invalid",
    "is_rare_disease",
)
DRUG_FEATURE_COLUMNS = (
    "drug_id",
    "morgan_fp_1024_b64",
    "has_structure",
    "target_action_indices",
    "target_action_vals",
    "atc_l2",
    "drug_name",
    "aliases_json",
)
DISEASE_FEATURE_COLUMNS = (
    "disease_id",
    "disease_name",
    "aliases_json",
    "gene_indices",
    "gene_vals",
    "is_rare_disease",
)

FILES: Mapping[str, tuple[str, ...]] = {
    "triples.parquet": TRIPLES_COLUMNS,
    "nodes.parquet": NODES_COLUMNS,
    "labels_safety.parquet": LABELS_COLUMNS,
    "matched_pairs.parquet": MATCHED_COLUMNS,
    "drug_features.parquet": DRUG_FEATURE_COLUMNS,
    "disease_features.parquet": DISEASE_FEATURE_COLUMNS,
}
MANIFEST_FILE = "manifest.json"
ALL_FILES: tuple[str, ...] = (*FILES, MANIFEST_FILE)

RARE_DISEASE_MAX_INDICATIONS = 5  # "rare" = fewer than 5 known indication drugs.
FP_BITS = 1024

# Only these relations are allowed in triples.parquet: it holds NON drug-disease background edges.
FORBIDDEN_TRIPLE_RELATIONS: frozenset[str] = frozenset({"INDICATION", "CONTRAINDICATION"})


class SchemaError(ValueError):
    """Raised when a frame or file violates the frozen Phase 2 contract."""


# ----------------------------------------------------------------------------- validators


def validate_columns(df: pl.DataFrame, required: Sequence[str], name: str) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise SchemaError(f"{name}: missing columns {missing}; have {df.columns}")


def validate_labels(df: pl.DataFrame) -> None:
    """Check ``labels_safety`` columns, tier enum, split enum and key uniqueness."""
    validate_columns(df, LABELS_COLUMNS, "labels_safety")
    bad = set(df["tier"].unique().to_list()) - set(TIERS)
    if bad:
        raise SchemaError(f"labels_safety: unknown tiers {sorted(bad)}")
    for col in SPLIT_COLUMNS:
        bad = set(df[col].unique().to_list()) - set(PARTITIONS) - {"excluded"}
        if bad:
            raise SchemaError(f"labels_safety.{col}: unknown partitions {sorted(bad)}")
    dup = df.select("drug_id", "disease_id").is_duplicated().sum()
    if dup:
        raise SchemaError(f"labels_safety: {dup} duplicate (drug_id, disease_id) rows")


def validate_triples(df: pl.DataFrame) -> None:
    """``triples.parquet`` must hold background edges only (no drug-disease labels)."""
    validate_columns(df, TRIPLES_COLUMNS, "triples")
    leaked = set(df["relation"].unique().to_list()) & FORBIDDEN_TRIPLE_RELATIONS
    if leaked:
        raise SchemaError(f"triples: drug-disease label relations present: {sorted(leaked)}")


def validate_matched(df: pl.DataFrame) -> None:
    validate_columns(df, MATCHED_COLUMNS, "matched_pairs")
    if df["pair_id"].n_unique() != df.height:
        raise SchemaError("matched_pairs: duplicate pair_id")
    bad = set(df["split_name"].unique().to_list()) - set(SPLIT_NAMES)
    if bad:
        raise SchemaError(f"matched_pairs: unknown split_name {sorted(bad)}")


def validate_benchmark_dir(path: Path | str) -> dict[str, int]:
    """Validate all 7 files in ``path``; returns ``{file: n_rows}``."""
    path = Path(path)
    counts: dict[str, int] = {}
    for fname, cols in FILES.items():
        f = path / fname
        if not f.exists():
            raise SchemaError(f"missing benchmark file: {f}")
        df = pl.read_parquet(f)
        validate_columns(df, cols, fname)
        counts[fname] = df.height
        if fname == "labels_safety.parquet":
            validate_labels(df)
        elif fname == "triples.parquet":
            validate_triples(df)
        elif fname == "matched_pairs.parquet":
            validate_matched(df)
    if not (path / MANIFEST_FILE).exists():
        raise SchemaError(f"missing {MANIFEST_FILE}")
    return counts


def resolve_tier(tiers: set[str]) -> str:
    """Apply the plan's precedence rule to the set of tiers a (drug, disease) pair carries.

    ``indication`` together with any headline harm tier -> ``dual_polarity_overlap``
    (excluded from all evaluation denominators). Otherwise the highest-severity harm tier wins
    (``contraindication_abs`` > ``withdrawn`` > ``contraindication_rel`` > ``warning_boxed`` >
    ``adr_signal``). ``unknown`` is never mixed with known labels.
    """
    tiers = {t for t in tiers if t and t != "unknown"}
    if not tiers:
        return "unknown"
    if "dual_polarity_overlap" in tiers:
        return "dual_polarity_overlap"
    harm = [t for t in SEVERITY_ORDER if t in tiers]
    headline = [t for t in harm if t in HEADLINE_HARM_TIERS]
    if "indication" in tiers and headline:
        return "dual_polarity_overlap"
    if "indication" in tiers:
        return "indication"  # adr_signal alone never overrides an indication
    return harm[0]
