"""Shared data path resolution and validated Parquet loaders (`M4`–`M14`).

Centralizes ``--data-dir`` / ``CURE_DATA_DIR`` lookup, canonical and Drive-mirror
path resolution, lazy Polars edge filtering, and JSON ``properties`` parsing via
``src.data.taxonomy.parse_properties``.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import polars as pl

from src.config import AppConfig, get_config
from src.data.target_loader import group_sets_by_disease, load_id_list, load_targets_from_parquet
from src.data.taxonomy import normalize_name, parse_properties

ENV_DATA_DIR = "CURE_DATA_DIR"
DEFAULT_DATA_DIR = Path("data")

SUBGRAPH_NODE_COLUMNS: tuple[str, ...] = ("id", "label", "properties")
SUBGRAPH_EDGE_COLUMNS: tuple[str, ...] = ("from", "to", "label", "relation")
SETS_COLUMNS: tuple[str, ...] = ("disease_id", "drug_id", "label", "tier")
SPLITS_COLUMNS: tuple[str, ...] = ("drug_id", "split")
MATCHED_PAIR_COLUMNS: tuple[str, ...] = ("disease_id", "benefit_drug_id", "harm_drug_id")


@dataclass(frozen=True)
class DataPaths:
    """Resolved dataset paths rooted at a single `--data-dir` / `CURE_DATA_DIR`."""

    base_dir: Path
    subgraph_nodes: Path
    subgraph_edges: Path
    train_nodes: Path
    train_edges: Path
    sets: Path
    splits: Path
    matched_pairs: Path
    id_map: Path

    @property
    def subgraph_dir(self) -> Path:
        return self.subgraph_edges.parent

    @property
    def train_subgraph_dir(self) -> Path:
        return self.train_edges.parent


def resolve_data_dir(
    data_dir: Path | str | None = None,
    *,
    config: AppConfig | None = None,
) -> Path:
    """Resolve base data root: explicit ``data_dir`` > ``$CURE_DATA_DIR`` > ``config.paths.data_dir``."""
    if data_dir is not None and str(data_dir).strip():
        return Path(data_dir)
    env_val = os.environ.get(ENV_DATA_DIR, "").strip()
    if env_val:
        return Path(env_val)
    return (config or get_config()).paths.data_dir


def add_data_dir_arg(parser: argparse.ArgumentParser) -> None:
    """Register the shared optional ``--data-dir`` flag on a CLI parser."""
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help=f"Base data directory (overrides ${ENV_DATA_DIR}; defaults to '{DEFAULT_DATA_DIR}').",
    )


def _resolve_artifact(
    base: Path,
    relative: str,
    *,
    alt_relatives: Sequence[str] = (),
) -> Path:
    """Return ``base / relative`` if present, else the first existing fallback, else canonical."""
    canonical = base / relative
    if canonical.exists():
        return canonical
    for alt in alt_relatives:
        candidate = base / alt
        if candidate.exists():
            return candidate
    return canonical


def resolve_data_paths(
    data_dir: Path | str | None = None,
    *,
    config: AppConfig | None = None,
) -> DataPaths:
    """Resolve canonical Stage 2/3 paths with CCDS (interim/processed/external) & Drive fallbacks."""
    base = resolve_data_dir(data_dir, config=config)
    return DataPaths(
        base_dir=base,
        subgraph_nodes=_resolve_artifact(
            base,
            "drug_centric_subgraph/nodes.parquet",
            alt_relatives=(
                "interim/drug_centric_subgraph/nodes.parquet",
                "m4a/drug_centric_subgraph/nodes.parquet",
            ),
        ),
        subgraph_edges=_resolve_artifact(
            base,
            "drug_centric_subgraph/edges.parquet",
            alt_relatives=(
                "interim/drug_centric_subgraph/edges.parquet",
                "m4a/drug_centric_subgraph/edges.parquet",
            ),
        ),
        train_nodes=_resolve_artifact(
            base,
            "train_subgraph/nodes.parquet",
            alt_relatives=("processed/train_subgraph/nodes.parquet",),
        ),
        train_edges=_resolve_artifact(
            base,
            "train_subgraph/edges.parquet",
            alt_relatives=("processed/train_subgraph/edges.parquet",),
        ),
        sets=_resolve_artifact(
            base,
            "harm_benefit_sets.parquet",
            alt_relatives=(
                "processed/harm_benefit_sets.parquet",
                "m4b/harm_benefit_sets.parquet",
            ),
        ),
        splits=_resolve_artifact(
            base,
            "splits_v1.parquet",
            alt_relatives=("processed/splits_v1.parquet",),
        ),
        matched_pairs=_resolve_artifact(
            base,
            "matched_pairs_v1.parquet",
            alt_relatives=("processed/matched_pairs_v1.parquet",),
        ),
        id_map=_resolve_artifact(
            base,
            "id_map_primekg_optimuskg.csv",
            alt_relatives=("external/id_map_primekg_optimuskg.csv",),
        ),
    )


def _require_file(path: Path, artifact_name: str) -> Path:
    if not path.is_file():
        raise FileNotFoundError(
            f"Required {artifact_name} file not found at '{path}'. "
            f"Pass an explicit path or set --data-dir / ${ENV_DATA_DIR}."
        )
    return path


def _validate_columns(actual: Sequence[str], required: Sequence[str], path: Path) -> None:
    missing = [col for col in required if col not in actual]
    if missing:
        raise ValueError(f"Parquet file '{path}' is missing required column(s): {missing}.")


def load_nodes(
    path: Path | str | None = None,
    *,
    data_dir: Path | str | None = None,
    config: AppConfig | None = None,
    train: bool = False,
    columns: Sequence[str] | None = None,
) -> pl.DataFrame:
    """Load subgraph or ``train_subgraph`` nodes Parquet, validating required columns."""
    paths = resolve_data_paths(data_dir, config=config)
    resolved = Path(path) if path is not None else (paths.train_nodes if train else paths.subgraph_nodes)
    _require_file(resolved, "nodes parquet")

    if columns is not None:
        lf = pl.scan_parquet(resolved)
        _validate_columns(lf.collect_schema().names(), columns, resolved)
        return lf.select(list(columns)).collect()

    df = pl.read_parquet(resolved)
    _validate_columns(df.columns, SUBGRAPH_NODE_COLUMNS, resolved)
    return df


def load_edges(
    path: Path | str | None = None,
    *,
    data_dir: Path | str | None = None,
    config: AppConfig | None = None,
    train: bool = False,
    edge_labels: Sequence[str] | None = None,
    columns: Sequence[str] | None = None,
) -> pl.DataFrame:
    """Load subgraph or ``train_subgraph`` edges Parquet with optional lazy filtering."""
    paths = resolve_data_paths(data_dir, config=config)
    resolved = Path(path) if path is not None else (paths.train_edges if train else paths.subgraph_edges)
    _require_file(resolved, "edges parquet")

    if edge_labels is not None or columns is not None:
        lf = pl.scan_parquet(resolved)
        schema_names = lf.collect_schema().names()
        required = list(columns) if columns is not None else list(SUBGRAPH_EDGE_COLUMNS)
        if edge_labels is not None and "label" not in required:
            required.append("label")
        _validate_columns(schema_names, required, resolved)
        if edge_labels is not None:
            lf = lf.filter(pl.col("label").is_in(list(edge_labels)))
        if columns is not None:
            lf = lf.select(list(columns))
        return lf.collect()

    df = pl.read_parquet(resolved)
    _validate_columns(df.columns, SUBGRAPH_EDGE_COLUMNS, resolved)
    return df


def load_subgraph(
    *,
    data_dir: Path | str | None = None,
    config: AppConfig | None = None,
    train: bool = False,
    edge_labels: Sequence[str] | None = None,
    edge_columns: Sequence[str] | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Load paired `(nodes_df, edges_df)` for either the full subgraph or ``train_subgraph``."""
    nodes = load_nodes(data_dir=data_dir, config=config, train=train)
    edges = load_edges(data_dir=data_dir, config=config, train=train, edge_labels=edge_labels, columns=edge_columns)
    return nodes, edges


def _read_validated_parquet(path: Path, required_cols: Sequence[str], artifact_name: str) -> pl.DataFrame:
    _require_file(path, artifact_name)
    df = pl.read_parquet(path)
    _validate_columns(df.columns, required_cols, path)
    return df


def load_sets(
    path: Path | str | None = None,
    *,
    data_dir: Path | str | None = None,
    config: AppConfig | None = None,
) -> pl.DataFrame:
    """Load ``harm_benefit_sets.parquet`` with schema validation."""
    resolved = Path(path) if path is not None else resolve_data_paths(data_dir, config=config).sets
    return _read_validated_parquet(resolved, SETS_COLUMNS, "harm_benefit_sets")


def load_splits(
    path: Path | str | None = None,
    *,
    data_dir: Path | str | None = None,
    config: AppConfig | None = None,
) -> pl.DataFrame:
    """Load ``splits_v1.parquet`` with schema validation."""
    resolved = Path(path) if path is not None else resolve_data_paths(data_dir, config=config).splits
    return _read_validated_parquet(resolved, SPLITS_COLUMNS, "splits_v1")


def load_matched_pairs(
    path: Path | str | None = None,
    *,
    data_dir: Path | str | None = None,
    config: AppConfig | None = None,
) -> pl.DataFrame:
    """Load ``matched_pairs_v1.parquet`` with schema validation."""
    resolved = Path(path) if path is not None else resolve_data_paths(data_dir, config=config).matched_pairs
    return _read_validated_parquet(resolved, MATCHED_PAIR_COLUMNS, "matched_pairs_v1")


def split_pool(splits_df: pl.DataFrame, split_name: str) -> set[str]:
    """Return drug IDs assigned to ``split_name``."""
    return set(
        splits_df.filter(pl.col("split") == split_name)["drug_id"].cast(pl.String).to_list()
    )


def node_degrees_from_edges(
    edges_df: pl.DataFrame,
    node_ids: Iterable[str],
    *,
    label_prefix: str,
) -> dict[str, int]:
    """Count total incident edges per node ID where edge labels start/end with ``label_prefix``."""
    target_ids = [str(n) for n in node_ids]
    if not target_ids:
        return {}
    e = edges_df.select(["from", "to", "label"])
    out = (
        e.filter(pl.col("label").str.starts_with(f"{label_prefix}-"))
        .select(pl.col("from").alias("node"))
        .vstack(e.filter(pl.col("label").str.ends_with(f"-{label_prefix}")).select(pl.col("to").alias("node")))
        .group_by("node")
        .len()
    )
    counts = {str(n): int(c) for n, c in out.iter_rows()}
    return {nid: counts.get(nid, 0) for nid in target_ids}


def extract_disease_areas(
    nodes_df: pl.DataFrame,
    diseases: Iterable[str],
    *,
    default_area: str | None = None,
) -> dict[str, list[str]]:
    """Extract ``therapeutic_areas`` list per disease ID (sorted if ``default_area`` is used)."""
    target_set = {str(d) for d in diseases}
    areas: dict[str, list[str]] = {}
    if not target_set:
        return areas
    sub = nodes_df.filter(pl.col("label") == "DIS").select(["id", "properties"])
    for node_id, props in sub.iter_rows():
        nid = str(node_id)
        if nid not in target_set:
            continue
        ta = parse_properties(props).get("therapeutic_areas")
        if isinstance(ta, list) and ta:
            areas[nid] = [str(a) for a in ta]
        elif default_area is not None:
            areas[nid] = [default_area]
        else:
            areas[nid] = []
    if default_area is not None:
        for nid in target_set:
            areas.setdefault(nid, [default_area])
    return areas


def resolve_targets(
    *,
    sets_path: Path | None = None,
    splits_path: Path | None = None,
    diseases_path: Path | None = None,
    pool_path: Path | None = None,
    data_dir: Path | str | None = None,
    config: AppConfig | None = None,
    split_name: str = "test",
    min_benefit: int = 1,
    min_harm: int = 1,
    harm_tiers: Sequence[int] = (1,),
) -> tuple[list[str], list[str], Path | None, Path | None]:
    """Resolve `(diseases, candidate_pool, sets_path, splits_path)` for Stage 3 runners.

    Precedence: explicit `(--sets and --splits)` > explicit `(--diseases and --pool)` >
    `--data-dir` / `$CURE_DATA_DIR` Stage-2 Parquet artifacts.
    """
    if sets_path is not None and splits_path is not None:
        diseases, pool = load_targets_from_parquet(
            sets_path,
            splits_path,
            split_name=split_name,
            min_benefit=min_benefit,
            min_harm=min_harm,
            harm_tiers=harm_tiers,
        )
        return diseases, pool, sets_path, splits_path

    if (sets_path is None) != (splits_path is None) and data_dir is None and not os.environ.get(ENV_DATA_DIR, "").strip():
        raise ValueError("Provide both --sets and --splits, or supply --data-dir / $CURE_DATA_DIR.")

    if diseases_path is not None and pool_path is not None and sets_path is None and splits_path is None:
        return load_id_list(diseases_path), load_id_list(pool_path), None, None

    if (diseases_path is None) != (pool_path is None):
        raise ValueError("Provide both --diseases and --pool.")

    paths = resolve_data_paths(data_dir, config=config)
    resolved_sets = sets_path if sets_path is not None else paths.sets
    resolved_splits = splits_path if splits_path is not None else paths.splits
    has_explicit_root = data_dir is not None or bool(os.environ.get(ENV_DATA_DIR, "").strip())
    if not has_explicit_root and not (resolved_sets.is_file() and resolved_splits.is_file()):
        raise ValueError(
            "Provide either (--sets and --splits), (--diseases and --pool), or --data-dir / $CURE_DATA_DIR."
        )

    _require_file(resolved_sets, "harm_benefit_sets")
    _require_file(resolved_splits, "splits_v1")
    diseases, pool = load_targets_from_parquet(
        resolved_sets,
        resolved_splits,
        split_name=split_name,
        min_benefit=min_benefit,
        min_harm=min_harm,
        harm_tiers=harm_tiers,
    )
    return diseases, pool, resolved_sets, resolved_splits


__all__ = [
    "DEFAULT_DATA_DIR",
    "ENV_DATA_DIR",
    "DataPaths",
    "add_data_dir_arg",
    "extract_disease_areas",
    "group_sets_by_disease",
    "load_edges",
    "load_matched_pairs",
    "load_nodes",
    "load_sets",
    "load_splits",
    "load_subgraph",
    "node_degrees_from_edges",
    "normalize_name",
    "parse_properties",
    "resolve_data_dir",
    "resolve_data_paths",
    "resolve_targets",
    "split_pool",
]
