"""M7: matched-pair probe (``data/matched_pairs_v1.parquet``).

For every eligible disease *d* in a split, each harm drug *h* (one harm tier at a time, Tier 1 by
default) is paired with ONE benefit drug *b* of the same disease so that a model cannot tell them
apart by popularity. A model that scores ``b > h`` on such a pair has separated "helps" from "hurts"
for reasons other than how well connected the drug is.

Why degree is the hard constraint: harm drugs are better connected than benefit drugs (the stats
file records ``median_degree_harm_all`` and ``median_degree_benefit_all`` before matching), so a
score that is only the degree separates the two groups without knowing anything about polarity. The
pair must therefore have a benefit drug of similar degree, or the probe measures popularity. The
stats file also records ``degree_only_accuracy``, the accuracy of the degree-only score on the
matched pairs; it should be close to 0.5.

Matching rules (``DEC-006``; ``has_atc = 0`` in OptimusKG v3.2, so no ATC class is available and no
external file is downloaded):

* **Hard:** ``|log2(1 + degree(b)) - log2(1 + degree(h))| <= max_log2_gap`` (default 1.0, i.e. within
  a factor of about 2). Degree is the drug's total degree in ``train_subgraph/``, computed by
  ``src.eval.run.drug_degrees_from_edges`` so it is the same number the M5 degree-matched lift uses.
  A harm drug with no such benefit drug stays **unmatched** and is counted, never paired loosely.
* **Preferred:** a benefit drug that shares at least one *pharmacological* target gene with *h*
  (``match_level = "target"``). ``ENZYME``, ``TRANSPORTER`` and ``CARRIER`` ``DRG-GEN`` relations are
  excluded because they describe how a drug is metabolised, not what it acts on. Otherwise the pair
  is ``match_level = "degree"``.
* Then: avoid reusing a benefit drug inside the same disease, prefer higher target Jaccard, prefer
  the same drug type, prefer the smaller degree gap, and finally break ties with a seeded hash so
  the result is reproducible.

Both drugs of a pair must be in the split's drug pool, because the M5 evaluation restricts the
candidate pool to that split.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import polars as pl

from src.config import add_config_arg, get_config, load_config
from src.data.taxonomy import PK_RELATIONS
from src.eval.run import drug_degrees_from_edges

_MP_CFG = get_config().data.matched_pairs
DEFAULT_SEED = _MP_CFG.seed
DEFAULT_MAX_LOG2_GAP = _MP_CFG.max_log2_gap
PAIR_COLUMNS = (
    "disease_id",
    "benefit_drug_id",
    "harm_drug_id",
    "tier",
    "split",
    "match_level",
    "n_shared_targets",
    "target_jaccard",
    "degree_benefit",
    "degree_harm",
    "log2_degree_gap",
    "same_drug_type",
    "benefit_reused",
    "seed",
)


# ------------------------------------------------------------------------------ inputs


def pharmacological_targets(
    edges_df: pl.DataFrame,
    pool: set[str],
    *,
    pk_relations: Sequence[str] = PK_RELATIONS,
) -> dict[str, frozenset[str]]:
    """``{drug_id: {gene_id}}`` from ``DRG-GEN`` edges, without metabolism/transport relations."""
    g = edges_df.filter(
        (pl.col("label") == "DRG-GEN") & ~pl.col("relation").is_in(list(pk_relations))
    ).select(pl.col("from").alias("drug"), pl.col("to").alias("gene"))
    out: dict[str, set[str]] = defaultdict(set)
    for drug, gene in g.iter_rows():
        if drug in pool:
            out[str(drug)].add(str(gene))
    return {k: frozenset(v) for k, v in out.items()}


def drug_types(nodes_df: pl.DataFrame) -> dict[str, str]:
    """``{drug_id: type}`` (``Small molecule``, ``Protein`` ...); drugs without a type are omitted."""
    rows = (
        nodes_df.filter(pl.col("label") == "DRG")
        .select("id", pl.col("properties").str.json_path_match("$.type").alias("type"))
        .drop_nulls("type")
    )
    return {str(i): str(t) for i, t in rows.iter_rows()}


def _tiebreak(seed: int, *parts: str) -> int:
    digest = hashlib.sha256(("|".join((str(seed),) + parts)).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def log2_degree(degree: int) -> float:
    return math.log2(int(degree) + 1)


# ------------------------------------------------------------------------------ matching


def match_disease(
    disease_id: str,
    benefit_ids: Sequence[str],
    harm_ids: Sequence[str],
    degrees: Mapping[str, int],
    targets: Mapping[str, frozenset[str]],
    types: Mapping[str, str],
    *,
    max_log2_gap: float = DEFAULT_MAX_LOG2_GAP,
    seed: int = DEFAULT_SEED,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Pair each harm drug of one disease with one benefit drug. Returns ``(pairs, unmatched_harm)``.

    Harm drugs with the fewest acceptable benefit drugs are matched first, so a scarce benefit drug
    is not used up by a harm drug that had plenty of choices.
    """
    benefits = sorted(set(benefit_ids))
    candidates = {
        h: [
            b
            for b in benefits
            if b != h
            and abs(log2_degree(degrees.get(b, 0)) - log2_degree(degrees.get(h, 0))) <= max_log2_gap + 1e-12
        ]
        for h in set(harm_ids)
    }
    order = sorted(candidates, key=lambda h: (len(candidates[h]), -degrees.get(h, 0), h))
    used: set[str] = set()
    pairs: list[dict[str, Any]] = []
    unmatched: list[str] = []
    for h in order:
        if not candidates[h]:
            unmatched.append(h)
            continue
        th = targets.get(h, frozenset())

        def jaccard(b: str) -> float:
            tb = targets.get(b, frozenset())
            union = th | tb
            return len(th & tb) / len(union) if union else 0.0

        def key(b: str) -> tuple:
            shared = bool(th & targets.get(b, frozenset()))
            same_type = types.get(h) is not None and types.get(h) == types.get(b)
            gap = abs(log2_degree(degrees.get(b, 0)) - log2_degree(degrees.get(h, 0)))
            return (
                0 if shared else 1,
                1 if b in used else 0,
                -jaccard(b),
                0 if same_type else 1,
                gap,
                _tiebreak(seed, disease_id, h, b),
            )

        b = min(candidates[h], key=key)
        shared_n = len(th & targets.get(b, frozenset()))
        pairs.append(
            {
                "disease_id": disease_id,
                "benefit_drug_id": b,
                "harm_drug_id": h,
                "match_level": "target" if shared_n else "degree",
                "n_shared_targets": shared_n,
                "target_jaccard": jaccard(b),
                "degree_benefit": int(degrees.get(b, 0)),
                "degree_harm": int(degrees.get(h, 0)),
                "log2_degree_gap": abs(log2_degree(degrees.get(b, 0)) - log2_degree(degrees.get(h, 0))),
                "same_drug_type": bool(types.get(h) is not None and types.get(h) == types.get(b)),
                "benefit_reused": b in used,
            }
        )
        used.add(b)
    pairs.sort(key=lambda r: (r["harm_drug_id"], r["benefit_drug_id"]))
    return pairs, sorted(unmatched)


def build_matched_pairs(
    sets_df: pl.DataFrame,
    splits_df: pl.DataFrame,
    edges_df: pl.DataFrame,
    nodes_df: pl.DataFrame,
    *,
    split: str = "test",
    tiers: Sequence[int] = (1,),
    max_log2_gap: float = DEFAULT_MAX_LOG2_GAP,
    seed: int = DEFAULT_SEED,
    pk_relations: Sequence[str] = PK_RELATIONS,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Matched pairs for every eligible disease of ``split`` plus the statistics that describe them."""
    pool = set(splits_df.filter(pl.col("split") == split)["drug_id"].to_list())
    if not pool:
        raise ValueError(f"split {split!r} has no drugs")
    degrees = drug_degrees_from_edges(edges_df, pool)
    targets = pharmacological_targets(edges_df, pool, pk_relations=pk_relations)
    types = drug_types(nodes_df)

    in_pool = sets_df.filter(pl.col("drug_id").is_in(list(pool)))
    benefit_by_dis: dict[str, set[str]] = defaultdict(set)
    for dis, drug in in_pool.filter(pl.col("label") == "benefit").select("disease_id", "drug_id").iter_rows():
        benefit_by_dis[str(dis)].add(str(drug))

    rows: list[dict[str, Any]] = []
    unmatched_rows: list[dict[str, Any]] = []
    n_harm_pairs_total = 0
    harm_degrees_all: list[int] = []  # one entry per (disease, harm drug) of an eligible disease
    benefit_degrees_all: list[int] = []  # one entry per (disease, benefit drug) of an eligible disease
    for tier in tiers:
        harm_by_dis: dict[str, set[str]] = defaultdict(set)
        for dis, drug in (
            in_pool.filter((pl.col("label") == "harm") & (pl.col("tier") == int(tier)))
            .select("disease_id", "drug_id")
            .iter_rows()
        ):
            harm_by_dis[str(dis)].add(str(drug))
        for dis in sorted(harm_by_dis):
            if dis not in benefit_by_dis:
                continue
            n_harm_pairs_total += len(harm_by_dis[dis])
            harm_degrees_all += [degrees.get(h, 0) for h in harm_by_dis[dis]]
            benefit_degrees_all += [degrees.get(b, 0) for b in benefit_by_dis[dis]]
            pairs, unmatched = match_disease(
                dis,
                sorted(benefit_by_dis[dis]),
                sorted(harm_by_dis[dis]),
                degrees,
                targets,
                types,
                max_log2_gap=max_log2_gap,
                seed=seed,
            )
            for p in pairs:
                rows.append({**p, "tier": int(tier), "split": split, "seed": seed})
            for h in unmatched:
                unmatched_rows.append({"disease_id": dis, "harm_drug_id": h, "tier": int(tier)})

    schema = {
        "disease_id": pl.Utf8,
        "benefit_drug_id": pl.Utf8,
        "harm_drug_id": pl.Utf8,
        "tier": pl.Int8,
        "split": pl.Utf8,
        "match_level": pl.Utf8,
        "n_shared_targets": pl.Int32,
        "target_jaccard": pl.Float64,
        "degree_benefit": pl.Int64,
        "degree_harm": pl.Int64,
        "log2_degree_gap": pl.Float64,
        "same_drug_type": pl.Boolean,
        "benefit_reused": pl.Boolean,
        "seed": pl.Int64,
    }
    pairs_df = pl.DataFrame(rows, schema=schema).select(list(PAIR_COLUMNS))
    pairs_df = pairs_df.sort("tier", "disease_id", "harm_drug_id", "benefit_drug_id")
    stats = pair_stats(
        pairs_df,
        unmatched_rows,
        degrees,
        n_harm_pairs_total=n_harm_pairs_total,
        harm_degrees_all=harm_degrees_all,
        benefit_degrees_all=benefit_degrees_all,
        n_diseases_eligible=len({r["disease_id"] for r in rows} | {r["disease_id"] for r in unmatched_rows}),
        split=split,
        tiers=tiers,
        max_log2_gap=max_log2_gap,
        seed=seed,
    )
    return pairs_df, stats


# ------------------------------------------------------------------------------ outputs


def content_sha256(pairs_df: pl.DataFrame) -> str:
    h = hashlib.sha256()
    for row in pairs_df.select("tier", "disease_id", "harm_drug_id", "benefit_drug_id").iter_rows():
        h.update(("|".join(str(x) for x in row) + "\n").encode("utf-8"))
    return h.hexdigest()


def pair_stats(
    pairs_df: pl.DataFrame,
    unmatched_rows: Sequence[Mapping[str, Any]],
    degrees: Mapping[str, int],
    *,
    n_harm_pairs_total: int,
    harm_degrees_all: Sequence[int],
    benefit_degrees_all: Sequence[int],
    n_diseases_eligible: int,
    split: str,
    tiers: Sequence[int],
    max_log2_gap: float,
    seed: int,
) -> dict[str, Any]:
    n = pairs_df.height
    unmatched_deg = [degrees.get(str(r["harm_drug_id"]), 0) for r in unmatched_rows]
    stats: dict[str, Any] = {
        "split": split,
        "tiers": list(tiers),
        "max_log2_gap": max_log2_gap,
        "seed": seed,
        "n_diseases_with_pairs": int(pairs_df["disease_id"].n_unique()) if n else 0,
        "n_diseases_eligible": int(n_diseases_eligible),
        "n_harm_pairs_total": int(n_harm_pairs_total),
        "n_pairs": n,
        "n_unmatched_harm_pairs": len(unmatched_rows),
        "coverage": (n / n_harm_pairs_total) if n_harm_pairs_total else None,
        "n_pairs_target_level": int(pairs_df.filter(pl.col("match_level") == "target").height) if n else 0,
        "n_pairs_degree_level": int(pairs_df.filter(pl.col("match_level") == "degree").height) if n else 0,
        "n_pairs_benefit_reused": int(pairs_df["benefit_reused"].sum()) if n else 0,
        "n_unique_harm_drugs": int(pairs_df["harm_drug_id"].n_unique()) if n else 0,
        "n_unique_benefit_drugs": int(pairs_df["benefit_drug_id"].n_unique()) if n else 0,
        # Before matching: how far apart the two groups are. This is why degree is the hard constraint.
        "median_degree_harm_all": float(np.median(harm_degrees_all)) if len(harm_degrees_all) else None,
        "median_degree_benefit_all": float(np.median(benefit_degrees_all)) if len(benefit_degrees_all) else None,
        "median_degree_harm_matched": float(np.median(pairs_df["degree_harm"].to_numpy())) if n else None,
        "median_degree_benefit_matched": float(np.median(pairs_df["degree_benefit"].to_numpy())) if n else None,
        "median_degree_harm_unmatched": float(np.median(unmatched_deg)) if unmatched_deg else None,
        "median_log2_degree_gap": float(np.median(pairs_df["log2_degree_gap"].to_numpy())) if n else None,
        "max_log2_degree_gap": float(pairs_df["log2_degree_gap"].max()) if n else None,
        # A score that is only the degree should land near 0.5 on matched pairs. Far from 0.5 would
        # mean the degree match is too loose to control popularity.
        "degree_only_accuracy": (
            float(
                np.mean(
                    np.where(
                        pairs_df["degree_benefit"].to_numpy() > pairs_df["degree_harm"].to_numpy(),
                        1.0,
                        np.where(pairs_df["degree_benefit"].to_numpy() == pairs_df["degree_harm"].to_numpy(), 0.5, 0.0),
                    )
                )
            )
            if n
            else None
        ),
        "matched_pairs_content_sha256": content_sha256(pairs_df) if n else None,
    }
    return stats


def write_stats_json(stats: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(stats), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def review_sample(
    pairs_df: pl.DataFrame,
    nodes_df: pl.DataFrame,
    edges_df: pl.DataFrame,
    *,
    n: int = 30,
    seed: int = DEFAULT_SEED,
    pk_relations: Sequence[str] = PK_RELATIONS,
) -> pl.DataFrame:
    """``n`` pairs for A's spot check, half ``target``-level and half ``degree``-level, with names."""
    if pairs_df.height == 0:
        return pairs_df.head(0)
    half = n // 2
    parts = []
    for level, take in (("target", half), ("degree", n - half)):
        sub = pairs_df.filter(pl.col("match_level") == level)
        if sub.height:
            parts.append(sub.sample(n=min(take, sub.height), seed=seed))
    picked = pl.concat(parts)
    if picked.height < min(n, pairs_df.height):  # one level ran short: fill from the rest
        rest = pairs_df.join(picked.select("disease_id", "benefit_drug_id", "harm_drug_id"), on=["disease_id", "benefit_drug_id", "harm_drug_id"], how="anti")
        picked = pl.concat([picked, rest.sample(n=min(n - picked.height, rest.height), seed=seed)])

    def names(label: str, key: str) -> pl.DataFrame:
        return nodes_df.filter(pl.col("label") == label).select(
            pl.col("id").alias(key), pl.col("properties").str.json_path_match("$.name").alias(key + "_name")
        )

    symbols = {
        str(i): str(s)
        for i, s in nodes_df.filter(pl.col("label") == "GEN")
        .select("id", pl.col("properties").str.json_path_match("$.symbol"))
        .iter_rows()
    }
    pair_drugs = set(picked["benefit_drug_id"].to_list()) | set(picked["harm_drug_id"].to_list())
    targets = pharmacological_targets(edges_df, pair_drugs, pk_relations=pk_relations)

    def shared(b: str, h: str) -> str:
        return ", ".join(sorted(symbols.get(g, g) for g in targets.get(b, frozenset()) & targets.get(h, frozenset()))[:6])

    out = (
        picked.join(names("DIS", "disease_id"), on="disease_id", how="left")
        .join(names("DRG", "benefit_drug_id"), on="benefit_drug_id", how="left")
        .join(names("DRG", "harm_drug_id"), on="harm_drug_id", how="left")
        .with_columns(
            pl.struct("benefit_drug_id", "harm_drug_id")
            .map_elements(lambda r: shared(r["benefit_drug_id"], r["harm_drug_id"]), return_dtype=pl.Utf8)
            .alias("shared_targets")
        )
        .select(
            "disease_id",
            "disease_id_name",
            "benefit_drug_id",
            "benefit_drug_id_name",
            "harm_drug_id",
            "harm_drug_id_name",
            "match_level",
            "shared_targets",
            "degree_benefit",
            "degree_harm",
        )
        .rename(
            {
                "disease_id_name": "disease_name",
                "benefit_drug_id_name": "benefit_drug_name",
                "harm_drug_id_name": "harm_drug_name",
            }
        )
        .with_columns(pl.lit("").alias("verdict"), pl.lit("").alias("note"))
        .sort("match_level", "disease_id", "harm_drug_id")
    )
    return out


# ------------------------------------------------------------------------------ CLI


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_config_arg(p)
    p.add_argument("--sets", type=Path, default=None)
    p.add_argument("--splits", type=Path, default=None)
    p.add_argument("--train-subgraph", type=Path, default=None)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--stats-json", type=Path, default=None)
    p.add_argument("--review-csv", type=Path, default=None, help="optional 30-pair sample for A's spot check")
    p.add_argument("--split", default=None)
    p.add_argument("--tiers", type=int, nargs="+", default=None)
    p.add_argument("--max-log2-gap", type=float, default=None)
    p.add_argument("--seed", type=int, default=None)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    app_cfg = load_config(args.config) if args.config else get_config()
    mp_cfg = app_cfg.data.matched_pairs
    pc = app_cfg.paths
    sets_path = args.sets or (pc.data_dir / "harm_benefit_sets.parquet")
    splits_path = args.splits or (pc.data_dir / "splits_v1.parquet")
    train_sub = args.train_subgraph or (pc.data_dir / "train_subgraph")
    out_path = args.out or (pc.data_dir / "matched_pairs_v1.parquet")
    stats_json = args.stats_json or (pc.results_dir / "matched_pairs_stats.json")
    split = args.split or app_cfg.eval.split
    tiers = args.tiers if args.tiers is not None else [1]
    max_log2_gap = args.max_log2_gap if args.max_log2_gap is not None else mp_cfg.max_log2_gap
    seed = args.seed if args.seed is not None else mp_cfg.seed

    nodes = pl.read_parquet(train_sub / "nodes.parquet", columns=["id", "label", "properties"])
    edges = pl.read_parquet(train_sub / "edges.parquet", columns=["from", "to", "label", "relation"])
    pairs, stats = build_matched_pairs(
        pl.read_parquet(sets_path),
        pl.read_parquet(splits_path),
        edges,
        nodes,
        split=split,
        tiers=tiers,
        max_log2_gap=max_log2_gap,
        seed=seed,
        pk_relations=app_cfg.data.sets.pk_relations,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pairs.write_parquet(out_path)
    write_stats_json(stats, stats_json)
    if args.review_csv is not None:
        args.review_csv.parent.mkdir(parents=True, exist_ok=True)
        review_sample(
            pairs,
            nodes,
            edges,
            n=mp_cfg.review_sample_size,
            seed=seed,
            pk_relations=app_cfg.data.sets.pk_relations,
        ).write_csv(args.review_csv)
    for k in (
        "n_pairs",
        "n_harm_pairs_total",
        "coverage",
        "n_pairs_target_level",
        "n_pairs_degree_level",
        "degree_only_accuracy",
    ):
        print(f"{k}: {stats[k]}")
    print(f"wrote {out_path} and {stats_json}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
