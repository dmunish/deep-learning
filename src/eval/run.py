"""M5 evaluation CLI: score any validated prediction JSONL against the benefit/harm sets.

Example (Gate 2 artifacts)::

    python -m src.eval.run \\
        --predictions results/preds/degree.jsonl results/preds/kge_typed_seed42.jsonl \\
        --sets data/harm_benefit_sets.parquet --splits data/splits_v1.parquet --split test \\
        --train-edges data/train_subgraph/edges.parquet --nodes data/train_subgraph/nodes.parquet \\
        --matched-pairs data/matched_pairs_v1.parquet \\
        --harm-tiers 1 2 3 --breakdown area degree --out-csv results/eval.csv

Evaluation rules (all enforced here, not left to the caller):

* The candidate pool is the set of drugs in ``--split``. Benefit and harm sets are restricted to
  that pool, and prediction rows for drugs outside it are dropped (and counted).
* Each harm tier is evaluated separately (``tier_1`` is the headline). A pair belongs to the
  strongest tier recorded in ``harm_benefit_sets.parquet``.
* Drug degree (for the degree-matched lift) is the drug's total degree in ``--train-edges``,
  counted exactly like ``GraphBaselines.drug_degree`` in ``src/models/baselines.py``.
* ``--breakdown area`` groups diseases by ``therapeutic_areas`` (a disease with several areas
  counts in each); ``--breakdown degree`` splits eligible diseases into terciles of their degree
  in ``--train-edges``. Groups with fewer than ``--min-group-diseases`` eligible diseases are
  skipped (their bootstrap CIs are not meaningful) and listed on stderr.
* Every input file is checked with ``validate_predictions.validate_file`` first.

Output is a long-format CSV (one row per model / tier / breakdown / group / scope / metric).
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import polars as pl

from src.data.taxonomy import parse_properties
from src.eval.metrics import evaluate_predictions
from src.eval.validate_predictions import validate_file

SCOPES: tuple[str, ...] = ("normalized_recovery", "benchmark_score")
TERCILE_LABELS: tuple[str, str, str] = ("T1_low", "T2_mid", "T3_high")
CSV_FIELDS: list[str] = [
    "model",
    "tier",
    "breakdown",
    "group",
    "scope",
    "metric",
    "mean",
    "ci_lo",
    "ci_hi",
    "n_diseases",
    "n_eligible_diseases",
    "n_covered_diseases",
    "coverage",
]
HEADLINE_METRICS: tuple[str, ...] = (
    "hits_at_10",
    "polarity_auroc",
    "harm_at_10",
    "lift_at_10",
    "matched_pair_acc",
)


# --------------------------------------------------------------------------- inputs


def split_pool(splits_df: pl.DataFrame, split_name: str) -> set[str]:
    """Drug ids assigned to ``split_name``."""
    return set(
        splits_df.filter(pl.col("split") == split_name)["drug_id"].cast(pl.String).to_list()
    )


def build_eval_sets(
    sets_df: pl.DataFrame,
    pool: set[str],
    tier: int,
) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """Benefit and tier-``tier`` harm drug sets per disease, restricted to ``pool``."""
    benefit: dict[str, set[str]] = defaultdict(set)
    harm: dict[str, set[str]] = defaultdict(set)
    for dis, drg, label, t in sets_df.select(["disease_id", "drug_id", "label", "tier"]).iter_rows():
        drg = str(drg)
        if drg not in pool:
            continue
        if label == "benefit":
            benefit[str(dis)].add(drg)
        elif label == "harm" and int(t) == int(tier):
            harm[str(dis)].add(drg)
    return dict(benefit), dict(harm)


def flagged_pairs(flags_df: pl.DataFrame, column: str = "path_after_mask") -> set[tuple[str, str]]:
    """``(disease_id, drug_id)`` pairs whose ``column`` is true (``DEC-015`` phenotype-path flags)."""
    if column not in flags_df.columns:
        raise ValueError(f"flag column {column!r} not in the flags table (has {flags_df.columns})")
    sub = flags_df.filter(pl.col(column))
    return {(str(d), str(g)) for d, g in sub.select(["disease_id", "drug_id"]).iter_rows()}


def drop_flagged(
    benefit: Mapping[str, set[str]],
    harm: Mapping[str, set[str]],
    matched: Mapping[str, list[tuple[str, str]]] | None,
    flagged: set[tuple[str, str]],
) -> tuple[dict[str, set[str]], dict[str, set[str]], dict[str, list[tuple[str, str]]] | None]:
    """Remove flagged (disease, drug) pairs from the label sets and the matched pairs.

    A matched pair is dropped when either of its two (disease, drug) sides is flagged.
    """
    ben = {d: {x for x in s if (d, x) not in flagged} for d, s in benefit.items()}
    har = {d: {x for x in s if (d, x) not in flagged} for d, s in harm.items()}
    mat = None
    if matched is not None:
        mat = {
            d: [(b, h) for b, h in prs if (d, b) not in flagged and (d, h) not in flagged]
            for d, prs in matched.items()
        }
        mat = {d: v for d, v in mat.items() if v}
    return ben, har, mat


def eligible_diseases(
    benefit: Mapping[str, set[str]],
    harm: Mapping[str, set[str]],
) -> set[str]:
    return {d for d in set(benefit) & set(harm) if benefit[d] and harm[d]}


def drug_degrees_from_edges(edges_df: pl.DataFrame, pool: set[str]) -> dict[str, int]:
    """Total degree per pool drug, matching ``GraphBaselines.drug_degree`` (DRG-DRG counts twice)."""
    e = edges_df.select(["from", "to", "label"])
    out = (
        e.filter(pl.col("label").str.starts_with("DRG-"))
        .select(pl.col("from").alias("node"))
        .vstack(e.filter(pl.col("label").str.ends_with("-DRG")).select(pl.col("to").alias("node")))
        .group_by("node")
        .len()
    )
    counts = {str(n): int(c) for n, c in out.iter_rows()}
    return {d: counts.get(d, 0) for d in pool}


def disease_degrees_from_edges(edges_df: pl.DataFrame, diseases: set[str]) -> dict[str, int]:
    """Total degree per disease in the (training) subgraph."""
    e = edges_df.select(["from", "to", "label"])
    out = (
        e.filter(pl.col("label").str.starts_with("DIS-"))
        .select(pl.col("from").alias("node"))
        .vstack(e.filter(pl.col("label").str.ends_with("-DIS")).select(pl.col("to").alias("node")))
        .group_by("node")
        .len()
    )
    counts = {str(n): int(c) for n, c in out.iter_rows()}
    return {d: counts.get(d, 0) for d in diseases}


def disease_areas(nodes_df: pl.DataFrame, diseases: set[str]) -> dict[str, list[str]]:
    """``therapeutic_areas`` codes per disease (empty list when missing)."""
    areas: dict[str, list[str]] = {}
    sub = nodes_df.filter(pl.col("label") == "DIS").select(["id", "properties"])
    for node_id, props in sub.iter_rows():
        node_id = str(node_id)
        if node_id not in diseases:
            continue
        ta = parse_properties(props).get("therapeutic_areas")
        areas[node_id] = [str(a) for a in ta] if isinstance(ta, list) else []
    return areas


def degree_terciles(degrees: Mapping[str, int], diseases: Sequence[str]) -> dict[str, str]:
    """Value-based terciles: diseases with equal degree always share a group."""
    if not diseases:
        return {}
    vals = np.array([degrees.get(d, 0) for d in diseases], dtype=np.float64)
    cut1, cut2 = np.quantile(vals, [1 / 3, 2 / 3])
    out: dict[str, str] = {}
    for d, v in zip(diseases, vals):
        out[d] = TERCILE_LABELS[0] if v <= cut1 else (TERCILE_LABELS[1] if v <= cut2 else TERCILE_LABELS[2])
    return out


def matched_pairs_for_tier(
    matched_df: pl.DataFrame | None,
    pool: set[str],
    tier: int,
) -> dict[str, list[tuple[str, str]]] | None:
    """Matched (benefit, harm) pairs for ``tier``, both drugs inside ``pool``."""
    if matched_df is None or matched_df.height == 0:
        return None
    df = matched_df
    if "tier" in df.columns:
        df = df.filter(pl.col("tier") == int(tier))
    out: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for dis, b, h in df.select(["disease_id", "benefit_drug_id", "harm_drug_id"]).iter_rows():
        if str(b) in pool and str(h) in pool:
            out[str(dis)].append((str(b), str(h)))
    return dict(out) if out else None


# ------------------------------------------------------------------------ evaluation


def _result_rows(
    model: str,
    tier: int,
    breakdown: str,
    group: str,
    res: Mapping[str, Any],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for scope in SCOPES:
        for metric, vals in res[scope].items():
            rows.append(
                {
                    "model": model,
                    "tier": f"tier_{tier}",
                    "breakdown": breakdown,
                    "group": group,
                    "scope": scope,
                    "metric": metric,
                    "mean": vals["mean"],
                    "ci_lo": vals["ci_lo"],
                    "ci_hi": vals["ci_hi"],
                    "n_diseases": vals["n"],
                    "n_eligible_diseases": res["n_eligible_diseases"],
                    "n_covered_diseases": res["n_covered_diseases"],
                    "coverage": res["coverage"],
                }
            )
    return rows


def evaluate_model(
    model: str,
    preds_df: pl.DataFrame,
    *,
    tier: int,
    benefit: Mapping[str, set[str]],
    harm: Mapping[str, set[str]],
    drug_degrees: Mapping[str, int],
    matched_by_dis: Mapping[str, list[tuple[str, str]]] | None,
    groups: Mapping[str, Mapping[str, set[str]]],
    min_group_diseases: int,
    n_draws: int,
    n_boot: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Rows for one model and tier: ``overall`` plus every requested breakdown.

    ``groups`` maps a breakdown name to ``{group label: set of disease ids}``. Returns the rows
    and a list of human-readable notes about skipped groups.
    """
    eligible = eligible_diseases(benefit, harm)
    rows: list[dict[str, Any]] = []
    notes: list[str] = []
    if not eligible:
        notes.append(f"{model} tier_{tier}: no eligible diseases (benefit and harm both non-empty); skipped")
        return rows, notes

    def run(dis_subset: set[str], breakdown: str, group: str) -> None:
        sub_b = {d: set(benefit[d]) for d in dis_subset}
        sub_h = {d: set(harm[d]) for d in dis_subset}
        sub_m = (
            {d: matched_by_dis[d] for d in dis_subset if d in matched_by_dis}
            if matched_by_dis is not None
            else None
        )
        sub_preds = preds_df.filter(pl.col("disease_id").is_in(sorted(dis_subset)))
        res = evaluate_predictions(
            preds_df=sub_preds,
            benefit_by_disease=sub_b,
            harm_by_disease=sub_h,
            drug_degrees=dict(drug_degrees),
            matched_pairs_by_disease=sub_m or None,
            n_draws=n_draws,
            n_boot=n_boot,
            seed=seed,
        )
        rows.extend(_result_rows(model, tier, breakdown, group, res))

    run(eligible, "overall", "all")
    for breakdown, by_group in groups.items():
        for group in sorted(by_group):
            members = by_group[group] & eligible
            if len(members) < min_group_diseases:
                notes.append(
                    f"{model} tier_{tier} {breakdown}={group}: {len(members)} eligible diseases "
                    f"(< {min_group_diseases}); skipped"
                )
                continue
            run(members, breakdown, group)
    return rows, notes


def evaluate_files(
    pred_paths: Sequence[Path],
    sets_df: pl.DataFrame,
    splits_df: pl.DataFrame,
    train_edges_df: pl.DataFrame,
    *,
    split_name: str = "test",
    nodes_df: pl.DataFrame | None = None,
    matched_pairs_df: pl.DataFrame | None = None,
    harm_tiers: Sequence[int] = (1,),
    breakdowns: Sequence[str] = (),
    min_group_diseases: int = 5,
    n_draws: int = 100,
    n_boot: int = 1000,
    seed: int = 42,
    exclude_pairs: set[tuple[str, str]] | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Validate and evaluate prediction files; returns ``(csv_rows, notes)``.

    ``exclude_pairs`` (``DEC-015`` part 2): (disease, drug) pairs removed from the label sets, the
    matched pairs and the prediction rows before scoring (the "without flagged pairs" variant).

    Raises ``ValueError`` if any file fails schema validation, or if ``--breakdown area`` is
    requested without ``nodes_df``.
    """
    pool = split_pool(splits_df, split_name)
    if not pool:
        raise ValueError(f"Split {split_name!r} has no drugs in the splits table.")
    if "area" in breakdowns and nodes_df is None:
        raise ValueError("--breakdown area needs --nodes (disease properties with therapeutic_areas).")

    degrees = drug_degrees_from_edges(train_edges_df, pool)
    notes: list[str] = []
    rows: list[dict[str, Any]] = []

    # Validate everything up front so a bad file never produces partial output.
    for path in pred_paths:
        errs, _ = validate_file(path, candidate_pool=None, strict_pool=False)
        if errs:
            raise ValueError(f"{path} failed schema validation: {errs[:5]}")

    for path in pred_paths:
        all_preds = pl.read_ndjson(path)
        in_pool = all_preds.filter(pl.col("drug_id").is_in(sorted(pool)))
        dropped = all_preds.height - in_pool.height
        if dropped:
            notes.append(f"{path.name}: dropped {dropped} of {all_preds.height} rows (drug not in the {split_name} pool)")

        for model in sorted(set(in_pool["model_name"].to_list())):
            model_preds = in_pool.filter(pl.col("model_name") == model).select(["disease_id", "drug_id", "score"])
            if exclude_pairs:
                ex = pl.DataFrame(
                    {"disease_id": [d for d, _ in exclude_pairs], "drug_id": [g for _, g in exclude_pairs]},
                    schema={"disease_id": pl.String, "drug_id": pl.String},
                )
                model_preds = model_preds.join(ex, on=["disease_id", "drug_id"], how="anti")
            for tier in harm_tiers:
                benefit, harm = build_eval_sets(sets_df, pool, tier)
                matched_t = matched_pairs_for_tier(matched_pairs_df, pool, tier)
                if exclude_pairs:
                    benefit, harm, matched_t = drop_flagged(benefit, harm, matched_t, exclude_pairs)
                elig = eligible_diseases(benefit, harm)

                groups: dict[str, dict[str, set[str]]] = {}
                if "area" in breakdowns and nodes_df is not None:
                    by_area: dict[str, set[str]] = defaultdict(set)
                    for dis, codes in disease_areas(nodes_df, elig).items():
                        for code in codes:
                            by_area[code].add(dis)
                    groups["area"] = dict(by_area)
                if "degree" in breakdowns:
                    dis_deg = disease_degrees_from_edges(train_edges_df, elig)
                    by_tercile: dict[str, set[str]] = defaultdict(set)
                    for dis, label in degree_terciles(dis_deg, sorted(elig)).items():
                        by_tercile[label].add(dis)
                    groups["degree"] = dict(by_tercile)

                m_rows, m_notes = evaluate_model(
                    model,
                    model_preds,
                    tier=tier,
                    benefit=benefit,
                    harm=harm,
                    drug_degrees=degrees,
                    matched_by_dis=matched_t,
                    groups=groups,
                    min_group_diseases=min_group_diseases,
                    n_draws=n_draws,
                    n_boot=n_boot,
                    seed=seed,
                )
                rows.extend(m_rows)
                notes.extend(m_notes)
    return rows, notes


# ------------------------------------------------------------------------------ CLI


def write_csv(rows: Sequence[Mapping[str, Any]], out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _fmt(x: Any) -> str:
    return "  n/a " if x is None else f"{x:6.3f}"


def print_summary(rows: Sequence[Mapping[str, Any]]) -> None:
    """Compact overall / normalized-recovery table on stdout."""
    overall = [r for r in rows if r["breakdown"] == "overall" and r["scope"] == "normalized_recovery"]
    if not overall:
        return
    header = f"{'model':<28}{'tier':<8}{'cover':>7}" + "".join(f"{m:>18}" for m in HEADLINE_METRICS)
    print(header)
    print("-" * len(header))
    keys = sorted({(r["model"], r["tier"]) for r in overall})
    for model, tier in keys:
        sel = {r["metric"]: r for r in overall if r["model"] == model and r["tier"] == tier}
        cover = next(iter(sel.values()))["coverage"]
        cells = "".join(f"{_fmt(sel[m]['mean']):>18}" if m in sel else f"{'':>18}" for m in HEADLINE_METRICS)
        print(f"{model:<28}{tier:<8}{cover:>7.2f}{cells}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Evaluate prediction JSONL files (M5).")
    p.add_argument("--predictions", nargs="+", type=Path, required=True, help="Prediction JSONL file(s) (M3 schema).")
    p.add_argument("--sets", type=Path, required=True, help="data/harm_benefit_sets.parquet")
    p.add_argument("--splits", type=Path, required=True, help="data/splits_v1.parquet (drug_id, split)")
    p.add_argument("--split", choices=["train", "cal", "test"], default="test")
    p.add_argument("--train-edges", type=Path, required=True, help="train_subgraph/edges.parquet (drug and disease degrees)")
    p.add_argument("--nodes", type=Path, default=None, help="train_subgraph/nodes.parquet (needed for --breakdown area)")
    p.add_argument("--matched-pairs", type=Path, default=None, help="data/matched_pairs_v1.parquet")
    p.add_argument("--harm-tiers", type=int, nargs="+", default=[1], help="Harm tiers to evaluate separately (default: 1).")
    p.add_argument("--breakdown", nargs="*", choices=["area", "degree"], default=[], help="Extra breakdowns.")
    p.add_argument("--min-group-diseases", type=int, default=5, help="Skip breakdown groups smaller than this.")
    p.add_argument("--n-draws", type=int, default=100)
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--exclude-flagged",
        type=Path,
        default=None,
        help="data/phenotype_path_flags_v1.parquet: drop the flagged (disease, drug) pairs (DEC-015 part 2).",
    )
    p.add_argument("--flag-column", default="path_after_mask", help="Boolean column of the flags table to exclude on.")
    p.add_argument("--out-csv", type=Path, default=Path("results/eval.csv"))
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        exclude = (
            flagged_pairs(pl.read_parquet(args.exclude_flagged), args.flag_column) if args.exclude_flagged else None
        )
        rows, notes = evaluate_files(
            args.predictions,
            pl.read_parquet(args.sets),
            pl.read_parquet(args.splits),
            pl.read_parquet(args.train_edges),
            split_name=args.split,
            nodes_df=pl.read_parquet(args.nodes) if args.nodes else None,
            matched_pairs_df=pl.read_parquet(args.matched_pairs) if args.matched_pairs else None,
            harm_tiers=args.harm_tiers,
            breakdowns=args.breakdown,
            min_group_diseases=args.min_group_diseases,
            n_draws=args.n_draws,
            n_boot=args.n_boot,
            seed=args.seed,
            exclude_pairs=exclude,
        )
    except ValueError as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 1

    for note in notes:
        print(f"[note] {note}", file=sys.stderr)
    if not rows:
        print("[FAIL] nothing was evaluated (no eligible diseases for the chosen split/tiers).", file=sys.stderr)
        return 1
    write_csv(rows, args.out_csv)
    print_summary(rows)
    print(f"\nWrote {len(rows)} rows to {args.out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
