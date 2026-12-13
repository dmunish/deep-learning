"""Gate-2 evaluation target loader and DRG-DIS leakage guard (M6/M8/M9).

Bridges Stage 2 Parquet artifacts (`harm_benefit_sets.parquet` and `splits_v1.parquet`)
with Stage 3 model runners (`baselines.py`, `kge/train.py`, `txgnn/infer.py`, and
`run_inference.py`), while verifying zero `DRG-DIS` leakage for held-out drugs.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


def load_id_list(path: Path) -> list[str]:
    """Load non-empty stripped IDs from a newline-delimited `.txt` file."""
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_id_list(ids: Sequence[str], path: Path) -> None:
    """Write deterministic newline-delimited IDs to `path`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    content = "\n".join(ids) + ("\n" if ids else "")
    path.write_text(content, encoding="utf-8")


def extract_targets_from_records(
    set_rows: Iterable[Mapping[str, object]],
    split_rows: Iterable[Mapping[str, object]],
    *,
    split_name: str = "test",
    min_benefit: int = 1,
    min_harm: int = 1,
    harm_tiers: Sequence[int] = (1,),
) -> tuple[list[str], list[str]]:
    """Extract sorted `(eligible_diseases, candidate_drugs)` for `split_name`.

    A disease is eligible if it has at least `min_benefit` benefit drugs and at
    least `min_harm` harm drugs (in `harm_tiers`) within `candidate_drugs`.
    """
    candidate_drugs = sorted(
        {
            str(r["drug_id"])
            for r in split_rows
            if str(r.get("split", "")).strip() == split_name
        }
    )
    pool_set = set(candidate_drugs)
    allowed_tiers = set(harm_tiers)

    benefit_by_dis: dict[str, set[str]] = defaultdict(set)
    harm_by_dis: dict[str, set[str]] = defaultdict(set)

    for row in set_rows:
        dis_id = str(row["disease_id"])
        drg_id = str(row["drug_id"])
        if drg_id not in pool_set:
            continue
        label = str(row["label"]).strip().lower()
        tier = int(row["tier"])  # type: ignore[arg-type]
        if label == "benefit":
            benefit_by_dis[dis_id].add(drg_id)
        elif label == "harm" and tier in allowed_tiers:
            harm_by_dis[dis_id].add(drg_id)

    eligible_diseases = sorted(
        dis_id
        for dis_id in (set(benefit_by_dis) & set(harm_by_dis))
        if len(benefit_by_dis[dis_id]) >= min_benefit and len(harm_by_dis[dis_id]) >= min_harm
    )
    return eligible_diseases, candidate_drugs


def group_sets_by_disease(
    sets_df: Any,
    *,
    pool: set[str] | None = None,
    harm_tiers: Sequence[int] = (1,),
) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """Group benefit and selected-tier harm drug IDs per disease, optionally filtered to ``pool``."""
    allowed_tiers = {int(t) for t in harm_tiers}
    benefit: dict[str, set[str]] = defaultdict(set)
    harm: dict[str, set[str]] = defaultdict(set)
    for dis, drg, label, tier in sets_df.select(["disease_id", "drug_id", "label", "tier"]).iter_rows():
        drg_s = str(drg)
        if pool is not None and drg_s not in pool:
            continue
        dis_s = str(dis)
        lbl = str(label).strip().lower()
        if lbl == "benefit":
            benefit[dis_s].add(drg_s)
        elif lbl == "harm" and int(tier) in allowed_tiers:
            harm[dis_s].add(drg_s)
    return dict(benefit), dict(harm)


def load_targets_from_parquet(
    sets_path: Path,
    splits_path: Path,
    *,
    split_name: str = "test",
    min_benefit: int = 1,
    min_harm: int = 1,
    harm_tiers: Sequence[int] = (1,),
) -> tuple[list[str], list[str]]:
    """Load `(eligible_diseases, candidate_drugs)` directly from Stage 2 Parquet tables."""
    try:
        import polars as pl
    except ImportError as exc:
        raise RuntimeError("polars is required to read Stage 2 Parquet files.") from exc

    sets_df = pl.read_parquet(sets_path).select(["disease_id", "drug_id", "label", "tier"])
    splits_df = pl.read_parquet(splits_path).select(["drug_id", "split"])
    return extract_targets_from_records(
        sets_df.iter_rows(named=True),
        splits_df.iter_rows(named=True),
        split_name=split_name,
        min_benefit=min_benefit,
        min_harm=min_harm,
        harm_tiers=harm_tiers,
    )


def find_drg_dis_leakage(
    edges: Iterable[Mapping[str, object]],
    held_out_drugs: set[str],
) -> list[tuple[str, str]]:
    """Return any `(drug_id, disease_id)` `DRG-DIS` edges involving `held_out_drugs`."""
    leaks: list[tuple[str, str]] = []
    for row in edges:
        if str(row.get("label", "")) != "DRG-DIS":
            continue
        src = str(row["from"])
        dst = str(row["to"])
        if src in held_out_drugs:
            leaks.append((src, dst))
        elif dst in held_out_drugs:
            leaks.append((dst, src))
    return leaks


def assert_no_drg_dis_leakage(
    edges: Iterable[Mapping[str, object]],
    held_out_drugs: set[str],
) -> None:
    """Fail fast if any held-out `cal`/`test` drug retains a `DRG-DIS` edge in `train_subgraph`."""
    leaks = find_drg_dis_leakage(edges, held_out_drugs)
    if leaks:
        sample = ", ".join(f"{drg}->{dis}" for drg, dis in leaks[:5])
        raise ValueError(
            f"DRG-DIS leakage detected: {len(leaks)} edge(s) involve held-out drugs (e.g. {sample})."
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export Gate-2 eligible diseases & candidate pool for Stage 3.")
    parser.add_argument("--sets", type=Path, required=True, help="Path to data/harm_benefit_sets.parquet")
    parser.add_argument("--splits", type=Path, required=True, help="Path to data/splits_v1.parquet")
    parser.add_argument("--split", choices=["train", "cal", "test"], default="test")
    parser.add_argument("--min-benefit", type=int, default=1)
    parser.add_argument("--min-harm", type=int, default=1)
    parser.add_argument("--harm-tiers", type=int, nargs="+", default=[1])
    parser.add_argument("--out-diseases", type=Path, required=True)
    parser.add_argument("--out-pool", type=Path, required=True)
    parser.add_argument("--check-train-edges", type=Path, default=None, help="Optional train_subgraph/edges.parquet")
    args = parser.parse_args(argv)

    diseases, pool = load_targets_from_parquet(
        args.sets,
        args.splits,
        split_name=args.split,
        min_benefit=args.min_benefit,
        min_harm=args.min_harm,
        harm_tiers=args.harm_tiers,
    )

    if args.check_train_edges is not None:
        import polars as pl

        splits_df = pl.read_parquet(args.splits)
        held_out = set(
            splits_df.filter(pl.col("split").is_in(["cal", "test"]))["drug_id"].cast(pl.String).to_list()
        )
        train_drg_dis = pl.scan_parquet(args.check_train_edges).filter(pl.col("label") == "DRG-DIS").collect()
        assert_no_drg_dis_leakage(train_drg_dis.iter_rows(named=True), held_out)

    write_id_list(diseases, args.out_diseases)
    write_id_list(pool, args.out_pool)
    print(f"Exported {len(diseases)} eligible {args.split} diseases and {len(pool)} candidate drugs.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
