"""Per-split caliper matching of benefit/harm drugs (M1.4).

Degree is the **split-local training degree**: background edges touching the drug (inverse and
drug-drug edges excluded) plus that drug's *training-partition* drug-disease labels under the
split being evaluated. A held-out drug in a cold-drug split therefore has no label degree, so test
edges never leak into the matching variable.
"""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from typing import Any, Mapping, Sequence

import numpy as np
import polars as pl

from polarity.core.schemas import HEADLINE_HARM_TIERS, HARM_TIERS, MATCHED_COLUMNS, SEVERITY_ORDER, SPLIT_NAMES

EVAL_PARTITIONS = ("val", "cal", "test")
DEGREE_BINS = ("low", "mid", "high")


def _tiebreak(seed: int, *parts: str) -> int:
    h = hashlib.sha256(("|".join(parts) + f"|{seed}").encode()).hexdigest()
    return int(h[:12], 16)


def log2deg(d: int) -> float:
    return math.log2(1 + d)


def background_degree(triples: pl.DataFrame) -> dict[str, int]:
    """Drug-agnostic degree over background edges (no inverse duplicates, no drug-drug)."""
    t = triples.filter(~pl.col("is_inverse") & ~pl.col("is_drug_drug"))
    deg = pl.concat([t.select(pl.col("head_id").alias("n")), t.select(pl.col("tail_id").alias("n"))])
    return {k: int(v) for k, v in deg.group_by("n").len().iter_rows()}


def split_local_degree(
    base_degree: Mapping[str, int], labels: pl.DataFrame, split_col: str
) -> dict[str, int]:
    """``base_degree`` + the drug's training-partition indication/contraindication labels."""
    train = labels.filter(
        (pl.col(split_col) == "train") & pl.col("tier").is_in(["indication", *HARM_TIERS])
    )
    extra = dict(train.group_by("drug_id").len().iter_rows())
    out = dict(base_degree)
    for d, n in extra.items():
        out[d] = out.get(d, 0) + int(n)
    return out


def _match_one_disease(
    benefit: Sequence[str],
    harm: Sequence[tuple[str, str]],
    deg: Mapping[str, int],
    tcount: Mapping[str, int],
    *,
    deg_caliper: float,
    target_caliper: int | None,
    seed: int,
    disease: str,
) -> list[tuple[str, str, str, float, int]]:
    """Greedy 1:1 matching; harm drugs ordered by severity, ties by hash."""
    free = set(benefit)
    out: list[tuple[str, str, str, float, int]] = []
    order = sorted(harm, key=lambda x: (SEVERITY_ORDER.index(x[1]), _tiebreak(seed, disease, x[0])))
    for h, tier in order:
        best: tuple[float, int, str] | None = None
        for b in free:
            dd = abs(log2deg(deg.get(b, 0)) - log2deg(deg.get(h, 0)))
            if dd > deg_caliper:
                continue
            td = abs(tcount.get(b, 0) - tcount.get(h, 0))
            if target_caliper is not None and td > target_caliper:
                continue
            key = (dd + 0.05 * td, _tiebreak(seed, disease, h, b), b)
            if best is None or key < best:
                best = key  # type: ignore[assignment]
        if best is not None:
            b = best[2]
            free.discard(b)
            out.append((b, h, tier, abs(log2deg(deg.get(b, 0)) - log2deg(deg.get(h, 0))),
                        abs(tcount.get(b, 0) - tcount.get(h, 0))))
    return out


def build_matched_pairs_for_split(
    labels: pl.DataFrame,
    *,
    split_name: str,
    degree: Mapping[str, int],
    target_counts: Mapping[str, int],
    drug_targets: Mapping[str, set[int]],
    disease_genes: Mapping[str, set[int]],
    rare_diseases: set[str],
    harm_tiers: frozenset[str] = HEADLINE_HARM_TIERS,
    deg_caliper: float = 0.5,
    target_caliper: int | None = 5,
    min_test_pairs: int = 500,
    seed: int = 42,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Matched pairs for one split ladder entry, with the plan's yield-fallback policy."""
    if split_name not in SPLIT_NAMES:
        raise ValueError(f"unknown split {split_name!r}")
    col = f"split_{split_name}"
    info: dict[str, Any] = {"fallbacks": []}
    attempts = [(deg_caliper, target_caliper), (deg_caliper, None), (max(deg_caliper, 1.0), None)]
    pairs: list[tuple[str, str, str, str, str, str, float, int]] = []
    used = attempts[0]
    for used in attempts:
        pairs = []
        for part in EVAL_PARTITIONS:
            sub = labels.filter(pl.col(col) == part)
            ben: dict[str, list[str]] = defaultdict(list)
            har: dict[str, list[tuple[str, str]]] = defaultdict(list)
            for drug, dis, tier in sub.select("drug_id", "disease_id", "tier").iter_rows():
                if tier == "indication":
                    ben[dis].append(drug)
                elif tier in harm_tiers:
                    har[dis].append((drug, tier))
            for dis in sorted(set(ben) & set(har)):
                for b, h, t, dd, td in _match_one_disease(
                    sorted(ben[dis]), sorted(har[dis]), degree, target_counts,
                    deg_caliper=used[0], target_caliper=used[1], seed=seed, disease=dis,
                ):
                    pairs.append((part, dis, b, h, t, dd, td))
        n_test = sum(1 for p in pairs if p[0] == "test")
        if n_test >= min_test_pairs:
            break
        if used is not attempts[-1]:
            info["fallbacks"].append(
                f"yield {n_test} < {min_test_pairs} with caliper(deg={used[0]}, targets={used[1]}); relaxing"
            )
    info["caliper_used"] = {"degree": used[0], "target_count": used[1]}
    info["n_test_pairs"] = sum(1 for p in pairs if p[0] == "test")
    info["yield_ok"] = info["n_test_pairs"] >= min_test_pairs

    # degree bins: terciles of the pair's mean log-degree within (partition)
    rows: list[dict[str, Any]] = []
    by_part: dict[str, list[float]] = defaultdict(list)
    for part, _dis, b, h, *_ in pairs:
        by_part[part].append((log2deg(degree.get(b, 0)) + log2deg(degree.get(h, 0))) / 2)
    edges = {p: np.quantile(v, [1 / 3, 2 / 3]) if v else np.array([0.0, 0.0]) for p, v in by_part.items()}
    for part, dis, b, h, tier, dd, td in pairs:
        m = (log2deg(degree.get(b, 0)) + log2deg(degree.get(h, 0))) / 2
        k = int(np.searchsorted(edges[part], m, side="right"))
        reach = bool(drug_targets.get(h, set()) & disease_genes.get(dis, set()))
        rows.append(
            {
                "pair_id": f"{split_name}:{part}:{dis}:{b}:{h}",
                "split_name": split_name,
                "split_partition": part,
                "disease_id": dis,
                "benefit_drug_id": b,
                "harm_drug_id": h,
                "degree_bin": DEGREE_BINS[min(k, 2)],
                "train_degree_diff": float(dd),
                "target_count_diff": int(td),
                "harm_tier": tier,
                "is_reachable_but_invalid": reach,
                "is_rare_disease": dis in rare_diseases,
            }
        )
    schema = {
        "pair_id": pl.Utf8, "split_name": pl.Utf8, "split_partition": pl.Utf8, "disease_id": pl.Utf8,
        "benefit_drug_id": pl.Utf8, "harm_drug_id": pl.Utf8, "degree_bin": pl.Utf8,
        "train_degree_diff": pl.Float64, "target_count_diff": pl.Int64, "harm_tier": pl.Utf8,
        "is_reachable_but_invalid": pl.Boolean, "is_rare_disease": pl.Boolean,
    }
    return pl.DataFrame(rows, schema=schema).select(MATCHED_COLUMNS), info
