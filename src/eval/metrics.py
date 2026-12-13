from __future__ import annotations

from collections import defaultdict
from typing import Iterable

import numpy as np
import polars as pl


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """1-based average ranks (handles ties cleanly without scipy)."""
    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    n = len(values)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def rank_drugs(scores_by_drug: dict[str, float], rng: np.random.Generator) -> list[str]:
    """Sort drugs high-to-low, breaking score ties randomly but reproducibly."""
    items = list(scores_by_drug.items())
    if len(items) > 1:
        perm = rng.permutation(len(items))
        items = [items[i] for i in perm]
    items.sort(key=lambda kv: kv[1], reverse=True)
    return [drug_id for drug_id, _ in items]


def hits_at_k(ranked_drugs: list[str], benefit_set: set[str], k: int = 10) -> float | None:
    if not benefit_set or not ranked_drugs:
        return None
    top_k = set(ranked_drugs[:k])
    return len(top_k & benefit_set) / len(benefit_set)


def harm_at_k(ranked_drugs: list[str], harm_set: set[str], k: int = 10) -> float | None:
    if not ranked_drugs:
        return None
    denom = min(k, len(ranked_drugs))
    return len(set(ranked_drugs[:k]) & harm_set) / denom


def polarity_auroc(
    scores_by_drug: dict[str, float],
    benefit_set: set[str],
    harm_set: set[str],
) -> float | None:
    b_scores = [scores_by_drug[d] for d in benefit_set if d in scores_by_drug]
    h_scores = [scores_by_drug[d] for d in harm_set if d in scores_by_drug]
    n_b, n_h = len(b_scores), len(h_scores)
    if n_b == 0 or n_h == 0:
        return None

    combined = np.array(b_scores + h_scores, dtype=np.float64)
    ranks = _average_ranks(combined)
    sum_b = ranks[:n_b].sum()
    return float((sum_b - n_b * (n_b + 1) / 2.0) / (n_b * n_h))


def matched_pair_accuracy(
    scores_by_drug: dict[str, float],
    pairs: Iterable[tuple[str, str]],
) -> float | None:
    wins = 0.0
    total = 0
    for b_id, h_id in pairs:
        if b_id in scores_by_drug and h_id in scores_by_drug:
            sb, sh = scores_by_drug[b_id], scores_by_drug[h_id]
            wins += 1.0 if sb > sh else (0.5 if sb == sh else 0.0)
            total += 1
    return (wins / total) if total > 0 else None


def expected_random_harm_at_k(
    top_k_drugs: list[str],
    harm_set: set[str],
    drug_to_bin: dict[str, int],
    bin_to_drugs: dict[int, list[str]],
    n_draws: int = 100,
    rng: np.random.Generator | None = None,
) -> float | None:
    """Average Harm@k across n_draws of random drugs matched to top_k degree bins."""
    if not top_k_drugs or not drug_to_bin:
        return None
    if rng is None:
        rng = np.random.default_rng(42)

    bin_counts: dict[int, int] = defaultdict(int)
    for d in top_k_drugs:
        if d in drug_to_bin:
            bin_counts[drug_to_bin[d]] += 1
    if not bin_counts:
        return None

    harm_rates = []
    for _ in range(n_draws):
        sampled: list[str] = []
        for b, cnt in bin_counts.items():
            pool = bin_to_drugs.get(b, [])
            if not pool:
                continue
            take = min(cnt, len(pool))
            idx = rng.choice(len(pool), size=take, replace=False)
            sampled.extend(pool[i] for i in idx)
        if sampled:
            harm_rates.append(sum(1 for d in sampled if d in harm_set) / len(sampled))

    return float(np.mean(harm_rates)) if harm_rates else None


def make_degree_bins(
    drug_degrees: dict[str, int],
    n_bins: int = 5,
) -> tuple[dict[str, int], dict[int, list[str]]]:
    """Assign each drug to a quantile degree bin."""
    if not drug_degrees:
        return {}, {}
    drugs = list(drug_degrees.keys())
    degs = np.array([drug_degrees[d] for d in drugs], dtype=np.float64)
    edges = np.quantile(degs, np.linspace(0, 1, n_bins + 1))
    # Interior edges only so extremes fall into bin 0 and n_bins-1
    bins = np.searchsorted(edges[1:-1], degs, side="right")

    drug_to_bin: dict[str, int] = {}
    bin_to_drugs: dict[int, list[str]] = defaultdict(list)
    for d, b in zip(drugs, bins):
        b_int = int(b)
        drug_to_bin[d] = b_int
        bin_to_drugs[b_int].append(d)
    return drug_to_bin, dict(bin_to_drugs)


def bootstrap_ci(
    values: list[float],
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float | None, float | None, float | None]:
    if not values:
        return None, None, None
    arr = np.array(values, dtype=np.float64)
    mean = float(arr.mean())
    if len(arr) < 2:
        return mean, mean, mean
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    boot_means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return mean, float(lo), float(hi)


METRIC_NAMES: tuple[str, ...] = (
    "hits_at_10",
    "polarity_auroc",
    "harm_at_10",
    "harm_at_20",
    "lift_at_10",
    "matched_pair_acc",
)


def _score_single_disease(
    dis_id: str,
    scores: dict[str, float] | None,
    b_set: set[str],
    h_set: set[str],
    pairs: list[tuple[str, str]],
    *,
    pool_size: int,
    drug_to_bin: dict[str, int],
    bin_to_drugs: dict[int, list[str]],
    n_draws: int,
    rng: np.random.Generator,
    has_matched_entry: bool,
) -> tuple[bool, dict[str, float | None], dict[str, float]]:
    """Compute covered row values and benchmark-score fallbacks for one disease."""
    chance_harm = len(h_set) / pool_size
    chance_hits_10 = min(10, pool_size) / pool_size
    fallbacks: dict[str, float] = {
        "hits_at_10": chance_hits_10,
        "polarity_auroc": 0.5,
        "harm_at_10": chance_harm,
        "harm_at_20": chance_harm,
        "lift_at_10": 1.0,
        "matched_pair_acc": 0.5,
    }
    if not scores:
        return False, {}, fallbacks

    ranked = rank_drugs(scores, rng)
    h10 = hits_at_k(ranked, b_set, 10)
    auroc = polarity_auroc(scores, b_set, h_set)
    hm10 = harm_at_k(ranked, h_set, 10)
    hm20 = harm_at_k(ranked, h_set, 20)
    exp10 = expected_random_harm_at_k(
        ranked[:10], h_set, drug_to_bin, bin_to_drugs, n_draws=n_draws, rng=rng
    )
    lift10 = (hm10 / exp10) if (hm10 is not None and exp10 is not None and exp10 > 0) else None
    mp_acc = matched_pair_accuracy(scores, pairs) if pairs else None
    row: dict[str, float | None] = {
        "hits_at_10": h10,
        "polarity_auroc": auroc,
        "harm_at_10": hm10,
        "harm_at_20": hm20,
        "lift_at_10": lift10,
        "matched_pair_acc": mp_acc,
    }
    return True, row, fallbacks


def evaluate_predictions(
    preds_df: pl.DataFrame,
    benefit_by_disease: dict[str, set[str]],
    harm_by_disease: dict[str, set[str]],
    drug_degrees: dict[str, int],
    matched_pairs_by_disease: dict[str, list[tuple[str, str]]] | None = None,
    n_degree_bins: int = 5,
    n_draws: int = 100,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    """Compute per-disease metrics, Normalized Recovery, Benchmark Score, and CIs."""
    eligible = sorted(d for d in (set(benefit_by_disease) & set(harm_by_disease)) if benefit_by_disease[d] and harm_by_disease[d])
    if not eligible:
        raise ValueError("No eligible diseases with both benefit and harm drugs.")

    rng = np.random.default_rng(seed)
    drug_to_bin, bin_to_drugs = make_degree_bins(drug_degrees, n_bins=n_degree_bins)
    pool_size = max(1, len(drug_degrees))

    preds_by_dis: dict[str, dict[str, float]] = {}
    for (dis_id,), grp in preds_df.group_by(["disease_id"]):
        preds_by_dis[str(dis_id)] = dict(zip(grp["drug_id"].to_list(), grp["score"].to_list()))

    covered_vals: dict[str, list[float]] = {m: [] for m in METRIC_NAMES}
    bench_vals: dict[str, list[float]] = {m: [] for m in METRIC_NAMES}
    covered_count = 0

    for dis_id in eligible:
        has_pairs = bool(matched_pairs_by_disease and dis_id in matched_pairs_by_disease)
        covered, row, fallbacks = _score_single_disease(
            dis_id,
            preds_by_dis.get(dis_id),
            benefit_by_disease[dis_id],
            harm_by_disease[dis_id],
            (matched_pairs_by_disease or {}).get(dis_id, []),
            pool_size=pool_size,
            drug_to_bin=drug_to_bin,
            bin_to_drugs=bin_to_drugs,
            n_draws=n_draws,
            rng=rng,
            has_matched_entry=has_pairs,
        )
        if covered:
            covered_count += 1
            for m in METRIC_NAMES:
                val = row[m]
                if val is not None:
                    covered_vals[m].append(val)
                    bench_vals[m].append(val)
                elif m != "matched_pair_acc" or has_pairs:
                    bench_vals[m].append(fallbacks[m])
        else:
            for m in METRIC_NAMES:
                if m != "matched_pair_acc" or has_pairs:
                    bench_vals[m].append(fallbacks[m])

    results: dict = {
        "n_eligible_diseases": len(eligible),
        "n_covered_diseases": covered_count,
        "coverage": covered_count / len(eligible),
        "normalized_recovery": {},
        "benchmark_score": {},
    }
    for m in METRIC_NAMES:
        mean_r, lo_r, hi_r = bootstrap_ci(covered_vals[m], n_boot=n_boot, seed=seed)
        mean_b, lo_b, hi_b = bootstrap_ci(bench_vals[m], n_boot=n_boot, seed=seed)
        results["normalized_recovery"][m] = {"mean": mean_r, "ci_lo": lo_r, "ci_hi": hi_r, "n": len(covered_vals[m])}
        results["benchmark_score"][m] = {"mean": mean_b, "ci_lo": lo_b, "ci_hi": hi_b, "n": len(bench_vals[m])}

    return results
