"""Common-support evaluation harness for the benchmark (M3.1).

Scores are ``{disease_id: {drug_id: score}}`` (higher = more likely to treat). A drug a model
cannot score is *absent*, never ``0``; coverage is reported next to every metric. Per-disease
metric values are returned so ``stats.py`` can bootstrap over diseases.

Metrics (all macro-averaged over diseases with at least one benefit and one harm drug unless noted):
filtered ``Hits@10`` and ``MRR`` (other known benefit drugs removed from the ranking), ``Harm@10``,
ordinal harm penalty at 10 (fixed weights 3/2/1), ``Polarity AUROC``, matched-pair accuracy,
AUPRC and F1 per harm tier (thresholds fit strictly on ``cal``), and confusion matrices.
``dual_polarity_overlap`` and ``unknown`` pairs never enter any denominator.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import polars as pl

from polarity.core.schemas import HARM_TIERS, HARM_WEIGHTS, HEADLINE_HARM_TIERS

Scores = Mapping[str, Mapping[str, float]]
K = 10


# ----------------------------------------------------------------------------- primitives


def _ranks_desc(values: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """1-based ranks, highest score first; ties broken by a seeded random permutation."""
    order = np.lexsort((rng.random(len(values)), -values))
    ranks = np.empty(len(values), dtype=np.int64)
    ranks[order] = np.arange(1, len(values) + 1)
    return ranks


def auroc(pos: np.ndarray, neg: np.ndarray) -> float | None:
    """Mann-Whitney AUROC with average-rank tie handling; ``None`` if either side is empty."""
    if len(pos) == 0 or len(neg) == 0:
        return None
    allv = np.concatenate([pos, neg])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv))
    sorted_v = allv[order]
    i = 0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and sorted_v[j + 1] == sorted_v[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2 + 1
        i = j + 1
    u = ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2
    return float(u / (len(pos) * len(neg)))


def auprc(y_true: np.ndarray, score: np.ndarray) -> float | None:
    """Average precision (step-wise); ``None`` without positives."""
    if y_true.sum() == 0:
        return None
    order = np.argsort(-score, kind="mergesort")
    y = y_true[order]
    tp = np.cumsum(y)
    precision = tp / np.arange(1, len(y) + 1)
    return float((precision * y).sum() / y.sum())


def best_f1_threshold(y_true: np.ndarray, score: np.ndarray) -> float | None:
    """Threshold maximising F1 for ``score >= thr`` -> positive."""
    if len(y_true) == 0 or y_true.sum() == 0:
        return None
    best, thr = -1.0, None
    for t in np.unique(score):
        pred = score >= t
        tp = float((pred & (y_true == 1)).sum())
        fp = float((pred & (y_true == 0)).sum())
        fn = float(((~pred) & (y_true == 1)).sum())
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        if f1 > best:
            best, thr = f1, float(t)
    return thr


def confusion(y_true: np.ndarray, score: np.ndarray, thr: float) -> dict[str, int]:
    pred = score >= thr
    return {
        "tp": int((pred & (y_true == 1)).sum()), "fp": int((pred & (y_true == 0)).sum()),
        "fn": int(((~pred) & (y_true == 1)).sum()), "tn": int(((~pred) & (y_true == 0)).sum()),
    }


def f1_from_confusion(c: Mapping[str, int]) -> float:
    d = 2 * c["tp"] + c["fp"] + c["fn"]
    return 2 * c["tp"] / d if d else 0.0


# ----------------------------------------------------------------------------- label views


@dataclass
class EvalSet:
    """Benefit and harm drugs per disease for one (split, partition)."""

    benefit: dict[str, set[str]]
    harm: dict[str, dict[str, str]]  # disease -> drug -> tier
    pool: set[str]  # candidate drugs (all labelled drugs in the partition)
    split_name: str
    partition: str
    matched: pl.DataFrame
    diseases: list[str] = field(default_factory=list)

    @property
    def n_pairs(self) -> int:
        return int(self.matched.height)


def make_eval_set(
    labels: pl.DataFrame,
    matched: pl.DataFrame,
    split_name: str,
    partition: str,
    *,
    harm_tiers: Iterable[str] = HEADLINE_HARM_TIERS,
) -> EvalSet:
    col = f"split_{split_name}"
    harm_tiers = set(harm_tiers)
    sub = labels.filter(pl.col(col) == partition)
    benefit: dict[str, set[str]] = defaultdict(set)
    harm: dict[str, dict[str, str]] = defaultdict(dict)
    for drug, dis, tier in sub.select("drug_id", "disease_id", "tier").iter_rows():
        if tier == "indication":
            benefit[dis].add(drug)
        elif tier in harm_tiers:
            harm[dis][drug] = tier
    pool = set(sub["drug_id"].to_list())
    m = matched.filter((pl.col("split_name") == split_name) & (pl.col("split_partition") == partition))
    diseases = sorted(set(benefit) & set(harm))
    return EvalSet(dict(benefit), dict(harm), pool, split_name, partition, m, diseases)


def common_support(*score_sets: Scores) -> list[dict[str, dict[str, float]]]:
    """Restrict every model to the (disease, drug) cells *all* models scored."""
    if not score_sets:
        return []
    diseases = set.intersection(*(set(s) for s in score_sets))
    out: list[dict[str, dict[str, float]]] = [dict() for _ in score_sets]
    for dis in diseases:
        drugs = set.intersection(*(set(s[dis]) for s in score_sets))
        if drugs:
            for o, s in zip(out, score_sets):
                o[dis] = {d: s[dis][d] for d in drugs}
    return out


# ----------------------------------------------------------------------------- per-disease metrics


def per_disease_metrics(
    scores: Scores, ev: EvalSet, *, seed: int = 42, k: int = K
) -> dict[str, dict[str, float]]:
    """``{metric: {disease: value}}`` for every scorable disease in ``ev``."""
    rng = np.random.default_rng(seed)
    out: dict[str, dict[str, float]] = defaultdict(dict)
    for dis in ev.diseases:
        s = scores.get(dis)
        if not s:
            continue
        ben = {d for d in ev.benefit[dis] if d in s}
        har = {d: t for d, t in ev.harm[dis].items() if d in s}
        if not ben or not har:
            continue
        # polarity AUROC: benefit above harm
        a = auroc(np.array([s[d] for d in ben]), np.array([s[d] for d in har]))
        if a is not None:
            out["polarity_auroc"][dis] = a
        # filtered ranking over the scored candidate pool (other benefit drugs removed per target)
        cand = sorted(d for d in s if d in ev.pool)
        vals = np.array([s[d] for d in cand])
        idx = {d: i for i, d in enumerate(cand)}
        ranks = _ranks_desc(vals, rng)
        hits, rr = [], []
        ben_idx = sorted(idx[d] for d in ben if d in idx)
        for i in ben_idx:
            others_better = sum(1 for j in ben_idx if j != i and ranks[j] < ranks[i])
            r = int(ranks[i]) - others_better
            hits.append(1.0 if r <= k else 0.0)
            rr.append(1.0 / r)
        if hits:
            out["hits_at_10"][dis] = float(np.mean(hits))
            out["mrr"][dis] = float(np.mean(rr))
        top = np.argsort(ranks)[:k]
        top_drugs = [cand[i] for i in top]
        harm_all = ev.harm[dis]
        out["harm_at_10"][dis] = sum(d in harm_all for d in top_drugs) / max(1, len(top_drugs))
        out["ordinal_harm_penalty_at_10"][dis] = sum(
            HARM_WEIGHTS[harm_all[d]] for d in top_drugs if d in harm_all
        ) / (3.0 * max(1, len(top_drugs)))
    # matched-pair accuracy per disease
    mp = ev.matched
    if mp.height:
        wins: dict[str, list[float]] = defaultdict(list)
        for dis, b, h in mp.select("disease_id", "benefit_drug_id", "harm_drug_id").iter_rows():
            s = scores.get(dis)
            if s and b in s and h in s:
                wins[dis].append(1.0 if s[b] > s[h] else (0.5 if s[b] == s[h] else 0.0))
        for dis, w in wins.items():
            out["matched_pair_acc"][dis] = float(np.mean(w))
    return dict(out)


def macro(per_disease: Mapping[str, Mapping[str, float]]) -> dict[str, float]:
    return {m: float(np.mean(list(v.values()))) for m, v in per_disease.items() if v}


# ----------------------------------------------------------------------------- tier-level metrics


def _tier_arrays(scores: Scores, ev: EvalSet, tier: str) -> tuple[np.ndarray, np.ndarray]:
    ys, ss = [], []
    for dis in ev.diseases:
        s = scores.get(dis)
        if not s:
            continue
        for d in ev.benefit[dis]:
            if d in s:
                ys.append(1)
                ss.append(s[d])
        for d, t in ev.harm[dis].items():
            if t == tier and d in s:
                ys.append(0)
                ss.append(s[d])
    return np.array(ys, dtype=np.int64), np.array(ss, dtype=np.float64)


def fit_thresholds(scores: Scores, ev_cal: EvalSet, tiers: Sequence[str] = HARM_TIERS) -> dict[str, float]:
    """Per-tier F1-optimal "benefit" thresholds, fit on ``cal`` only."""
    out: dict[str, float] = {}
    for t in tiers:
        y, s = _tier_arrays(scores, ev_cal, t)
        thr = best_f1_threshold(y, s) if (y == 0).any() else None
        if thr is not None:
            out[t] = thr
    return out


def tier_metrics(
    scores: Scores, ev: EvalSet, thresholds: Mapping[str, float], tiers: Sequence[str] = HARM_TIERS
) -> dict[str, Any]:
    """AUPRC, F1 and confusion matrix for benefit-vs-tier; macro-F1/AUPRC across tiers present."""
    per: dict[str, Any] = {}
    f1s, aps = [], []
    for t in tiers:
        y, s = _tier_arrays(scores, ev, t)
        if not (y == 0).any() or not (y == 1).any():
            continue
        ap = auprc(y, s)
        entry: dict[str, Any] = {"auprc": ap, "n_benefit": int((y == 1).sum()), "n_harm": int((y == 0).sum())}
        aps.append(ap)
        if t in thresholds:
            c = confusion(y, s, thresholds[t])
            entry["confusion"] = c
            entry["f1"] = f1_from_confusion(c)
            f1s.append(entry["f1"])
        per[t] = entry
    return {
        "per_tier": per,
        "macro_f1": float(np.mean(f1s)) if f1s else None,
        "macro_auprc": float(np.mean(aps)) if aps else None,
    }


# ----------------------------------------------------------------------------- top level


def coverage(scores: Scores, ev: EvalSet) -> dict[str, float]:
    dis_cov = sum(1 for d in ev.diseases if scores.get(d)) / max(1, len(ev.diseases))
    scored = {d for s in scores.values() for d in s}
    drug_cov = len(scored & ev.pool) / max(1, len(ev.pool))
    return {"disease_coverage": dis_cov, "drug_coverage": drug_cov, "n_diseases": len(ev.diseases)}


def evaluate(
    scores: Scores,
    ev: EvalSet,
    *,
    thresholds: Mapping[str, float] | None = None,
    seed: int = 42,
    covariates: Mapping[str, Mapping[str, float]] | None = None,
) -> dict[str, Any]:
    """All headline metrics for one model on one (split, partition).

    With ``covariates`` (see ``eval.shortcut``) the shortcut-robust polarity metrics are added as ``sc_*`` keys.
    """
    pdm = per_disease_metrics(scores, ev, seed=seed)
    res: dict[str, Any] = {**macro(pdm), **coverage(scores, ev)}
    res["n_pairs"] = ev.n_pairs
    res["tiers"] = tier_metrics(scores, ev, thresholds or {})
    res["per_disease"] = pdm
    if covariates is not None:
        from polarity.eval.shortcut import shortcut_metrics

        res.update(shortcut_metrics(scores, ev, covariates))
    return res


def matched_pair_breakdown(scores: Scores, ev: EvalSet) -> dict[str, dict[str, float]]:
    """Pair-level accuracy split by degree bin, reachability, rarity and harm tier."""
    out: dict[str, dict[str, float]] = {}
    mp = ev.matched
    if not mp.height:
        return out
    rows = []
    for rec in mp.iter_rows(named=True):
        s = scores.get(rec["disease_id"], {})
        b, h = rec["benefit_drug_id"], rec["harm_drug_id"]
        if b in s and h in s:
            rows.append({**rec, "win": 1.0 if s[b] > s[h] else (0.5 if s[b] == s[h] else 0.0)})
    if not rows:
        return out
    df = pl.DataFrame(rows)
    for col in ("degree_bin", "is_reachable_but_invalid", "is_rare_disease", "harm_tier"):
        out[col] = {str(k): float(v) for k, v in df.group_by(col).agg(pl.col("win").mean()).iter_rows()}
    return out
