"""Shortcut-robust polarity metrics.

Why this exists: a model that only learns "this drug is usually harmful" (a drug-level propensity
driven by degree or by the number of known contraindications) looks polarity-aware on the plain
``polarity_auroc``. The synthetic experiment in ``polarity/mechanism.py`` shows the gain from
contraindication-aware training vanishes once pairs are matched on the *true* confounder, and that
matching on an observable proxy (degree) under-corrects. So we report several controls and never rely on one:

* ``sc_matched_*``   polarity AUROC computed inside bins of a drug covariate (degree, #train contraindications).
* ``sc_gap_*``       overall minus matched polarity: how much of the headline is explained by that covariate.
* ``sc_within_drug`` same drug, different diseases: does the model rank a drug higher where it is indicated than
                     where it is harmful? A purely drug-level shortcut cannot pass this (it is constant per drug).
* prior baselines    ``prior_scores`` turns a covariate into a model, to be run through the same metrics.

On cold-drug splits the held-out drugs have no train labels, so label-count covariates are constant and the
matched metric for them is ``None`` (reported as such, never as 0.5). Degree uses the background graph there.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import polars as pl

from polarity.eval import harness as H

Covariates = Mapping[str, Mapping[str, float]]  # drug_id -> {"degree", "n_ind", "n_contra"}
KEYS = ("degree", "n_contra", "n_ind")


def stratified_auroc(
    s_pos: np.ndarray,
    s_neg: np.ndarray,
    key_pos: np.ndarray,
    key_neg: np.ndarray,
    bins: int = 10,
    min_n: int = 3,
    edges: np.ndarray | None = None,
) -> float | None:
    """AUROC inside quantile bins of ``key``, pooled with pair-count weights.

    A score that is a monotone function of the key alone lands at ~0.5. ``None`` if no bin holds
    both classes. Pass ``edges`` to share bin boundaries across calls.
    """
    if edges is None:
        key = np.r_[key_pos, key_neg]
        edges = np.unique(np.quantile(key, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return None
    bp = np.clip(np.searchsorted(edges, key_pos, side="right") - 1, 0, len(edges) - 2)
    bn = np.clip(np.searchsorted(edges, key_neg, side="right") - 1, 0, len(edges) - 2)
    num = den = 0.0
    for b in range(len(edges) - 1):
        p, n = s_pos[bp == b], s_neg[bn == b]
        if len(p) < min_n or len(n) < min_n:
            continue
        a = H.auroc(p, n)
        if a is None:
            continue
        num += a * len(p) * len(n)
        den += len(p) * len(n)
    return None if den == 0 else float(num / den)


# ----------------------------------------------------------------------------- covariates


def covariates_from_graph(graph: Any) -> dict[str, dict[str, float]]:
    """Train-graph degree and train-label counts per drug, from a ``kge.data.GraphData``."""
    ind = np.bincount(graph.ind[:, 0], minlength=graph.n_entities) if len(graph.ind) else np.zeros(graph.n_entities, int)
    con = np.bincount(graph.contra[:, 0], minlength=graph.n_entities) if len(graph.contra) else np.zeros(graph.n_entities, int)
    out = {}
    for i in graph.drug_ids:
        d = graph.id2entity[int(i)]
        out[d] = {"degree": float(graph.degree[i]), "n_ind": float(ind[i]), "n_contra": float(con[i])}
    return out


def covariates_from_bench(bench_dir: Path | str, split_name: str, contra_tiers: Sequence[str] = ("contraindication_abs", "contraindication_rel")) -> dict[str, dict[str, float]]:
    """Same covariates straight from the parquet files (for GBDT / two-tower / priors)."""
    from polarity.data.matching import background_degree

    bench = Path(bench_dir)
    triples = pl.read_parquet(bench / "triples.parquet")
    labels = pl.read_parquet(bench / "labels_safety.parquet")
    deg = background_degree(triples)
    train = labels.filter(pl.col(f"split_{split_name}") == "train")
    n_ind = dict(train.filter(pl.col("tier") == "indication").group_by("drug_id").len().iter_rows())
    n_con = dict(train.filter(pl.col("tier").is_in(list(contra_tiers))).group_by("drug_id").len().iter_rows())
    drugs = set(labels["drug_id"].to_list())
    return {d: {"degree": float(deg.get(d, 0)), "n_ind": float(n_ind.get(d, 0)), "n_contra": float(n_con.get(d, 0))} for d in drugs}


def prior_scores(ev: H.EvalSet, cov: Covariates, key: str, sign: float = 1.0) -> dict[str, dict[str, float]]:
    """A disease-blind baseline that scores every drug by one covariate (``sign`` flips direction)."""
    row = {d: sign * float(cov.get(d, {}).get(key, 0.0)) for d in ev.pool}
    return {dis: dict(row) for dis in ev.diseases}


# ----------------------------------------------------------------------------- metrics


def _pairs(scores: H.Scores, ev: H.EvalSet, dis: str):
    s = scores.get(dis)
    if not s:
        return None
    ben = sorted(d for d in ev.benefit[dis] if d in s)
    har = sorted(d for d in ev.harm[dis] if d in s)
    return (s, ben, har) if ben and har else None


def matched_polarity(scores: H.Scores, ev: H.EvalSet, cov: Covariates, key: str, bins: int = 8) -> float | None:
    """Macro-over-disease polarity AUROC inside global quantile bins of ``key``."""
    pool = sorted({d for dis in ev.diseases for d in (*ev.benefit[dis], *ev.harm[dis])})
    vals = np.array([cov.get(d, {}).get(key, 0.0) for d in pool], dtype=float)
    if len(vals) == 0 or np.ptp(vals) == 0:
        return None
    edges = np.unique(np.quantile(vals, np.linspace(0, 1, bins + 1)))
    per = []
    for dis in ev.diseases:
        p = _pairs(scores, ev, dis)
        if p is None:
            continue
        s, ben, har = p
        a = stratified_auroc(
            np.array([s[d] for d in ben]), np.array([s[d] for d in har]),
            np.array([cov.get(d, {}).get(key, 0.0) for d in ben]), np.array([cov.get(d, {}).get(key, 0.0) for d in har]),
            min_n=1, edges=edges,
        )
        if a is not None:
            per.append(a)
    return float(np.mean(per)) if per else None


def within_drug_polarity(scores: H.Scores, ev: H.EvalSet, max_drugs: int = 2000) -> dict[str, float | int | None]:
    """Same drug, different diseases: percentile rank where it is indicated vs where it is harmful.

    Percentile ranks are taken inside each disease's scored candidate list, so scores need not be
    comparable across diseases. 0.5 = no within-drug polarity signal.

    Caveat (measured): a drug-level score is exactly 0.5 only if every disease ranks the *same* candidate pool.
    When coverage differs by disease (e.g. the KEGG baseline scores only pairs with a pathway path) a drug-level
    score can leave 0.5 because the percentile depends on which other drugs were scored; on the KEGG common-support
    cells the degree prior reaches 0.601. Compare within-drug values only between scorers with identical support.
    """
    pct: dict[str, dict[str, float]] = {}
    for dis in ev.diseases:
        s = scores.get(dis)
        if not s:
            continue
        v = np.array(list(s.values()))
        srt = np.sort(v)
        pct[dis] = {d: float(np.searchsorted(srt, x, side="left") + 0.5 * (np.searchsorted(srt, x, side="right") - np.searchsorted(srt, x, side="left"))) / len(v) for d, x in s.items()}
    ind_at: dict[str, list[str]] = defaultdict(list)
    harm_at: dict[str, list[str]] = defaultdict(list)
    for dis in pct:
        for d in ev.benefit[dis]:
            if d in pct[dis]:
                ind_at[d].append(dis)
        for d in ev.harm[dis]:
            if d in pct[dis]:
                harm_at[d].append(dis)
    per_drug = []
    for d in sorted(set(ind_at) & set(harm_at))[:max_drugs]:
        wins = [1.0 if pct[a][d] > pct[b][d] else (0.5 if pct[a][d] == pct[b][d] else 0.0)
                for a in ind_at[d] for b in harm_at[d] if a != b]
        if wins:
            per_drug.append(float(np.mean(wins)))
    return {"sc_within_drug": float(np.mean(per_drug)) if per_drug else None, "sc_n_within_drug": len(per_drug)}


def shortcut_metrics(scores: H.Scores, ev: H.EvalSet, cov: Covariates) -> dict[str, Any]:
    pdm = H.per_disease_metrics(scores, ev)
    overall = H.macro(pdm).get("polarity_auroc")
    out: dict[str, Any] = {"sc_polarity": overall}
    for key in KEYS:
        m = matched_polarity(scores, ev, cov, key)
        out[f"sc_matched_{key}"] = m
        out[f"sc_gap_{key}"] = None if (m is None or overall is None) else overall - m
    out.update(within_drug_polarity(scores, ev))
    return out


def prior_report(ev: H.EvalSet, cov: Covariates) -> dict[str, dict[str, Any]]:
    """Shortcut metrics of the disease-blind priors; their matched score is the sanity floor (~0.5)."""
    specs = {"degree_prior": ("degree", 1.0), "low_degree_prior": ("degree", -1.0),
             "contra_count_prior": ("n_contra", -1.0), "ind_count_prior": ("n_ind", 1.0)}
    out = {}
    for name, (key, sign) in specs.items():
        sc = prior_scores(ev, cov, key, sign)
        out[name] = {**H.macro(H.per_disease_metrics(sc, ev)), **shortcut_metrics(sc, ev, cov)}
    return out
