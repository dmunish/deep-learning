"""Representation and confounder diagnostics (M2.6) and the contra-count prior baseline.

(a) per-relation loss curves  -> ``loss_curves`` (from ``history.csv``)
(b) entity-embedding norm vs *training-graph* degree -> ``norm_vs_degree``
(c) predicted score vs *training CONTRAINDICATION count* and a simple contra-count prior baseline
    -> ``contra_count_scores`` / ``score_vs_contra_count``
(d) polarity drift: angular distance between the INDICATION and CONTRAINDICATION relation
    embeddings, plus the per-disease correlation of the two score heads (``polarity_drift``)

``collect`` gathers (b), (c) and (d) in a compact form that is written next to every run (``diagnostics.json``), because
runs no longer keep their weights: the plots (task X7) read these files and ``history.csv`` instead of reloading a model.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from polarity.eval import harness as H
from polarity.models.kge.data import GraphData
from polarity.models.kge.models import KGEModel


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    a, b = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    ra = np.argsort(np.argsort(a, kind="mergesort"), kind="mergesort").astype(float)
    rb = np.argsort(np.argsort(b, kind="mergesort"), kind="mergesort").astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def loss_curves(history: Sequence[Mapping[str, Any]]) -> dict[str, list[float]]:
    """``{L_BG, L_IND, L_CONTRA, epoch}`` series for the per-relation loss plot."""
    keys = ("epoch", "L_BG", "L_IND", "L_CONTRA", "gn_BG", "gn_IND", "gn_CONTRA")
    return {k: [float(r.get(k, float("nan"))) for r in history] for k in keys}


def norm_vs_degree(model: KGEModel, graph: GraphData) -> dict[str, Any]:
    w = model.entity_weight().detach().cpu()
    norms = w.norm(dim=1).numpy()
    deg = graph.degree.astype(float)
    mask = deg > 0
    drug = np.zeros(len(deg), dtype=bool)
    drug[graph.drug_ids] = True
    return {
        "spearman_all": spearman(deg[mask], norms[mask]),
        "spearman_drugs": spearman(deg[mask & drug], norms[mask & drug]),
        "degree": deg[mask].tolist(),
        "norm": norms[mask].tolist(),
    }


def train_contra_counts(graph: GraphData) -> dict[str, int]:
    c = Counter(graph.id2entity[int(i)] for i in graph.contra[:, 0])
    return dict(c)


def contra_count_scores(graph: GraphData, ev: H.EvalSet) -> dict[str, dict[str, float]]:
    """Baseline: rank candidate drugs by *fewer* training contraindications (score = -count).

    Tests whether contraindication-prone drugs alone explain polarity separation: it never looks at
    the disease at all.
    """
    counts = train_contra_counts(graph)
    drugs = sorted(d for d in ev.pool if d in graph.scorable_drugs)
    row = {d: -float(counts.get(d, 0)) for d in drugs}
    return {dis: dict(row) for dis in ev.diseases}


def score_vs_contra_count(scores: H.Scores, graph: GraphData) -> dict[str, float]:
    """Mean per-disease Spearman between a model's score and the drug's training contra count."""
    counts = train_contra_counts(graph)
    rhos = []
    for s in scores.values():
        drugs = sorted(s)
        rho = spearman([s[d] for d in drugs], [counts.get(d, 0) for d in drugs])
        if not math.isnan(rho):
            rhos.append(rho)
    return {"mean_spearman": float(np.mean(rhos)) if rhos else float("nan"), "n_diseases": len(rhos)}


def polarity_drift(model: KGEModel, graph: GraphData, ev: H.EvalSet, max_diseases: int = 50) -> dict[str, float]:
    """Angular distance of the two relation vectors and score-head correlation per disease."""
    rel = model.rel.weight.detach().cpu()
    a, b = rel[graph.rel_ind], rel[graph.rel_contra]
    if model.kind == "rotate":  # phases: mean circular distance in radians
        d = torch.remainder(a - b + math.pi, 2 * math.pi) - math.pi
        angular = float(d.abs().mean())
    else:  # complex vectors: angle between them
        cos = float(torch.dot(a, b) / (a.norm() * b.norm() + 1e-12))
        angular = float(math.acos(max(-1.0, min(1.0, cos))))
    drugs = sorted(d for d in ev.pool if d in graph.scorable_drugs)
    if not drugs:
        return {"relation_angle": angular, "head_correlation": float("nan")}
    ids = torch.tensor([graph.entity2id[d] for d in drugs], device=model.rel.weight.device)  # same device as the model
    cors = []
    with torch.no_grad():
        for dis in ev.diseases[:max_diseases]:
            di = graph.entity2id.get(dis)
            if di is None:
                continue
            si = model.score_drugs(ids, graph.rel_ind, di).cpu().numpy()
            sc = model.score_drugs(ids, graph.rel_contra, di).cpu().numpy()
            if np.ptp(si) and np.ptp(sc):
                cors.append(float(np.corrcoef(si, sc)[0, 1]))
    return {"relation_angle": angular, "head_correlation": float(np.mean(cors)) if cors else float("nan")}


DIAGNOSTICS_FILE = "diagnostics.json"


def _clean(x: Any) -> Any:
    """JSON-safe: NaN becomes null (``json`` would otherwise write a bare NaN that other readers reject)."""
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, float) and math.isnan(x):
        return None
    return x


def _binned(deg: np.ndarray, norm: np.ndarray, bins: int) -> list[dict[str, float]]:
    """Mean embedding norm in equal-count degree bins (enough to draw the curve without 100k points per run)."""
    if len(deg) == 0:
        return []
    order = np.argsort(deg, kind="mergesort")
    out = []
    for chunk in np.array_split(order, min(bins, len(order))):
        if len(chunk):
            out.append({"degree_min": float(deg[chunk].min()), "degree_max": float(deg[chunk].max()),
                        "n": int(len(chunk)), "mean_norm": float(norm[chunk].mean())})
    return out


def collect(model: KGEModel, graph: GraphData, test_ev: H.EvalSet, test_scores: H.Scores, *, bins: int = 20) -> dict[str, Any]:
    """The model-dependent diagnostics for one trained run, small enough to keep for every run."""
    with torch.no_grad():
        w = model.entity_weight().detach().cpu()
    norms = w.norm(dim=1).numpy()
    deg = graph.degree.astype(float)
    mask = deg > 0
    drug = np.zeros(len(deg), dtype=bool)
    drug[graph.drug_ids] = True
    out = {
        "norm_vs_degree": {
            "spearman_all": spearman(deg[mask], norms[mask]),
            "spearman_drugs": spearman(deg[mask & drug], norms[mask & drug]),
            "bins_all": _binned(deg[mask], norms[mask], bins),
            "bins_drugs": _binned(deg[mask & drug], norms[mask & drug], bins),
        },
        "score_vs_contra_count": score_vs_contra_count(test_scores, graph),
        "polarity_drift": polarity_drift(model, graph, test_ev),
    }
    return _clean(out)
