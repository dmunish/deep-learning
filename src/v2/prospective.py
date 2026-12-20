"""Prospective (temporal) validation on the Open Targets snapshot delta (plan Step 3).

Question: for (drug, disease) pairs that *became* harmful only after the training snapshot (new withdrawal /
boxed-warning / contraindication labels for entities already known), did a model trained on the old snapshot
already score them as worse than comparable unlabeled pairs?

Design (fixed before results):
* queries = every delta pair (``is_future_harm=1``) + ``n_controls`` controls per pair: same disease, a drug whose
  degree is within ``degree_tol`` log2 units, with no label of any tier in either snapshot (``is_future_harm=0``).
* score every query with the model's own head, then report, for "future-harm scored lower than control":
  - ``harm_auroc``            pooled over queries (``P(control > future)``; 0.5 = blind)
  - ``harm_auroc_matched``    inside degree bins, so degree cannot carry it
  - ``paired_acc``            per future pair vs its own matched controls
  - ``future_percentile``     mean within-disease percentile of future-harm drugs (0.5 = blind, low = flagged)
* disease-blind priors (degree, contra-count) go through the identical code and set the floor to beat.

Scoring itself is model-specific and cheap: ``query_eval_set`` builds an ``EvalSet`` whose pool/diseases are the
query entities, so ``kge.trainer.score_partition`` / ``TwoTowerTrainer.score`` can be reused unchanged.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Mapping

import numpy as np
import polars as pl

from src.v2.eval import harness as H
from src.v2.eval.shortcut import Covariates, stratified_auroc


def build_queries(delta: pl.DataFrame, all_labels: pl.DataFrame, cov: Covariates, *, n_controls: int = 5,
                  degree_tol: float = 1.0, seed: int = 42) -> pl.DataFrame:
    """``all_labels``: union of both snapshots' labels (any tier), used to keep controls truly unlabeled."""
    rng = np.random.default_rng(seed)
    labeled = set(all_labels.select("drug_id", "disease_id").iter_rows())
    drugs = np.array(sorted(cov))
    logdeg = np.log2(1 + np.array([cov[d].get("degree", 0.0) for d in drugs]))
    rows = []
    seen_future = set()
    for gid, (drug, dis) in enumerate(delta.select("drug_id", "disease_id").unique().iter_rows()):
        if drug not in cov:
            continue
        seen_future.add((drug, dis))
        rows.append({"drug_id": drug, "disease_id": dis, "is_future_harm": 1, "group": gid})
        center = np.log2(1 + cov[drug].get("degree", 0.0))
        cand = [d for d in drugs[np.abs(logdeg - center) <= degree_tol] if d != drug and (d, dis) not in labeled]
        if cand:
            for c in rng.choice(cand, size=min(n_controls, len(cand)), replace=False):
                rows.append({"drug_id": str(c), "disease_id": dis, "is_future_harm": 0, "group": gid})
    return pl.DataFrame(rows, schema={"drug_id": pl.String, "disease_id": pl.String, "is_future_harm": pl.Int64, "group": pl.Int64})


def query_eval_set(queries: pl.DataFrame) -> H.EvalSet:
    """An EvalSet shell so existing scorers can score every (disease, query-drug) cell."""
    return H.EvalSet(benefit={}, harm={}, pool=set(queries["drug_id"].to_list()), split_name="prospective",
                     partition="query", matched=pl.DataFrame(), diseases=sorted(set(queries["disease_id"].to_list())))


def prior_query_scores(queries: pl.DataFrame, cov: Covariates, key: str, sign: float = 1.0) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = defaultdict(dict)
    for d, s in queries.select("drug_id", "disease_id").iter_rows():
        out[s][d] = sign * float(cov.get(d, {}).get(key, 0.0))
    return dict(out)


def evaluate_prospective(queries: pl.DataFrame, scores: H.Scores, cov: Covariates, bins: int = 8) -> dict[str, Any]:
    rows = []
    for rec in queries.iter_rows(named=True):
        s = scores.get(rec["disease_id"], {})
        if rec["drug_id"] in s:
            rows.append({**rec, "score": s[rec["drug_id"]], "deg": cov.get(rec["drug_id"], {}).get("degree", 0.0)})
    n_q = queries.height
    if not rows:
        return {"n_queries": n_q, "n_scored": 0, "harm_auroc": None}
    df = pl.DataFrame(rows)
    fut, ctl = df.filter(pl.col("is_future_harm") == 1), df.filter(pl.col("is_future_harm") == 0)
    if fut.height == 0 or ctl.height == 0:
        return {"n_queries": n_q, "n_scored": df.height, "harm_auroc": None}
    sf, sc = fut["score"].to_numpy(), ctl["score"].to_numpy()
    # "control above future-harm" => the model flagged the future harm as worse
    out: dict[str, Any] = {"n_queries": n_q, "n_scored": df.height, "n_future": fut.height, "n_control": ctl.height,
                           "harm_auroc": H.auroc(sc, sf),
                           "harm_auroc_matched": stratified_auroc(sc, sf, ctl["deg"].to_numpy(), fut["deg"].to_numpy(), bins=bins, min_n=1)}
    wins = []
    for _, g in df.group_by("group"):
        f, c = g.filter(pl.col("is_future_harm") == 1), g.filter(pl.col("is_future_harm") == 0)
        if f.height and c.height:
            wins.append(float(np.mean([1.0 if x > f["score"][0] else (0.5 if x == f["score"][0] else 0.0) for x in c["score"]])))
    out["paired_acc"] = float(np.mean(wins)) if wins else None
    pct = []
    for dis, g in df.group_by("disease_id"):
        v = np.sort(g["score"].to_numpy())
        for x in g.filter(pl.col("is_future_harm") == 1)["score"]:
            lo, hi = np.searchsorted(v, x, "left"), np.searchsorted(v, x, "right")
            pct.append((lo + 0.5 * (hi - lo)) / len(v))
    out["future_percentile"] = float(np.mean(pct)) if pct else None
    return out


def evaluate_with_priors(queries: pl.DataFrame, model_scores: Mapping[str, H.Scores], cov: Covariates) -> dict[str, dict[str, Any]]:
    """Model rows plus the disease-blind priors, identical protocol."""
    res = {name: evaluate_prospective(queries, sc, cov) for name, sc in model_scores.items()}
    for name, (key, sign) in {"degree_prior": ("degree", 1.0), "contra_count_prior": ("n_contra", -1.0)}.items():
        res[name] = evaluate_prospective(queries, prior_query_scores(queries, cov, key, sign), cov)
    return res
