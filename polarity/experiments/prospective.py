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

import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import polars as pl

from polarity.core import config, paths
from polarity.eval import harness as H
from polarity.eval.predictions import write_predictions_jsonl
from polarity.eval.shortcut import Covariates, stratified_auroc

TEMPORAL_PREDS = "preds_temporal.jsonl.gz"  # compressed like the other score files: 232 MB a run uncompressed, 20 MB here
LEGACY_TEMPORAL_PREDS = "preds_temporal.jsonl"  # runs made before that are still read
TEMPORAL_INFO = "temporal_info.json"


def build_queries(delta: pl.DataFrame, all_labels: pl.DataFrame, cov: Covariates, *, n_controls: int = 5,
                  degree_tol: float = 1.0, seed: int = 42, eligible: Mapping[str, set[str]] | None = None,
                  exclude_drugs: set[str] | frozenset[str] = frozenset()) -> pl.DataFrame:
    """``all_labels``: union of both snapshots' labels (any tier), used to keep controls truly unlabeled.

    ``eligible[disease]`` restricts controls to drugs that are *as plausible as the future-harm drug* for that disease
    (same candidate-generation rule: shared pharmacological target with an indicated drug). Without it, controls are
    random drugs and any plausibility-only model separates them from future-harm pairs for the wrong reason.
    ``exclude_drugs`` removes drugs flagged in either snapshot so a control cannot be a future harm in disguise.
    """
    rng = np.random.default_rng(seed)
    labeled = set(all_labels.select("drug_id", "disease_id").iter_rows()) | set(delta.select("drug_id", "disease_id").iter_rows())
    drugs = np.array(sorted(cov))
    logdeg = np.log2(1 + np.array([cov[d].get("degree", 0.0) for d in drugs]))
    rows = []
    seen_future = set()
    for gid, (drug, dis) in enumerate(delta.select("drug_id", "disease_id").unique(maintain_order=True).iter_rows()):
        if drug not in cov:
            continue
        seen_future.add((drug, dis))
        rows.append({"drug_id": drug, "disease_id": dis, "is_future_harm": 1, "group": gid})
        center = np.log2(1 + cov[drug].get("degree", 0.0))
        near = drugs[np.abs(logdeg - center) <= degree_tol]
        cand = [d for d in near if d != drug and (d, dis) not in labeled and d not in exclude_drugs
                and (eligible is None or d in eligible.get(dis, ()))]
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


def cluster_bootstrap_auroc(queries: pl.DataFrame, scores: H.Scores, n_boot: int = 300, seed: int = 0) -> dict[str, Any]:
    """Harm AUROC with a 95% CI from resampling the *flagged drugs* (pairs of one drug are not independent).

    Each future-harm pair carries its own matched controls (same ``group``), so resampling drugs resamples whole groups.
    """
    rows = []
    fut_drug = {r["group"]: r["drug_id"] for r in queries.filter(pl.col("is_future_harm") == 1).iter_rows(named=True)}
    for rec in queries.iter_rows(named=True):
        s = scores.get(rec["disease_id"], {}).get(rec["drug_id"])
        if s is not None:
            rows.append((fut_drug.get(rec["group"]), rec["is_future_harm"], s, rec["group"]))
    by_drug: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for d, y, sc, g in rows:
        if d is not None:
            by_drug[d].append((y, sc))
    drugs = sorted(by_drug)
    if len(drugs) < 3:
        return {"n_drugs": len(drugs), "ci95": None}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(len(drugs), size=len(drugs), replace=True)
        pos = np.array([sc for i in pick for y, sc in by_drug[drugs[i]] if y == 1])
        neg = np.array([sc for i in pick for y, sc in by_drug[drugs[i]] if y == 0])
        a = H.auroc(neg, pos) if len(pos) and len(neg) else None
        if a is not None:
            vals.append(a)
    return {"n_drugs": len(drugs), "ci95": [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))] if vals else None}


def evaluate_with_priors(queries: pl.DataFrame, model_scores: Mapping[str, H.Scores], cov: Covariates) -> dict[str, dict[str, Any]]:
    """Model rows plus the disease-blind priors, identical protocol."""
    res = {name: {**evaluate_prospective(queries, sc, cov), "cluster_bootstrap": cluster_bootstrap_auroc(queries, sc)}
           for name, sc in model_scores.items()}
    for name, (key, sign) in {"degree_prior": ("degree", 1.0), "contra_count_prior": ("n_contra", -1.0)}.items():
        sc = prior_query_scores(queries, cov, key, sign)
        res[name] = {**evaluate_prospective(queries, sc, cov), "cluster_bootstrap": cluster_bootstrap_auroc(queries, sc)}
    return res


# ----------------------------------------------------------------------------- real-data pipeline (CPU)


def propagate_flags(flagged: Mapping[str, set[str]], bench: "Path | str", labels: pl.DataFrame) -> pl.DataFrame:
    """Turn newly flagged *drugs* into (drug, disease, tier) pairs exactly as the benchmark does (DEC-017).

    A flagged drug is paired with every disease whose indicated drugs share a pharmacological target with it.
    Pairs that already carry any label in the benchmark are removed, so nothing here was available for training.
    """
    from pathlib import Path

    drugs = pl.read_parquet(Path(bench) / "drug_features.parquet")
    targets = {d: set(i) for d, i in drugs.select("drug_id", "target_action_indices").iter_rows() if i}
    by_gene: dict[int, set[str]] = {}
    for d, dis in labels.filter(pl.col("tier") == "indication").select("drug_id", "disease_id").iter_rows():
        for g in targets.get(d, ()):
            by_gene.setdefault(g, set()).add(dis)
    labeled = set(labels.select("drug_id", "disease_id").iter_rows())
    rows = []
    for tier, ids in flagged.items():
        for d in sorted(ids):
            diseases = set().union(*(by_gene.get(g, set()) for g in targets.get(d, ()))) if d in targets else set()
            rows.extend((d, dis, tier) for dis in sorted(diseases) if (d, dis) not in labeled)
    return pl.DataFrame(rows, schema={"drug_id": pl.String, "disease_id": pl.String, "tier": pl.String}, orient="row")


def plausible_drugs(bench: "Path | str", labels: pl.DataFrame, diseases: Iterable[str]) -> dict[str, set[str]]:
    """Per disease: drugs sharing a pharmacological target with any of its indicated drugs (the candidate rule)."""
    from pathlib import Path

    drugs = pl.read_parquet(Path(bench) / "drug_features.parquet")
    targets = {d: set(i) for d, i in drugs.select("drug_id", "target_action_indices").iter_rows() if i}
    by_gene: dict[int, set[str]] = {}
    for d, gs in targets.items():
        for g in gs:
            by_gene.setdefault(g, set()).add(d)
    ind: dict[str, set[str]] = {}
    for d, dis in labels.filter(pl.col("tier") == "indication").select("drug_id", "disease_id").iter_rows():
        ind.setdefault(dis, set()).add(d)
    out: dict[str, set[str]] = {}
    for dis in set(diseases):
        genes = set().union(*(targets.get(d, set()) for d in ind.get(dis, ()))) if dis in ind else set()
        out[dis] = set().union(*(by_gene.get(g, set()) for g in genes)) if genes else set()
    return out


def prepare_queries(bench: "Path | str", ot_old: pl.DataFrame, ot_new: pl.DataFrame, *, split: str = "warm",
                    n_controls: int = 5, seed: int = 42, max_delta_pairs: int | None = 20000):
    """Delta pairs + plausibility-matched controls -> ``(queries, cov, info)``; shared by the CPU and GPU runners."""
    from pathlib import Path

    from polarity.data import sources as X
    from polarity.eval.shortcut import covariates_from_bench

    bench = Path(bench)
    labels = pl.read_parquet(bench / "labels_safety.parquet")
    known_flagged = set(labels.filter(pl.col("tier").is_in(["withdrawn", "warning_boxed"]))["drug_id"].to_list())
    flagged = X.ot_delta(ot_old, ot_new, exclude_drugs=known_flagged)
    delta = propagate_flags(flagged, bench, labels)
    cov = covariates_from_bench(bench, split)
    delta = delta.filter(pl.col("drug_id").is_in(list(cov)))
    n_delta_all = delta.height
    if max_delta_pairs and delta.height > max_delta_pairs:
        delta = delta.sample(max_delta_pairs, seed=seed)
    flagged_any = set().union(*flagged.values(), known_flagged, *X.ot_flagged(ot_old).values(), *X.ot_flagged(ot_new).values())
    elig = plausible_drugs(bench, labels, delta["disease_id"].unique().to_list())
    queries = build_queries(delta, labels, cov, n_controls=n_controls, seed=seed, eligible=elig, exclude_drugs=flagged_any)
    info = {"split": split, "flagged_drugs": {k: len(v) for k, v in flagged.items()}, "delta_pairs_all": n_delta_all,
            "delta_pairs_used": delta.height, "n_queries": queries.height,
            "n_diseases": len(set(queries["disease_id"].to_list()))}
    return queries, cov, info


def run_cpu(bench: "Path | str", ot_old: pl.DataFrame, ot_new: pl.DataFrame, *, split: str = "warm", n_controls: int = 5,
            seed: int = 42, max_delta_pairs: int | None = 20000) -> dict[str, Any]:
    """End-to-end prospective evaluation of the disease-blind priors and the tabular models (no GPU)."""
    from polarity.models import twotower

    queries, cov, info = prepare_queries(bench, ot_old, ot_new, split=split, n_controls=n_controls, seed=seed,
                                         max_delta_pairs=max_delta_pairs)
    pairs = list(queries.select("drug_id", "disease_id").iter_rows())
    models: dict[str, H.Scores] = {}
    for name, kw in {"gbdt_ind_only": dict(contra_as_negative=False), "gbdt_contra_neg": dict(contra_as_negative=True)}.items():
        m = twotower.fit_gbdt(bench, split, seed, include_ncon=False, **kw)
        sc: dict[str, dict[str, float]] = defaultdict(dict)
        for (d, s), v in zip(pairs, m.predict(pairs)):
            sc[s][d] = v
        models[name] = dict(sc)
    return {**info, "results": evaluate_with_priors(queries, models, cov)}


# ----------------------------------------------------------------------------- in-run temporal scoring


@dataclass
class TemporalSet:
    """The temporal-test queries for one split, prepared once per process and shared by every run on that split."""

    split: str
    queries: pl.DataFrame
    cov: Covariates
    info: dict[str, Any]

    @property
    def signature(self) -> str:
        """Hash of the query set: a run's temporal scores can only be pooled with others from the same queries."""
        rows = sorted(self.queries.select("drug_id", "disease_id", "is_future_harm").iter_rows())
        return hashlib.sha256(json.dumps(rows).encode()).hexdigest()


def temporal_enabled() -> bool:
    return bool(config.section("training")["temporal_test"]["enabled"])


def load_temporal(bench: "Path | str", split: str, *, ot_dir: "Path | str | None" = None, enabled: bool | None = None,
                  seed: int = 42) -> "TemporalSet | None":
    """Queries from the two Open Targets snapshots, or ``None`` when the temporal test is switched off.

    Switched on with the snapshots missing is an error, not a silent skip: a GPU run that quietly dropped the temporal
    scores would only be noticed once the model is gone.
    """
    if not (temporal_enabled() if enabled is None else enabled):
        return None
    versions = config.section("sources")["sources"]["open_targets"]["versions"]
    root = Path(ot_dir) if ot_dir else paths.external_dir() / "ot"
    old, new = root / f"warn_{versions['old']}.parquet", root / f"warn_{versions['new']}.parquet"
    missing = [str(f) for f in (old, new) if not f.exists()]
    if missing:
        raise FileNotFoundError(f"temporal test is enabled (config/training.yaml) but {missing} are missing; "
                                "run `python -m polarity.data.hub pull` (the hosted release carries them) or `hub fetch ot`, or pass --no-temporal")
    queries, cov, info = prepare_queries(bench, pl.read_parquet(old), pl.read_parquet(new), split=split, seed=seed)
    return TemporalSet(split, queries, cov, info)


def temporal_preds(cell_dir: "Path | str") -> "Path | None":
    """The run folder's temporal scores, compressed or not; None if it has none."""
    cell = Path(cell_dir)
    return next((p for p in (cell / TEMPORAL_PREDS, cell / LEGACY_TEMPORAL_PREDS) if p.exists()), None)


def write_temporal(cell_dir: "Path | str", model_name: str, temporal: TemporalSet, scores: H.Scores) -> None:
    """Persist one run's temporal-query scores (same prediction format as every other output) and what they were scored on."""
    cell = Path(cell_dir)
    write_predictions_jsonl(
        ({"disease_id": d, "drug_id": u, "score": s, "model_name": model_name, "split_id": f"{temporal.split}_temporal"}
         for d, row in scores.items() for u, s in row.items()),
        cell / TEMPORAL_PREDS)
    (cell / TEMPORAL_INFO).write_text(json.dumps({"split": temporal.split, "queries_sha256": temporal.signature,
                                                   **temporal.info}, indent=1), encoding="utf-8")
