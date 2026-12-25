"""Track 0: artifact check and zero-GPU diagnostics on Phase 1 outputs (M0.0-M0.4).

    python -m polarity.experiments.phase1_audit artifacts
    python -m polarity.experiments.phase1_audit degree-auroc --preds results/preds/*.jsonl results/preds/probe/*.jsonl
    python -m polarity.experiments.phase1_audit paired-probe
    python -m polarity.experiments.phase1_audit dual-polarity
    python -m polarity.experiments.phase1_audit sign-gap --ckpt <dir with trained_model.pkl> [--ckpt ...]

Everything writes under ``results/pilot/phase1_audit/``.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from polarity.core import paths
import polars as pl

from polarity.core.taxonomy import has_indication_contraindication_conflict, parse_properties
from polarity.eval import harness as H
from polarity.eval import stats

OUT_DIR = paths.results_dir() / "phase1_audit"
LLM_REGIMES = ("zeroshot", "undirected", "signed", "shuffled", "randomtext")


# ----------------------------------------------------------------------------- M0.0


def check_artifacts(root: Path | str = ".") -> dict[str, Any]:
    """Which Phase 1 artifacts exist on *this* machine, and what that means for M0.1 / M0.3."""
    root = Path(root)
    ckpt_root = root / "data" / "ckpt" / "kge"
    ckpts = {}
    for d in sorted(ckpt_root.glob("*")) if ckpt_root.exists() else []:
        ckpts[d.name] = {"has_trained_model": (d / "trained_model.pkl").exists(),
                         "n_files": sum(1 for _ in d.rglob("*") if _.is_file())}
    probe = {r: (root / "results" / "preds" / "probe" / f"llm_{r}.jsonl").exists() for r in LLM_REGIMES}
    kge_preds = sorted(p.name for p in (root / "results" / "preds").glob("kge_*.jsonl")) if (root / "results" / "preds").exists() else []
    m01 = any(v["has_trained_model"] for v in ckpts.values())
    m03 = all(probe.values())
    return {
        "kge_checkpoints": ckpts,
        "llm_probe_raw_scores": probe,
        "kge_prediction_files": kge_preds,
        "M0.1_possible_locally": m01,
        "M0.1_note": "run on the machine holding the Phase 1 Colab/Drive checkpoints: "
                     "`python -m polarity.experiments.phase1_audit sign-gap --ckpt <dir>`" if not m01 else "ok",
        "M0.3_possible_locally": m03,
    }


# ----------------------------------------------------------------------------- shared loading


def load_predictions(path: Path | str) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = defaultdict(dict)
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                out[r["disease_id"]][r["drug_id"]] = float(r["score"])
    return dict(out)


def phase1_test_sets(data_dir: Path | str, tier: int = 1) -> tuple[dict[str, set[str]], dict[str, set[str]], set[str]]:
    """Benefit / Tier-``tier`` harm drug sets per eligible test disease and the test drug pool."""
    d = Path(data_dir)
    sets = pl.read_parquet(d / "harm_benefit_sets.parquet")
    splits = pl.read_parquet(d / "splits_v1.parquet")
    pool = set(splits.filter(pl.col("split") == "test")["drug_id"].to_list())
    ben: dict[str, set[str]] = defaultdict(set)
    har: dict[str, set[str]] = defaultdict(set)
    for dis, drug, label, t in sets.select("disease_id", "drug_id", "label", "tier").iter_rows():
        if drug not in pool:
            continue
        if label == "benefit":
            ben[dis].add(drug)
        elif label == "harm" and t == tier:
            har[dis].add(drug)
    elig = {x for x in set(ben) & set(har)}
    return {x: ben[x] for x in elig}, {x: har[x] for x in elig}, pool


def drug_degree(edges: pl.DataFrame, pool: set[str]) -> dict[str, int]:
    deg: dict[str, int] = defaultdict(int)
    for a, b in edges.select("from", "to").iter_rows():
        if a in pool:
            deg[a] += 1
        if b in pool:
            deg[b] += 1
    return dict(deg)


# ----------------------------------------------------------------------------- M0.2


def degree_stratified_auroc(
    scores: Mapping[str, Mapping[str, float]],
    benefit: Mapping[str, set[str]],
    harm: Mapping[str, set[str]],
    degree: Mapping[str, int],
    *,
    n_bins: int = 3,
) -> dict[str, Any]:
    """Polarity AUROC unmatched vs *within degree strata*, plus the degree-inversion statistics.

    Strata are value-based terciles of drug degree over the scored pool; within a stratum a benefit
    drug is compared only with harm drugs of similar degree, so a score that merely tracks degree
    gets ~0.5. ``degree_inversion`` is ``mean log2(1+degree)`` of harm minus benefit drugs: positive
    means harm drugs are better connected, which drives an unmatched AUROC below 0.5 for any
    degree-prior-like score.
    """
    pool_deg = np.array([degree.get(d, 0) for s in scores.values() for d in s], dtype=float)
    cuts = np.quantile(pool_deg, np.linspace(0, 1, n_bins + 1)[1:-1]) if len(pool_deg) else np.array([])
    bin_of = lambda d: int(np.searchsorted(cuts, degree.get(d, 0), side="right"))  # noqa: E731

    unmatched, strat = {}, {}
    ben_deg, har_deg = [], []
    for dis in sorted(set(benefit) & set(harm) & set(scores)):
        s = scores[dis]
        b = [d for d in benefit[dis] if d in s]
        h = [d for d in harm[dis] if d in s]
        if not b or not h:
            continue
        a = H.auroc(np.array([s[d] for d in b]), np.array([s[d] for d in h]))
        if a is not None:
            unmatched[dis] = a
        ben_deg += [np.log2(1 + degree.get(d, 0)) for d in b]
        har_deg += [np.log2(1 + degree.get(d, 0)) for d in h]
        num = den = 0.0
        for k in range(n_bins):
            bb = [d for d in b if bin_of(d) == k]
            hh = [d for d in h if bin_of(d) == k]
            ak = H.auroc(np.array([s[d] for d in bb]), np.array([s[d] for d in hh])) if bb and hh else None
            if ak is not None:
                num += ak * len(bb) * len(hh)
                den += len(bb) * len(hh)
        if den:
            strat[dis] = num / den
    return {
        "unmatched_auroc": float(np.mean(list(unmatched.values()))) if unmatched else None,
        "degree_stratified_auroc": float(np.mean(list(strat.values()))) if strat else None,
        "n_diseases": len(unmatched),
        "degree_inversion": float(np.mean(har_deg) - np.mean(ben_deg)) if ben_deg and har_deg else None,
    }


def degree_prior_scores(pool: Iterable[str], diseases: Iterable[str], degree: Mapping[str, int]) -> dict[str, dict[str, float]]:
    row = {d: float(degree.get(d, 0)) for d in pool}
    return {dis: dict(row) for dis in diseases}


# ----------------------------------------------------------------------------- M0.3


def pair_accuracy_per_disease(scores: Mapping[str, Mapping[str, float]], matched: pl.DataFrame) -> dict[str, float]:
    wins: dict[str, list[float]] = defaultdict(list)
    for dis, b, h in matched.select("disease_id", "benefit_drug_id", "harm_drug_id").iter_rows():
        s = scores.get(dis, {})
        if b in s and h in s:
            wins[dis].append(1.0 if s[b] > s[h] else (0.5 if s[b] == s[h] else 0.0))
    return {d: float(np.mean(v)) for d, v in wins.items()}


def paired_probe_differences(
    preds_dir: Path | str, matched: pl.DataFrame,
    comparisons: Sequence[tuple[str, str]] = (("signed", "undirected"), ("signed", "shuffled"), ("signed", "zeroshot"),
                                             ("signed", "randomtext"), ("undirected", "zeroshot")),
    *, n_boot: int = 5000, n_perm: int = 20000,
) -> list[dict[str, Any]]:
    """Direct paired disease-bootstrap CIs and BH-corrected permutation p-values between regimes."""
    acc = {r: pair_accuracy_per_disease(load_predictions(Path(preds_dir) / f"llm_{r}.jsonl"), matched)
           for r in LLM_REGIMES if (Path(preds_dir) / f"llm_{r}.jsonl").exists()}
    pairs = [(a, b) for a, b in comparisons if a in acc and b in acc]
    rows = stats.compare_models(acc, pairs, n_boot=n_boot, n_perm=n_perm)
    for r in rows:
        r["mean_a"], r["mean_b"] = float(np.mean(list(acc[r["a"]].values()))), float(np.mean(list(acc[r["b"]].values())))
    return rows


# ----------------------------------------------------------------------------- M0.4


def audit_dual_polarity(nodes: pl.DataFrame, edges: pl.DataFrame, n_examples: int = 3) -> tuple[pl.DataFrame, list[dict[str, Any]]]:
    """The silent INDICATION+CONTRAINDICATION conflicts (DEC-005) with names, phases and sources."""
    drug_name = {i: parse_properties(p).get("name") for i, p in nodes.filter(pl.col("label") == "DRG").select("id", "properties").iter_rows()}
    dis_name = {i: parse_properties(p).get("name") for i, p in nodes.filter(pl.col("label") == "DIS").select("id", "properties").iter_rows()}
    rows = []
    for drug, dis, props in edges.filter(pl.col("label") == "DRG-DIS").select("from", "to", "properties").iter_rows():
        p = parse_properties(props)
        if not has_indication_contraindication_conflict(p):
            continue
        by_rel: dict[str, set[str]] = defaultdict(set)
        for a in p.get("relation_assertions", []):
            by_rel[str(a.get("relation", "")).upper()].add(str(a.get("source", "")))
        rows.append({
            "drug_id": drug, "disease_id": dis, "drug_name": drug_name.get(drug), "disease_name": dis_name.get(dis),
            "phase": p.get("highest_clinical_trial_phase"),
            "indication_sources": "|".join(sorted(by_rel.get("INDICATION", ()))),
            "contraindication_sources": "|".join(sorted(by_rel.get("CONTRAINDICATION", ()))),
            "n_references": len(p.get("reference_ids") or []),
        })
    df = pl.DataFrame(rows, schema_overrides={"phase": pl.Float64}) if rows else pl.DataFrame()
    examples: list[dict[str, Any]] = []
    if df.height:
        # most informative for a human reader: late phase, several references, distinct sources per side
        ranked = df.with_columns(
            (pl.col("phase").fill_null(0) * 10 + pl.col("n_references").clip(0, 10)
             + (pl.col("indication_sources") != pl.col("contraindication_sources")).cast(pl.Int64) * 5).alias("_r")
        ).sort("_r", descending=True)
        examples = ranked.drop("_r").head(n_examples).to_dicts()
    return df, examples


# ----------------------------------------------------------------------------- M0.1


def sign_gap_from_pykeen(ckpt_dir: Path | str, matched: pl.DataFrame, *, ind: str = "DRG-DIS:INDICATION",
                         con: str = "DRG-DIS:CONTRAINDICATION") -> dict[str, Any]:
    """Do the Phase 1 embeddings already encode sign? ``gap = f(u, IND, d) - f(u, CONTRA, d)``.

    Benefit drugs of matched pairs should have a larger gap than harm drugs if sign is encoded.
    Reports the mean gaps and the AUROC of ``gap`` for benefit-vs-harm drugs.
    """
    import torch
    from pykeen.triples import TriplesFactory

    ckpt = Path(ckpt_dir)
    model = torch.load(ckpt / "trained_model.pkl", map_location="cpu", weights_only=False)
    tf = TriplesFactory.from_path_binary(ckpt / "training_triples")
    e2i, r2i = tf.entity_to_id, tf.relation_to_id
    if ind not in r2i or con not in r2i:
        return {"ckpt": str(ckpt), "error": f"relations {ind!r}/{con!r} not both in this model ({sorted(r2i)[:6]}...)"}
    model.eval()

    def gap(drug: str, dis: str) -> float | None:
        if drug not in e2i or dis not in e2i:
            return None
        hrt = torch.tensor([[e2i[drug], r2i[ind], e2i[dis]], [e2i[drug], r2i[con], e2i[dis]]])
        with torch.no_grad():
            s = model.score_hrt(hrt).view(-1)
        return float(s[0] - s[1])

    b, h = [], []
    for dis, bd, hd in matched.select("disease_id", "benefit_drug_id", "harm_drug_id").iter_rows():
        gb, gh = gap(bd, dis), gap(hd, dis)
        if gb is not None and gh is not None:
            b.append(gb)
            h.append(gh)
    if not b:
        return {"ckpt": str(ckpt), "n_pairs": 0}
    return {"ckpt": str(ckpt), "n_pairs": len(b), "mean_gap_benefit": float(np.mean(b)), "mean_gap_harm": float(np.mean(h)),
            "gap_auroc_benefit_vs_harm": H.auroc(np.array(b), np.array(h)),
            "pair_accuracy": float(np.mean([x > y for x, y in zip(b, h)]))}


# ----------------------------------------------------------------------------- CLI


def _write_csv(rows: Sequence[Mapping[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["artifacts", "degree-auroc", "paired-probe", "dual-polarity", "sign-gap"])
    ap.add_argument("--data-dir", default=str(paths.phase1_data_dir()))
    ap.add_argument("--out", default=str(OUT_DIR))
    ap.add_argument("--preds", nargs="*", default=[])
    ap.add_argument("--probe-dir", default=str(paths.phase1_results_dir() / "preds" / "probe"))
    ap.add_argument("--ckpt", nargs="*", default=[])
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    data = Path(a.data_dir)

    if a.cmd == "artifacts":
        rep = check_artifacts(paths.phase1_data_dir().parent)
        (out / "artifact_check.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
        print(json.dumps(rep, indent=1))
    elif a.cmd == "degree-auroc":
        ben, har, pool = phase1_test_sets(data)
        edges = pl.read_parquet(data / "train_subgraph" / "edges.parquet")
        deg = drug_degree(edges, pool)
        rows = [{"model": "degree_prior(recomputed)", **degree_stratified_auroc(degree_prior_scores(pool, ben, deg), ben, har, deg)}]
        for p in a.preds:
            name = Path(p).stem
            rows.append({"model": name, **degree_stratified_auroc(load_predictions(p), ben, har, deg)})
        _write_csv(rows, out / "degree_stratified_auroc.csv")
        for r in rows:
            print(r)
    elif a.cmd == "paired-probe":
        matched = pl.read_parquet(data / "matched_pairs_v1.parquet").filter(pl.col("split") == "test") \
            if "split" in pl.read_parquet(data / "matched_pairs_v1.parquet").columns else pl.read_parquet(data / "matched_pairs_v1.parquet")
        rows = paired_probe_differences(a.probe_dir, matched)
        _write_csv(rows, out / "paired_probe_differences.csv")
        for r in rows:
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    elif a.cmd == "dual-polarity":
        sub = data / "drug_centric_subgraph"
        df, ex = audit_dual_polarity(pl.read_parquet(sub / "nodes.parquet"), pl.read_parquet(sub / "edges.parquet"))
        df.write_csv(out / "dual_polarity_audit.csv")
        (out / "dual_polarity_examples.json").write_text(json.dumps(ex, indent=1, default=str), encoding="utf-8")
        print(f"{df.height} conflicting pairs; examples -> {out / 'dual_polarity_examples.json'}")
    else:
        mp = pl.read_parquet(data / "matched_pairs_v1.parquet")
        res = [sign_gap_from_pykeen(c, mp) for c in a.ckpt]
        (out / "sign_gap.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
