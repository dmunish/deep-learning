"""Network proximity: does a drug's target set sit closer to the genes of a disease it helps than of one it harms?

This is the "mechanism" idea from the network-medicine literature (Guney et al., 2016): a drug works on a disease when its
targets are close, in the gene-gene interaction network, to the genes of the disease. It needs no training at all, uses no
drug-disease edge, and works on an unseen drug as long as the drug has known targets, so it is a polarity test that cold
drugs cannot fail by being cold.

Two scores per (drug, disease), both "higher = closer":

* ``closest``  minus the mean, over the drug's targets, of the shortest path to the nearest disease gene (Guney's d_c).
* ``z``        the same distance as a z-score against random target sets of the same size and the same gene-network degree
               (computed exactly, not by sampling). This is the version that cannot be won by hitting hub genes.

The scores go through the same code as every other model in the repo (``eval.harness`` / ``eval.shortcut``), on the same
matched help-vs-harm pairs, so ``polarity_auroc`` and ``matched_pair_acc`` are directly comparable with the KGE and
two-tower rows. Only drugs that have a target in the network can be scored, so the disease-blind priors are re-scored on
exactly the same drugs. Ranking metrics (Hits@10) are not reported: the candidate list is only the drugs with targets.

    python -m polarity.experiments.proximity --bench data/releases/1.0 --out results/1.0/proximity
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import polars as pl
from scipy import sparse
from scipy.sparse import csgraph

from polarity.core import paths, provenance
from polarity.core.schemas import SPLIT_NAMES
from polarity.eval import harness as H
from polarity.eval import shortcut as S

DEGREE_BINS = 20
METHODS = ("closest", "z")
HEADLINE = ("polarity_auroc", "matched_pair_acc")
SHORTCUT = ("sc_matched_degree", "sc_matched_n_contra", "sc_matched_n_ind")


@dataclass
class Network:
    """Genes, their interaction graph, the genes of each disease and the targets of each drug (all as gene indices)."""

    genes: list[str]
    adj: sparse.csr_matrix
    degree_bin: np.ndarray            # gene -> degree bin
    disease_genes: dict[str, np.ndarray]
    drug_targets: dict[str, np.ndarray]


def load_network(bench: Path, bins: int = DEGREE_BINS) -> Network:
    nodes = pl.read_parquet(bench / "nodes.parquet")
    genes = nodes.filter(pl.col("node_type") == "GEN")["node_id"].to_list()
    gidx = {g: i for i, g in enumerate(genes)}
    tr = pl.read_parquet(bench / "triples.parquet").filter(~pl.col("is_inverse"))
    ntype = nodes.select("node_id", "node_type")

    def typed(rel: str, head: str, tail: str) -> pl.DataFrame:
        """Edges of one relation whose ends have the given node types."""
        sub = tr.filter(pl.col("relation") == rel).select("head_id", "tail_id")
        sub = sub.join(ntype.rename({"node_id": "head_id", "node_type": "head_type"}), on="head_id")
        sub = sub.join(ntype.rename({"node_id": "tail_id", "node_type": "tail_type"}), on="tail_id")
        return sub.filter((pl.col("head_type") == head) & (pl.col("tail_type") == tail)).select("head_id", "tail_id")

    ppi = typed("INTERACTS_WITH", "GEN", "GEN")
    rows = np.array([gidx[h] for h in ppi["head_id"]] + [gidx[t] for t in ppi["tail_id"]])
    cols = np.array([gidx[t] for t in ppi["tail_id"]] + [gidx[h] for h in ppi["head_id"]])
    n = len(genes)
    adj = sparse.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n, n))
    adj.data[:] = 1.0  # duplicate edges summed above; every edge counts as one step
    deg = np.asarray((adj > 0).sum(axis=1)).ravel()
    edges = np.unique(np.quantile(deg, np.linspace(0, 1, bins + 1)))
    degree_bin = np.clip(np.searchsorted(edges, deg, side="right") - 1, 0, len(edges) - 2)

    dis = typed("ASSOCIATED_WITH", "DIS", "GEN")
    dg: dict[str, list[int]] = {}
    for d, g in dis.iter_rows():
        dg.setdefault(d, []).append(gidx[g])
    disease_genes = {d: np.unique(v) for d, v in dg.items()}

    feats = pl.read_parquet(bench / "drug_features.parquet").select("drug_id", "target_action_indices")
    vocab = json.loads((bench / "target_vocab.json").read_text(encoding="utf-8"))
    by_index = {int(i): g for g, i in vocab.items()}
    drug_targets = {}
    for drug, idx in feats.iter_rows():
        t = sorted({gidx[by_index[i]] for i in (idx or []) if by_index.get(i) in gidx})
        if t:
            drug_targets[drug] = np.array(t)
    return Network(genes, adj, degree_bin, disease_genes, drug_targets)


def distance_to(net: Network, disease_genes: np.ndarray) -> np.ndarray:
    """Shortest path, in steps, from every gene to the nearest gene of the disease; unreachable genes get the longest + 1."""
    d = csgraph.dijkstra(net.adj, directed=False, indices=disease_genes, unweighted=True, min_only=True)
    finite = np.isfinite(d)
    d[~finite] = (d[finite].max() if finite.any() else 0.0) + 1.0
    return d


def score_disease(net: Network, drugs: Sequence[str], dist: np.ndarray) -> dict[str, dict[str, float]]:
    """``{"closest": {drug: score}, "z": {drug: score}}`` for one disease whose gene distances are ``dist``."""
    mu = np.zeros(DEGREE_BINS + 1)
    var = np.zeros(DEGREE_BINS + 1)
    for b in np.unique(net.degree_bin):
        v = dist[net.degree_bin == b]
        mu[b], var[b] = v.mean(), v.var()
    out: dict[str, dict[str, float]] = {m: {} for m in METHODS}
    for d in drugs:
        t = net.drug_targets[d]
        k = len(t)
        mean = dist[t].mean()
        expected = mu[net.degree_bin[t]].mean()
        sd = np.sqrt(var[net.degree_bin[t]].sum()) / k
        out["closest"][d] = -float(mean)
        out["z"][d] = -float((mean - expected) / sd) if sd > 1e-9 else 0.0
    return out


def proximity_scores(net: Network, ev: H.EvalSet, dist_cache: dict[str, np.ndarray] | None = None) -> dict[str, H.Scores]:
    """Scores of every drug in the eval pool that has a target, for every disease that has a gene.

    ``dist_cache`` keeps each disease's gene distances so ``overlap_breakdown`` does not compute them again."""
    dist_cache = {} if dist_cache is None else dist_cache
    drugs = sorted(d for d in ev.pool if d in net.drug_targets)
    scores: dict[str, H.Scores] = {m: {} for m in METHODS}
    for dis in ev.diseases:
        g = net.disease_genes.get(dis)
        if g is None or not len(g):
            continue
        if dis not in dist_cache:
            dist_cache[dis] = distance_to(net, g).astype(np.float32)
        s = score_disease(net, drugs, dist_cache[dis])
        for m in METHODS:
            scores[m][dis] = s[m]
    return scores


def priors(ev: H.EvalSet, cov: S.Covariates, net: Network, scored: Mapping[str, Mapping[str, float]]) -> dict[str, H.Scores]:
    """The disease-blind priors, restricted to the drugs and diseases proximity could score (the same support)."""
    out: dict[str, H.Scores] = {}
    cov = {d: {**c, "n_targets": float(len(net.drug_targets.get(d, ())))} for d, c in cov.items()}
    for name, (key, sign) in {"degree_prior": ("degree", 1.0), "ind_count_prior": ("n_ind", 1.0),
                              "contra_count_prior": ("n_contra", -1.0), "many_targets_prior": ("n_targets", 1.0),
                              "few_targets_prior": ("n_targets", -1.0)}.items():
        out[name] = {dis: {d: sign * float(cov.get(d, {}).get(key, 0.0)) for d in s} for dis, s in scored.items()}
    return out


def overlap_breakdown(net: Network, ev: H.EvalSet, dist_cache: Mapping[str, np.ndarray]) -> dict:
    """Where does the closeness signal come from: drugs whose target *is* a gene of the disease, or drugs merely near it?

    For the matched pairs both drugs can be scored on: how often the benefit and the harm drug have a target that is one
    of the disease's genes (distance 0), and the matched-pair accuracy of the ``closest`` score split by that.
    """
    hit_b, hit_h, win = [], [], []
    for dis, b, h in ev.matched.select("disease_id", "benefit_drug_id", "harm_drug_id").iter_rows():
        if dis not in dist_cache or b not in net.drug_targets or h not in net.drug_targets:
            continue
        d = dist_cache[dis]
        db, dh = d[net.drug_targets[b]], d[net.drug_targets[h]]
        hit_b.append(bool((db == 0).any()))
        hit_h.append(bool((dh == 0).any()))
        win.append(1.0 if db.mean() < dh.mean() else 0.5 if db.mean() == dh.mean() else 0.0)
    hit_b, hit_h, win = np.array(hit_b), np.array(hit_h), np.array(win)
    none, some = ~hit_b & ~hit_h, hit_b | hit_h

    def acc(mask: np.ndarray) -> dict:
        return {"matched_pair_acc": float(win[mask].mean()) if mask.any() else None, "pairs": int(mask.sum())}

    return {"benefit_drug_touches_disease_gene": float(hit_b.mean()), "harm_drug_touches_disease_gene": float(hit_h.mean()),
            "neither_touches": acc(none), "at_least_one_touches": acc(some), "all": acc(np.ones(len(win), bool))}


def _bootstrap(per_disease: Mapping[str, float], n: int = 2000, seed: int = 0) -> tuple[float, float]:
    v = np.array(list(per_disease.values()))
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(n, len(v)))].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def report(scores: H.Scores, ev: H.EvalSet, cov: S.Covariates) -> dict:
    pdm = H.per_disease_metrics(scores, ev)
    out: dict = {}
    for k in HEADLINE:
        if pdm.get(k):
            out[k] = float(np.mean(list(pdm[k].values())))
            out[f"{k}_ci"] = _bootstrap(pdm[k])
    for key in S.KEYS:
        out[f"sc_matched_{key}"] = S.matched_polarity(scores, ev, cov, key)
    out["n_diseases"] = len(pdm.get("polarity_auroc", {}))
    both = ev.matched.filter(pl.col("disease_id").is_in(list(scores)))
    n_both = sum(1 for dis, b, h in both.select("disease_id", "benefit_drug_id", "harm_drug_id").iter_rows()
                 if b in scores[dis] and h in scores[dis])
    out["matched_pairs_scored"] = n_both
    out["matched_pairs_total"] = int(ev.matched.height)
    return out


def run(bench: Path, splits: Sequence[str] = SPLIT_NAMES, partition: str = "test") -> dict:
    net = load_network(bench)
    labels = pl.read_parquet(bench / "labels_safety.parquet")
    matched = pl.read_parquet(bench / "matched_pairs.parquet")
    sizes = np.array([len(v) for v in net.disease_genes.values()])
    res: dict = {"network": {"genes": len(net.genes), "ppi_edges": int(net.adj.nnz // 2),
                             "drugs_with_targets": len(net.drug_targets), "diseases_with_genes": len(net.disease_genes),
                             "disease_genes_median": float(np.median(sizes)), "disease_genes_p90": float(np.quantile(sizes, 0.9))},
                 "splits": {}}
    for split in splits:
        ev = H.make_eval_set(labels, matched, split, partition)
        cov = S.covariates_from_bench(bench, split)
        cache: dict[str, np.ndarray] = {}
        scored = proximity_scores(net, ev, cache)
        rows = {f"proximity_{m}": report(scored[m], ev, cov) for m in METHODS}
        for name, sc in priors(ev, cov, net, scored["closest"]).items():
            rows[name] = report(sc, ev, cov)
        res["splits"][split] = rows
        res.setdefault("overlap", {})[split] = overlap_breakdown(net, ev, cache)
    return res


def to_markdown(res: dict) -> str:
    net = res["network"]
    lines = [f"Network: {net['genes']} genes, {net['ppi_edges']} interactions; {net['drugs_with_targets']} drugs with a target; "
             f"{net['diseases_with_genes']} diseases with genes (median {net['disease_genes_median']:.0f}, 90th percentile {net['disease_genes_p90']:.0f}).", ""]
    for split, rows in res["splits"].items():
        any_row = next(iter(rows.values()))
        lines += [f"### {split} (test): {any_row['matched_pairs_scored']} of {any_row['matched_pairs_total']} matched pairs scorable",
                  "", "| scorer | polarity AUROC | matched-pair acc | matched on degree | matched on n_contra | matched on n_ind |",
                  "|---|---|---|---|---|---|"]

        def f(v):
            return "-" if v is None else f"{v:.3f}"

        for name, r in rows.items():
            ci = r.get("polarity_auroc_ci")
            lines.append(f"| {name} | {f(r.get('polarity_auroc'))}" + (f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "") +
                         f" | {f(r.get('matched_pair_acc'))} | {f(r.get('sc_matched_degree'))} | "
                         f"{f(r.get('sc_matched_n_contra'))} | {f(r.get('sc_matched_n_ind'))} |")
        ov = res.get("overlap", {}).get(split)
        if ov:
            lines += [f"Where the signal comes from ({split}): a target of the benefit drug is a gene of the disease in "
                      f"{ov['benefit_drug_touches_disease_gene']:.1%} of pairs, of the harm drug in {ov['harm_drug_touches_disease_gene']:.1%}. "
                      f"Matched-pair accuracy of `closest`: {ov['neither_touches']['matched_pair_acc']:.3f} on the "
                      f"{ov['neither_touches']['pairs']} pairs where neither drug touches a disease gene, "
                      f"{ov['at_least_one_touches']['matched_pair_acc']:.3f} on the {ov['at_least_one_touches']['pairs']} where at least one does.", ""]
        lines.append("")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", type=Path, default=paths.release_dir())
    ap.add_argument("--out", type=Path, default=paths.results_dir() / "proximity")
    ap.add_argument("--splits", nargs="+", default=list(SPLIT_NAMES))
    a = ap.parse_args(argv)
    provenance.stamp(a.out, a.bench, command="polarity.experiments.proximity", splits=a.splits)
    a.out.mkdir(parents=True, exist_ok=True)
    res = run(a.bench, a.splits)
    (a.out / "summary.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    md = to_markdown(res)
    (a.out / "table.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
