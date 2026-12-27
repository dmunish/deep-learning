"""X13: does the mechanism score (network proximity) read the answer off the disease-gene edges?

The proximity score of X10 asks whether a drug's targets lie close to the genes of a disease. The disease-gene edges of the
benchmark are Open Targets associations with an overall score of at least 0.30. That overall score adds up evidence from many
sources, one of which is *clinical precedence*: drugs in clinical trials or on the market for the disease and the genes they
target. If an edge is only there because of such a drug, then a helpful drug can look close to its disease just because it is
the drug that put the edge there. For a drug in the test set that would leak the label.

Two checks, both for the test pairs of one split (default ``cold_drug_tanimoto``):

* **Without clinical evidence.** The overall score of every edge is recomputed from Open Targets' per-source scores with the
  clinical-precedence source left out (the recomputation reproduces Open Targets' own overall score to 1e-5). Edges that
  fall below 0.30 are dropped and the mechanism score is rerun on the same diseases.
* **Without the targets of known helpful drugs.** Cruder and more severe, and needing no outside data: every gene that is a
  target of any drug known to help the disease is removed from that disease. This removes more than the leak can explain, so it
  is a lower bound on what the score keeps.

Each removal is paired with a control that removes the same number of random genes from each disease, so that a drop caused
only by having fewer genes is not read as leakage.

The per-source scores come from the Open Targets Platform API (public disease ids only are sent) and are cached in
``data/external/ot/disease_gene_scores.csv``; the current release can differ a little from the one OptimusKG was built on,
so the check also reports how many of our edges Open Targets still has.

    python -m polarity.experiments.gene_leakage fetch --bench data/releases/1.0     # needs network, small
    python -m polarity.experiments.gene_leakage run   --bench data/releases/1.0 --out results/1.0/gene_leakage
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import json
import math
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np
import polars as pl

from polarity.core import config, paths, provenance
from polarity.eval import harness as H
from polarity.eval import shortcut as S
from polarity.experiments import proximity as P

SPLIT = "cold_drug_tanimoto"
CUTOFF = float(config.section("benchmark")["subgraph"]["dis_gen_cutoff"])
API = "https://api.platform.opentargets.org/api/v4/graphql"
DRUG_SOURCES = ("clinical_precedence", "chembl")  # Open Targets names for the drug-evidence source (renamed between releases)
WEIGHTS = {"europepmc": 0.2, "expression_atlas": 0.2, "impc": 0.2}  # every other source counts fully
QUERY = ("query($id:String!,$i:Int!,$n:Int!){disease(efoId:$id){associatedTargets(page:{index:$i,size:$n})"
         "{rows{target{id} score datasourceScores{id score}}}} meta{dataVersion{year month}}}")
SEARCH = 'query($q:String!){search(queryString:$q, entityNames:["disease"], page:{index:0,size:5}){hits{id name}}}'
FIELDS = ["disease_id", "ot_id", "gene_id", "score", "score_without_drugs", "drug_score"]
CACHE = "ot/disease_gene_scores.csv"
RANDOM_SEEDS = (0, 1, 2)
HEAD = ("polarity_auroc", "matched_pair_acc")


def overall_score(sources: Mapping[str, float], skip: Sequence[str] = ()) -> float:
    """Open Targets' overall association score: weighted source scores, sorted down, summed as s_i / i^2, scaled by pi^2/6."""
    s = sorted((WEIGHTS.get(k, 1.0) * v for k, v in sources.items() if k not in skip), reverse=True)
    return sum(v / (i + 1) ** 2 for i, v in enumerate(s)) / (math.pi ** 2 / 6)


# ----------------------------------------------------------------------------- fetching


def post(body: bytes, *, retries: int = 4, timeout: int = 90) -> dict:
    last: Exception | None = None
    for i in range(retries):
        try:
            req = urllib.request.Request(API, data=body, headers={"Content-Type": "application/json", "User-Agent": "research-benchmark-builder/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.load(r)
        except Exception as e:  # noqa: BLE001 - retry any transient failure
            last = e
            time.sleep(2.0 * (i + 1))
    raise RuntimeError(f"Open Targets query failed: {last}")


def fetch_disease(send: Callable[[bytes], dict], disease_id: str, cutoff: float = CUTOFF, page: int = 500, max_pages: int = 40) -> tuple[list[dict] | None, str | None]:
    """Rows (``gene_id, score, score_without_drugs, drug_score``) of every target whose overall score is at least ``cutoff``.

    ``(None, version)`` when Open Targets does not know the disease id. Rows come sorted by score, so paging stops at the first score below the cutoff."""
    rows: list[dict] = []
    version = None
    for i in range(max_pages):
        res = send(json.dumps({"query": QUERY, "variables": {"id": disease_id, "i": i, "n": page}}).encode())
        if res.get("errors"):
            raise RuntimeError(f"Open Targets error for {disease_id}: {res['errors'][:1]}")
        dv = (res["data"].get("meta") or {}).get("dataVersion") or {}
        version = f"{dv.get('year')}.{dv.get('month')}" if dv else version
        dis = res["data"]["disease"]
        if dis is None:
            return None, version
        got = dis["associatedTargets"]["rows"]
        for r in got:
            if r["score"] < cutoff:
                return rows, version
            src = {x["id"]: float(x["score"]) for x in r["datasourceScores"]}
            rows.append({"gene_id": r["target"]["id"], "score": float(r["score"]), "score_without_drugs": overall_score(src, DRUG_SOURCES),
                         "drug_score": max((src.get(k, 0.0) for k in DRUG_SOURCES), default=0.0)})
        if len(got) < page:
            break
    return rows, version


def find_by_name(send: Callable[[bytes], dict], name: str) -> str | None:
    """Current Open Targets id of the disease with exactly this name (ignoring case), if there is one among the top hits."""
    hits = send(json.dumps({"query": SEARCH, "variables": {"q": name}}).encode())["data"]["search"]["hits"]
    same = [h["id"] for h in hits if h["name"].strip().lower() == name.strip().lower()]
    return same[0] if same else None


def fetch_all(diseases: Sequence[str], out_csv: Path, send: Callable[[bytes], dict] = post, workers: int = 4,
              names: Mapping[str, str] | None = None) -> dict:
    """Fetch the sources of every disease and write one csv (plus ``<name>.json`` with the release and the unknown ids).

    Ids Open Targets no longer knows (retired EFO terms) are looked up once by exact name; ``ot_id`` records the id used."""
    def one(d: str):
        rows, version = fetch_disease(send, d)
        used = d
        if rows is None and names and names.get(d):
            new = find_by_name(send, names[d])
            if new and new != d:
                rows, version = fetch_disease(send, new)
                used = new if rows is not None else d
        return d, used, rows, version

    with ThreadPoolExecutor(workers) as pool:
        got = list(pool.map(one, diseases))
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for d, used, rows, _ in sorted(got, key=lambda t: t[0]):
            for r in sorted(rows or [], key=lambda r: r["gene_id"]):
                w.writerow({"disease_id": d, "ot_id": used, **r})
    versions = sorted({v for *_, v in got if v})
    info = {"open_targets_release": versions, "diseases_asked": len(diseases), "diseases_unknown": sorted(d for d, _, rows, _ in got if rows is None),
            "diseases_found_by_name": sorted(d for d, used, rows, _ in got if rows is not None and used != d),
            "cutoff": CUTOFF, "drug_sources": list(DRUG_SOURCES), "weights": WEIGHTS}
    out_csv.with_suffix(".json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    return info


# ----------------------------------------------------------------------------- the check


def test_diseases(bench: Path, split: str = SPLIT) -> list[str]:
    m = pl.read_parquet(bench / "matched_pairs.parquet").filter((pl.col("split_name") == split) & (pl.col("split_partition") == "test"))
    return sorted(m["disease_id"].unique().to_list())


def drug_dependent_genes(ot: pl.DataFrame, cutoff: float = CUTOFF) -> dict[str, set[str]]:
    """Per disease, the genes that clear the cutoff only because of drug evidence."""
    dep = ot.filter((pl.col("score") >= cutoff) & (pl.col("score_without_drugs") < cutoff))
    out: dict[str, set[str]] = {}
    for d, g in dep.select("disease_id", "gene_id").iter_rows():
        out.setdefault(d, set()).add(g)
    return out


def helpful_drug_targets(bench: Path, net: P.Network, diseases: Sequence[str]) -> dict[str, set[int]]:
    """Per disease, the gene indices that are targets of any drug known to help it (any partition: the strictest reading)."""
    lab = pl.read_parquet(bench / "labels_safety.parquet").filter((pl.col("tier") == "indication") & pl.col("disease_id").is_in(list(diseases)))
    out: dict[str, set[int]] = {}
    for dis, drug in lab.select("disease_id", "drug_id").iter_rows():
        t = net.drug_targets.get(drug)
        if t is not None:
            out.setdefault(dis, set()).update(int(x) for x in t)
    return out


def remove(net: P.Network, genes: Mapping[str, np.ndarray], drop: Mapping[str, set[int]]) -> dict[str, np.ndarray]:
    """Disease genes with the ``drop`` genes taken out; diseases left with no gene disappear."""
    out = {}
    for d, g in genes.items():
        keep = np.array([x for x in g if x not in drop.get(d, ())], dtype=g.dtype)
        if len(keep):
            out[d] = keep
    return out


def random_drop(genes: Mapping[str, np.ndarray], drop: Mapping[str, set[int]], seed: int) -> dict[str, set[int]]:
    """For each disease, as many random genes as ``drop`` removes (so the control has the same number of genes left)."""
    rng = np.random.default_rng(seed)
    out: dict[str, set[int]] = {}
    for d in sorted(genes):
        k = len(drop.get(d, ()))
        if k:
            out[d] = {int(x) for x in rng.choice(genes[d], size=min(k, len(genes[d])), replace=False)}
    return out


def score_with(net: P.Network, genes: Mapping[str, np.ndarray], ev: H.EvalSet, cov: S.Covariates) -> dict:
    sub = dataclasses.replace(net, disease_genes=dict(genes))
    scored = P.proximity_scores(sub, ev, {})["closest"]
    return P.report(scored, ev, cov)


def summarise(r: dict) -> dict:
    out = {k: r.get(k) for k in HEAD}
    out["polarity_auroc_ci"], out["matched_pair_acc_ci"] = r.get("polarity_auroc_ci"), r.get("matched_pair_acc_ci")
    out["diseases"], out["pairs"] = r["n_diseases"], r["matched_pairs_scored"]
    return out


def run(bench: Path, ot_csv: Path, split: str = SPLIT) -> dict:
    net = P.load_network(bench)
    labels = pl.read_parquet(bench / "labels_safety.parquet")
    matched = pl.read_parquet(bench / "matched_pairs.parquet")
    ev = H.make_eval_set(labels, matched, split, "test")
    cov = S.covariates_from_bench(bench, split)
    info = json.loads(ot_csv.with_suffix(".json").read_text(encoding="utf-8"))
    ot = pl.read_csv(ot_csv)
    asked = set(test_diseases(bench, split))  # the diseases of the matched pairs: the ones that were fetched
    known = asked - set(info["diseases_unknown"])
    genes = {d: g for d, g in net.disease_genes.items() if d in known}
    gene_ids = net.genes

    # how well do the current Open Targets scores agree with the edges we have, and how much depends on drug evidence?
    has = ot.select("disease_id", "gene_id", "score", "score_without_drugs").to_dicts()
    ot_edges = {(r["disease_id"], r["gene_id"]): r for r in has}
    ours = {(d, gene_ids[i]) for d, g in genes.items() for i in g}
    confirmed = [e for e in ours if e in ot_edges]
    dependent = [e for e in confirmed if ot_edges[e]["score_without_drugs"] < CUTOFF]
    dep_by_dis = drug_dependent_genes(ot)
    gidx = {g: i for i, g in enumerate(gene_ids)}
    drop_ot = {d: {gidx[g] for g in gs if g in gidx} for d, gs in dep_by_dis.items() if d in genes}
    drop_ot = {d: {i for i in s if i in set(genes[d].tolist())} for d, s in drop_ot.items()}
    helpful = helpful_drug_targets(bench, net, list(genes))
    helpful = {d: {i for i in s if i in set(genes[d].tolist())} for d, s in helpful.items() if d in genes}

    res: dict = {"split": split, "open_targets_release": info["open_targets_release"], "cutoff": CUTOFF,
                 "ot_csv_sha256": hashlib.sha256(ot_csv.read_bytes()).hexdigest(),
                 "diseases": {"test": len(asked), "unknown_to_open_targets": len(asked & set(info["diseases_unknown"])),
                              "found_by_name": len(asked & set(info["diseases_found_by_name"])), "with_genes_and_known": len(genes)},
                 "edges": {"ours": len(ours), "still_in_open_targets": len(confirmed), "need_drug_evidence": len(dependent),
                           "share_in_open_targets": len(confirmed) / max(len(ours), 1), "share_need_drug_evidence_of_confirmed": len(dependent) / max(len(confirmed), 1),
                           "share_need_drug_evidence_of_ours": len(dependent) / max(len(ours), 1)},
                 "variants": {}}
    for name, drop in (("without_drug_evidence", drop_ot), ("without_helpful_drug_targets", helpful)):
        kept = remove(net, genes, drop)
        support = {d: g for d, g in genes.items() if d in kept}
        row = {"diseases_with_genes_left": len(kept), "genes_removed": sum(len(v) for v in drop.values()),
               "genes_before": int(sum(len(g) for g in support.values())), "genes_after": int(sum(len(g) for g in kept.values())),
               "original": summarise(score_with(net, support, ev, cov)), "removed": summarise(score_with(net, kept, ev, cov))}
        ctrl = []
        for seed in RANDOM_SEEDS:
            ctrl.append(summarise(score_with(net, remove(net, support, random_drop(support, {d: drop.get(d, set()) for d in support}, seed)), ev, cov)))
        row["random_control"] = {k: {"mean": float(np.mean([c[k] for c in ctrl])), "min": float(np.min([c[k] for c in ctrl])), "max": float(np.max([c[k] for c in ctrl]))} for k in HEAD}
        row["random_control"]["seeds"] = list(RANDOM_SEEDS)
        res["variants"][name] = row
    return res


def to_markdown(res: dict) -> str:
    e, d = res["edges"], res["diseases"]
    lines = [f"### Disease-gene edges and known-drug evidence ({res['split']} test diseases)", "",
             f"Open Targets release {', '.join(res['open_targets_release'])}. {d['test']} diseases in the matched test pairs; {d['unknown_to_open_targets']} are not in that release "
             f"({d['found_by_name']} others were found there by exact name, their ids having been retired); {d['with_genes_and_known']} have genes in our graph and are checked.", "",
             f"Of our {e['ours']} edges, Open Targets still scores {e['still_in_open_targets']} ({e['share_in_open_targets']:.1%}) at {res['cutoff']} or more. "
             f"{e['need_drug_evidence']} of those ({e['share_need_drug_evidence_of_confirmed']:.1%}) fall below the cutoff without clinical-precedence evidence "
             f"({e['share_need_drug_evidence_of_ours']:.1%} of all our edges).", "",
             "| edges removed | what | diseases | pairs | polarity AUROC | matched-pair acc |", "|---|---|---|---|---|---|"]

    def f(r, k):
        v, ci = r[k], r.get(f"{k}_ci")
        return f"{v:.3f}" + (f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "")

    for name, v in res["variants"].items():
        for label, r in (("all edges kept", v["original"]), ("edges removed", v["removed"])):
            lines.append(f"| {name} | {label} | {r['diseases']} | {r['pairs']} | {f(r, 'polarity_auroc')} | {f(r, 'matched_pair_acc')} |")
        c = v["random_control"]
        lines.append(f"| {name} | same number of random genes removed (mean of {len(c['seeds'])}) | same | same | {c['polarity_auroc']['mean']:.3f} | {c['matched_pair_acc']['mean']:.3f} |")
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["fetch", "run"])
    ap.add_argument("--bench", type=Path, default=paths.release_dir())
    ap.add_argument("--out", type=Path, default=paths.results_dir() / "gene_leakage")
    ap.add_argument("--cache", type=Path, default=paths.external_dir() / CACHE)
    ap.add_argument("--split", default=SPLIT)
    a = ap.parse_args(argv)
    if a.mode == "fetch":
        nodes = pl.read_parquet(a.bench / "nodes.parquet").filter(pl.col("node_type") == "DIS")
        info = fetch_all(test_diseases(a.bench, a.split), a.cache, names=dict(zip(nodes["node_id"].to_list(), nodes["name"].to_list())))
        print(json.dumps({k: (len(v) if k.startswith("diseases_") and isinstance(v, list) else v) for k, v in info.items()}, indent=1))
        return 0
    provenance.stamp(a.out, a.bench, command="polarity.experiments.gene_leakage", split=a.split)
    a.out.mkdir(parents=True, exist_ok=True)
    res = run(a.bench, a.cache, a.split)
    (a.out / "summary.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    md = to_markdown(res)
    (a.out / "table.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
