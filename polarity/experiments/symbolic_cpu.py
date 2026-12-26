"""KEGG signed-path baseline on the real the benchmark (CPU; no training).

    python -m polarity.experiments.symbolic_cpu --bench data/releases/pilot --edges data/external/kegg_signed_edges.csv

Reports the baseline next to the disease-blind priors with the shortcut-robust metrics. Pairs with no pathway path are
omitted, so coverage is part of the result; a high polarity on a tiny covered subset is not comparable to a prior that
scores everything, hence the common-support rows.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from polarity.core import paths, provenance
import polars as pl

from polarity.models import symbolic
from polarity.eval import harness as H
from polarity.eval import shortcut as S
from polarity.core.schemas import SPLIT_NAMES


def gene_symbols(subgraph_dir: Path) -> dict[str, str]:
    """ENSG id -> HGNC symbol from the raw OptimusKG gene nodes (regex on the JSON; the full parse is huge)."""
    n = pl.read_parquet(Path(subgraph_dir) / "nodes.parquet").filter(pl.col("label") == "GEN")
    sym = n.select("id", pl.col("properties").str.extract(r'"symbol":"([^"]+)"', 1).alias("symbol")).drop_nulls()
    return dict(sym.iter_rows())


def run(bench: Path, edges: Path, out: Path, subgraph_dir: Path | None = None, splits=("warm", "cold_drug_tanimoto"), max_len: int = 3, decay: float = 0.5) -> dict:
    labels = pl.read_parquet(bench / "labels_safety.parquet")
    matched = pl.read_parquet(bench / "matched_pairs.parquet")
    scorer = symbolic.SignedPathScorer(symbolic.read_pathway_edges(edges), max_len=max_len, decay=decay)
    dt, dg = symbolic.load_benchmark_graph(bench, gene_symbols(subgraph_dir or paths.subgraph_dir()))
    res: dict = {"n_edges": sum(len(v) for v in scorer.adj.values()), "n_genes": len(scorer.nodes), "splits": {}}
    for split in splits:
        assert split in SPLIT_NAMES
        ev = H.make_eval_set(labels, matched, split, "test")
        cov = S.covariates_from_bench(bench, split)
        scores = symbolic.score_eval_set(scorer, ev, dt, dg)
        full = H.evaluate(scores, ev, covariates=cov)
        full.pop("per_disease", None)
        # common support with a degree prior restricted to the same (disease, drug) cells
        prior = S.prior_scores(ev, cov, "degree")
        cs_sym, cs_prior = H.common_support(scores, prior)
        evs = {"symbolic": H.evaluate(cs_sym, ev, covariates=cov), "degree_prior": H.evaluate(cs_prior, ev, covariates=cov)}
        for v in evs.values():
            v.pop("per_disease", None)
        res["splits"][split] = {"symbolic": full, "common_support": evs}
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", type=Path, default=paths.release_dir())
    ap.add_argument("--edges", type=Path, default=paths.external_dir() / "kegg_signed_edges.csv")
    ap.add_argument("--out", type=Path, default=paths.results_dir() / "symbolic_cpu")
    ap.add_argument("--subgraph-dir", type=Path, default=paths.subgraph_dir())
    a = ap.parse_args(argv)
    provenance.stamp(a.out, a.bench, command="polarity.experiments.symbolic_cpu", edges=a.edges.name)
    r = run(a.bench, a.edges, a.out, a.subgraph_dir)
    for split, v in r["splits"].items():
        s = v["symbolic"]
        print(split, {k: (None if s.get(k) is None else round(s[k], 3)) for k in
                      ("disease_coverage", "drug_coverage", "hits_at_10", "polarity_auroc", "sc_matched_degree", "sc_within_drug")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
