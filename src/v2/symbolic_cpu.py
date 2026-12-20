"""KEGG signed-path baseline on the real Benchmark v2 (CPU; no training).

    python -m src.v2.symbolic_cpu --bench data/benchmark_v2 --edges data/external/kegg_signed_edges.csv

Reports the baseline next to the disease-blind priors with the shortcut-robust metrics. Pairs with no pathway path are
omitted, so coverage is part of the result; a high polarity on a tiny covered subset is not comparable to a prior that
scores everything, hence the common-support rows.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

from src.v2 import symbolic
from src.v2.eval import harness as H
from src.v2.eval import shortcut as S
from src.v2.schemas import SPLIT_NAMES


def gene_symbols(data_dir: Path) -> dict[str, str]:
    """ENSG id -> HGNC symbol from the raw OptimusKG gene nodes (regex on the JSON; the full parse is huge)."""
    n = pl.read_parquet(Path(data_dir) / "drug_centric_subgraph" / "nodes.parquet").filter(pl.col("label") == "GEN")
    sym = n.select("id", pl.col("properties").str.extract(r'"symbol":"([^"]+)"', 1).alias("symbol")).drop_nulls()
    return dict(sym.iter_rows())


def run(bench: Path, edges: Path, out: Path, data_dir: Path = Path("data"), splits=("warm", "cold_drug_tanimoto"), max_len: int = 3, decay: float = 0.5) -> dict:
    labels = pl.read_parquet(bench / "labels_safety.parquet")
    matched = pl.read_parquet(bench / "matched_pairs.parquet")
    scorer = symbolic.SignedPathScorer(symbolic.read_pathway_edges(edges), max_len=max_len, decay=decay)
    dt, dg = symbolic.load_benchmark_graph(bench, gene_symbols(data_dir))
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
    ap.add_argument("--bench", type=Path, default=Path("data/benchmark_v2"))
    ap.add_argument("--edges", type=Path, default=Path("data/external/kegg_signed_edges.csv"))
    ap.add_argument("--out", type=Path, default=Path("results/symbolic_cpu"))
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    a = ap.parse_args(argv)
    r = run(a.bench, a.edges, a.out, a.data_dir)
    for split, v in r["splits"].items():
        s = v["symbolic"]
        print(split, {k: (None if s.get(k) is None else round(s[k], 3)) for k in
                      ("disease_coverage", "drug_coverage", "hits_at_10", "polarity_auroc", "sc_matched_degree", "sc_within_drug")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
