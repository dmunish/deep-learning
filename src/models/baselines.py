"""Training-free graph baselines (System S1 / M6).

Implements three baselines on `train_subgraph/` and exports M3-compliant JSONL predictions:
1. `degree_prior`: drug's total degree in the training subgraph.
2. `network_proximity`: negated mean shortest-path distance in `GEN-GEN` between
   the drug's targets (`DRG-GEN`) and the disease's associated genes (`DIS-GEN`).
3. `pathcount`: 2-hop common-neighbour counts (`drug -> gene -> disease` +
   `drug -> phenotype -> disease`).

Also wires `evaluate_predictions()` from `src/eval/metrics.py` to produce
`results/baselines.csv` and `validate_file()` from `src/eval/validate_predictions.py`.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import polars as pl

from src.data.target_loader import (
    assert_no_drg_dis_leakage,
    load_id_list,
    load_targets_from_parquet,
)
from src.eval.metrics import evaluate_predictions
from src.eval.validate_predictions import validate_file


def write_predictions_jsonl(
    rows: Iterable[dict[str, object]],
    out_path: Path,
) -> int:
    """Write prediction rows to JSONL, validating finite scores."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with out_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            score = float(row["score"])  # type: ignore[arg-type]
            if not math.isfinite(score):
                continue
            fh.write(json.dumps(row) + "\n")
            count += 1
    return count


class GraphBaselines:
    """In-memory index over `train_subgraph/` for S1 baseline scoring."""

    def __init__(self, edges_df: pl.DataFrame, max_gene_hops: int = 4) -> None:
        self.max_gene_hops = max_gene_hops
        self.drug_degree: dict[str, int] = defaultdict(int)
        self.drg_genes: dict[str, set[str]] = defaultdict(set)
        self.dis_genes: dict[str, set[str]] = defaultdict(set)
        self.drg_phes: dict[str, set[str]] = defaultdict(set)
        self.dis_phes: dict[str, set[str]] = defaultdict(set)
        self.gen_adj: dict[str, set[str]] = defaultdict(set)

        for row in edges_df.select(["from", "to", "label"]).iter_rows():
            src, dst, lbl = str(row[0]), str(row[1]), str(row[2])
            if lbl.startswith("DRG-"):
                self.drug_degree[src] += 1
            if lbl.endswith("-DRG"):
                self.drug_degree[dst] += 1

            if lbl == "DRG-GEN":
                self.drg_genes[src].add(dst)
            elif lbl == "DIS-GEN":
                self.dis_genes[src].add(dst)
            elif lbl == "DRG-PHE":
                self.drg_phes[src].add(dst)
            elif lbl == "DIS-PHE":
                self.dis_phes[src].add(dst)
            elif lbl == "GEN-GEN":
                self.gen_adj[src].add(dst)
                self.gen_adj[dst].add(src)

        self._gene_dist_cache: dict[str, dict[str, int]] = {}

    def _bfs_from_gene_set(self, seeds: set[str]) -> dict[str, int]:
        """Multi-source BFS distances from `seeds` in `GEN-GEN` up to `max_gene_hops`."""
        dist: dict[str, int] = {g: 0 for g in seeds}
        q: deque[str] = deque(seeds)
        while q:
            cur = q.popleft()
            d = dist[cur]
            if d >= self.max_gene_hops:
                continue
            for nxt in self.gen_adj.get(cur, ()):
                if nxt not in dist:
                    dist[nxt] = d + 1
                    q.append(nxt)
        return dist

    def score_degree_prior(
        self,
        diseases: Sequence[str],
        candidate_drugs: Sequence[str],
        split_id: str = "test_v1",
    ) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        for dis_id in diseases:
            for drg_id in candidate_drugs:
                if drg_id not in self.drug_degree:
                    continue
                rows.append(
                    {
                        "disease_id": dis_id,
                        "drug_id": drg_id,
                        "score": float(self.drug_degree[drg_id]),
                        "model_name": "degree_prior",
                        "split_id": split_id,
                    }
                )
        return rows

    def score_network_proximity(
        self,
        diseases: Sequence[str],
        candidate_drugs: Sequence[str],
        split_id: str = "test_v1",
    ) -> list[dict[str, object]]:
        """Negated mean shortest-path distance from drug targets to nearest disease gene."""
        rows: list[dict[str, object]] = []
        for dis_id in diseases:
            d_genes = self.dis_genes.get(dis_id)
            if not d_genes:
                continue
            dist_map = self._gene_dist_cache.get(dis_id)
            if dist_map is None:
                dist_map = self._bfs_from_gene_set(d_genes)
                self._gene_dist_cache[dis_id] = dist_map

            for drg_id in candidate_drugs:
                r_genes = self.drg_genes.get(drg_id)
                if not r_genes:
                    continue
                dists = [dist_map.get(g, self.max_gene_hops + 1) for g in r_genes]
                mean_dist = sum(dists) / len(dists)
                rows.append(
                    {
                        "disease_id": dis_id,
                        "drug_id": drg_id,
                        "score": float(-mean_dist),
                        "model_name": "network_proximity",
                        "split_id": split_id,
                    }
                )
        return rows

    def score_pathcount(
        self,
        diseases: Sequence[str],
        candidate_drugs: Sequence[str],
        split_id: str = "test_v1",
    ) -> list[dict[str, object]]:
        """Count 2-hop paths via shared genes and shared phenotypes."""
        rows: list[dict[str, object]] = []
        for dis_id in diseases:
            d_genes = self.dis_genes.get(dis_id, set())
            d_phes = self.dis_phes.get(dis_id, set())
            for drg_id in candidate_drugs:
                if drg_id not in self.drug_degree:
                    continue
                g_cnt = len(self.drg_genes.get(drg_id, set()) & d_genes)
                p_cnt = len(self.drg_phes.get(drg_id, set()) & d_phes)
                rows.append(
                    {
                        "disease_id": dis_id,
                        "drug_id": drg_id,
                        "score": float(g_cnt + p_cnt),
                        "model_name": "pathcount_2hop",
                        "split_id": split_id,
                    }
                )
        return rows


def evaluate_baselines_to_csv(
    pred_paths: Mapping[str, Path],
    sets_df: pl.DataFrame,
    drug_degrees: Mapping[str, int],
    out_csv: Path,
    *,
    candidate_pool: Sequence[str] | None = None,
    matched_pairs_df: pl.DataFrame | None = None,
    harm_tiers: Sequence[int] = (1,),
    n_draws: int = 100,
    n_boot: int = 1000,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Validate baseline JSONLs and write M5 evaluation metrics to `out_csv`."""
    pool_set = set(candidate_pool) if candidate_pool is not None else None
    degree_subset = (
        {d: int(drug_degrees.get(d, 0)) for d in candidate_pool}
        if candidate_pool is not None
        else {d: int(deg) for d, deg in drug_degrees.items()}
    )

    benefit_by_dis: dict[str, set[str]] = defaultdict(set)
    for row in sets_df.filter(pl.col("label") == "benefit").select(["disease_id", "drug_id"]).iter_rows():
        dis_id, drg_id = str(row[0]), str(row[1])
        if pool_set is None or drg_id in pool_set:
            benefit_by_dis[dis_id].add(drg_id)

    matched_by_dis: dict[str, list[tuple[str, str]]] | None = None
    if matched_pairs_df is not None and matched_pairs_df.height > 0:
        matched_by_dis = defaultdict(list)
        for row in matched_pairs_df.select(["disease_id", "benefit_drug_id", "harm_drug_id"]).iter_rows():
            matched_by_dis[str(row[0])].append((str(row[1]), str(row[2])))

    csv_rows: list[dict[str, Any]] = []
    for model_label, jsonl_path in pred_paths.items():
        errs, _ = validate_file(jsonl_path, candidate_pool=pool_set, strict_pool=False)
        if errs:
            raise ValueError(f"Baseline file {jsonl_path} failed schema validation: {errs[:5]}")
        preds_df = pl.read_ndjson(jsonl_path)

        for tier in harm_tiers:
            harm_by_dis: dict[str, set[str]] = defaultdict(set)
            tier_df = sets_df.filter((pl.col("label") == "harm") & (pl.col("tier") == int(tier)))
            for row in tier_df.select(["disease_id", "drug_id"]).iter_rows():
                dis_id, drg_id = str(row[0]), str(row[1])
                if pool_set is None or drg_id in pool_set:
                    harm_by_dis[dis_id].add(drg_id)

            eligible_now = {d for d in (set(benefit_by_dis) & set(harm_by_dis)) if benefit_by_dis[d] and harm_by_dis[d]}
            if not eligible_now:
                continue

            res = evaluate_predictions(
                preds_df=preds_df,
                benefit_by_disease=benefit_by_dis,
                harm_by_disease=harm_by_dis,
                drug_degrees=degree_subset,
                matched_pairs_by_disease=matched_by_dis,
                n_draws=n_draws,
                n_boot=n_boot,
                seed=seed,
            )
            for scope in ("normalized_recovery", "benchmark_score"):
                for metric_name, vals in res[scope].items():
                    csv_rows.append(
                        {
                            "model": model_label,
                            "tier": f"tier_{tier}",
                            "scope": scope,
                            "metric": metric_name,
                            "mean": vals["mean"],
                            "ci_lo": vals["ci_lo"],
                            "ci_hi": vals["ci_hi"],
                            "n_diseases": vals["n"],
                            "coverage": res["coverage"],
                        }
                    )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["model", "tier", "scope", "metric", "mean", "ci_lo", "ci_hi", "n_diseases", "coverage"]
    with out_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)
    return csv_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run M6 trivial graph baselines on train_subgraph.")
    parser.add_argument("--train-edges", type=Path, required=True, help="Path to train_subgraph/edges.parquet")
    parser.add_argument("--diseases", type=Path, default=None, help="Text file of eligible test disease IDs")
    parser.add_argument("--pool", type=Path, default=None, help="Text file of candidate test drug IDs")
    parser.add_argument("--sets", type=Path, default=None, help="Optional data/harm_benefit_sets.parquet")
    parser.add_argument("--splits", type=Path, default=None, help="Optional data/splits_v1.parquet")
    parser.add_argument("--split-name", choices=["train", "cal", "test"], default="test")
    parser.add_argument("--matched-pairs", type=Path, default=None, help="Optional data/matched_pairs_v1.parquet")
    parser.add_argument("--harm-tiers", type=int, nargs="+", default=[1])
    parser.add_argument("--out-dir", type=Path, default=Path("results/preds"))
    parser.add_argument("--out-csv", type=Path, default=Path("results/baselines.csv"))
    parser.add_argument("--split-id", type=str, default="test_v1")
    args = parser.parse_args()

    edges_df = pl.read_parquet(args.train_edges)
    if args.sets is not None and args.splits is not None:
        diseases, pool = load_targets_from_parquet(args.sets, args.splits, split_name=args.split_name)
    elif args.diseases is not None and args.pool is not None:
        diseases = load_id_list(args.diseases)
        pool = load_id_list(args.pool)
    else:
        parser.error("Provide either (--sets and --splits) or (--diseases and --pool).")

    if args.splits is not None:
        splits_df = pl.read_parquet(args.splits)
        held_out = set(splits_df.filter(pl.col("split").is_in(["cal", "test"]))["drug_id"].cast(pl.String).to_list())
        drg_dis_rows = edges_df.filter(pl.col("label") == "DRG-DIS").select(["from", "to", "label"]).iter_rows(named=True)
        assert_no_drg_dis_leakage(drg_dis_rows, held_out)

    gb = GraphBaselines(edges_df)
    pred_paths = {
        "degree_prior": args.out_dir / "degree.jsonl",
        "network_proximity": args.out_dir / "proximity.jsonl",
        "pathcount_2hop": args.out_dir / "pathcount.jsonl",
    }
    write_predictions_jsonl(gb.score_degree_prior(diseases, pool, args.split_id), pred_paths["degree_prior"])
    write_predictions_jsonl(gb.score_network_proximity(diseases, pool, args.split_id), pred_paths["network_proximity"])
    write_predictions_jsonl(gb.score_pathcount(diseases, pool, args.split_id), pred_paths["pathcount_2hop"])

    for p in pred_paths.values():
        errs, _ = validate_file(p, candidate_pool=set(pool), strict_pool=False)
        if errs:
            raise ValueError(f"Generated baseline file {p} failed validation: {errs[:5]}")

    if args.sets is not None:
        sets_df = pl.read_parquet(args.sets)
        mp_df = pl.read_parquet(args.matched_pairs) if args.matched_pairs is not None else None
        evaluate_baselines_to_csv(
            pred_paths=pred_paths,
            sets_df=sets_df,
            drug_degrees=gb.drug_degree,
            out_csv=args.out_csv,
            candidate_pool=pool,
            matched_pairs_df=mp_df,
            harm_tiers=args.harm_tiers,
        )


if __name__ == "__main__":
    main()
