"""Training-free graph baselines (System S1 / M6).

Implements three baselines on `train_subgraph/` and exports M3-compliant JSONL predictions:
1. `degree_prior`: drug's total degree in the training subgraph.
2. `network_proximity`: negated mean shortest-path distance in `GEN-GEN` between
   the drug's targets (`DRG-GEN`) and the disease's associated genes (`DIS-GEN`).
3. `pathcount`: 2-hop common-neighbour counts (`drug -> gene -> disease` +
   `drug -> phenotype -> disease`).
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict, deque
from pathlib import Path
from typing import Iterable, Sequence

import polars as pl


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


def main() -> None:
    parser = argparse.ArgumentParser(description="Run M6 trivial graph baselines on train_subgraph.")
    parser.add_argument("--train-edges", type=Path, required=True, help="Path to train_subgraph/edges.parquet")
    parser.add_argument("--diseases", type=Path, required=True, help="Text file of eligible test disease IDs")
    parser.add_argument("--pool", type=Path, required=True, help="Text file of candidate test drug IDs")
    parser.add_argument("--out-dir", type=Path, default=Path("results/preds"))
    parser.add_argument("--split-id", type=str, default="test_v1")
    args = parser.parse_args()

    edges_df = pl.read_parquet(args.train_edges)
    diseases = [x.strip() for x in args.diseases.read_text(encoding="utf-8").splitlines() if x.strip()]
    pool = [x.strip() for x in args.pool.read_text(encoding="utf-8").splitlines() if x.strip()]

    gb = GraphBaselines(edges_df)
    write_predictions_jsonl(gb.score_degree_prior(diseases, pool, args.split_id), args.out_dir / "degree.jsonl")
    write_predictions_jsonl(gb.score_network_proximity(diseases, pool, args.split_id), args.out_dir / "proximity.jsonl")
    write_predictions_jsonl(gb.score_pathcount(diseases, pool, args.split_id), args.out_dir / "pathcount.jsonl")


if __name__ == "__main__":
    main()
