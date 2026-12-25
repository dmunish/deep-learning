"""Build the drug-centric subgraph from OptimusKG (the root of the whole data chain).

    python -m polarity.data.subgraph                      # download OptimusKG via its Python package, then build
    python -m polarity.data.subgraph --lcc-nodes N.parquet --lcc-edges E.parquet   # from local copies

Output: ``<data>/processed/subgraph/{nodes,edges}.parquet`` plus ``stats.json`` next to them.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import polars as pl

from polarity.core import config, paths

_SG = config.section("benchmark")["subgraph"]


def build_drug_centric_subgraph(
    nodes: pl.DataFrame,
    edges: pl.DataFrame,
    *,
    dis_gen_cutoff: float = _SG["dis_gen_cutoff"],
    base_labels: Sequence[str] = tuple(_SG["base_labels"]),
) -> tuple[pl.DataFrame, pl.DataFrame, dict[str, Any]]:
    """Keep the base relation types plus strong disease-gene edges, then drop nodes no kept edge touches."""
    base_edges = edges.filter(pl.col("label").is_in(list(base_labels)))
    top_dis_gen = edges.filter(
        (pl.col("label") == "DIS-GEN")
        & (pl.col("properties").str.json_path_match("$.evidence_score").cast(pl.Float64) >= dis_gen_cutoff)
    )
    sub_edges = pl.concat([base_edges, top_dis_gen])
    active = pl.concat([sub_edges.select(pl.col("from").alias("id")), sub_edges.select(pl.col("to").alias("id"))]).unique()
    sub_nodes = nodes.join(active, on="id", how="semi")

    def counts(df: pl.DataFrame) -> dict[str, int]:
        return {str(k): int(v) for k, v in df.group_by("label").len().sort("len", descending=True).iter_rows()}

    stats: dict[str, Any] = {
        "source_graph": "OptimusKG LCC",
        "dis_gen_cutoff": {"field": "evidence_score", "operator": ">=", "value": dis_gen_cutoff},
        "total_nodes": sub_nodes.height,
        "total_edges": sub_edges.height,
        "node_counts_by_label": counts(sub_nodes),
        "edge_counts_by_label": counts(sub_edges),
    }
    return sub_nodes, sub_edges, stats


def load_optimuskg_lcc() -> tuple[pl.DataFrame, pl.DataFrame]:  # pragma: no cover - network
    """Download the largest connected component through the ``optimuskg`` package (Harvard Dataverse).

    Dataverse rejects the default Python user agent, so the package's HTTP session is given a browser-like one.
    """
    try:
        import optimuskg
        import optimuskg._dataverse as dv
        import requests
    except ImportError as e:
        raise SystemExit("needs `pip install optimuskg` (see config/sources.yaml)") from e
    session = requests.Session()
    session.headers.update({"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"})
    dv.requests = session
    return optimuskg.load_graph(lcc=True)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lcc-nodes", type=Path, default=None)
    ap.add_argument("--lcc-edges", type=Path, default=None)
    ap.add_argument("--dis-gen-cutoff", type=float, default=_SG["dis_gen_cutoff"])
    ap.add_argument("--out-dir", type=Path, default=paths.subgraph_dir())
    a = ap.parse_args(argv)
    if a.lcc_nodes and a.lcc_edges:
        nodes, edges = pl.read_parquet(a.lcc_nodes), pl.read_parquet(a.lcc_edges)
    else:
        nodes, edges = load_optimuskg_lcc()
    sub_nodes, sub_edges, stats = build_drug_centric_subgraph(nodes, edges, dis_gen_cutoff=a.dis_gen_cutoff)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    sub_nodes.write_parquet(a.out_dir / "nodes.parquet")
    sub_edges.write_parquet(a.out_dir / "edges.parquet")
    (a.out_dir / "stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(f"subgraph -> nodes {sub_nodes.height:,}, edges {sub_edges.height:,} ({a.out_dir})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
