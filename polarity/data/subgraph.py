"""Build the drug-centric subgraph from OptimusKG (the root of the whole data chain).

    python -m polarity.data.subgraph                      # download OptimusKG via its Python package, then build
    python -m polarity.data.subgraph --lcc-nodes N.parquet --lcc-edges E.parquet   # from local copies

Output: ``<data>/processed/subgraph/{nodes,edges}.parquet`` plus ``stats.json`` next to them.
"""

from __future__ import annotations

import argparse
import json
import time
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


def compare_subgraphs(a_dir: Path | str, b_dir: Path | str) -> dict[str, Any]:
    """How two subgraph builds differ: sizes, nodes and edges present in only one, and whether they are identical.

    Identity is judged on content (node id/label/properties; edge from/to/label/relation/properties), not on the
    parquet bytes, which depend on the writer version.
    """
    a_dir, b_dir = Path(a_dir), Path(b_dir)
    out: dict[str, Any] = {"a": str(a_dir), "b": str(b_dir)}
    for kind, keys in (("nodes", ["id", "label", "properties"]), ("edges", ["from", "to", "label", "relation", "properties"])):
        a = pl.read_parquet(a_dir / f"{kind}.parquet", columns=keys)
        b = pl.read_parquet(b_dir / f"{kind}.parquet", columns=keys)
        only_a, only_b = a.join(b, on=keys, how="anti", nulls_equal=True), b.join(a, on=keys, how="anti", nulls_equal=True)
        out[kind] = {"a": a.height, "b": b.height, "only_in_a": only_a.height, "only_in_b": only_b.height,
                     "duplicates_a": a.height - a.unique().height, "duplicates_b": b.height - b.unique().height}
        lab = a.group_by("label").len().rename({"len": "a"}).join(b.group_by("label").len().rename({"len": "b"}), on="label", how="full", coalesce=True).fill_null(0)
        out[kind]["by_label_differences"] = {str(r["label"]): [int(r["a"]), int(r["b"])] for r in lab.iter_rows(named=True) if r["a"] != r["b"]}
    out["identical"] = all(out[k]["only_in_a"] == 0 and out[k]["only_in_b"] == 0 and out[k]["a"] == out[k]["b"] for k in ("nodes", "edges"))
    return out


def check_subgraph(
    d: Path | str,
    *,
    dis_gen_cutoff: float = _SG["dis_gen_cutoff"],
    base_labels: Sequence[str] = tuple(_SG["base_labels"]),
) -> dict[str, Any]:
    """Does a subgraph on disk satisfy the rules ``build_drug_centric_subgraph`` applies? (needs no download)

    This cannot prove it came from the current OptimusKG release, only that it is internally consistent with the
    documented procedure: unique node ids, no dangling edges, only the allowed relation types, every disease-gene edge
    at or above the evidence cutoff, and no node without an edge.
    """
    d = Path(d)
    nodes = pl.read_parquet(d / "nodes.parquet", columns=["id", "label"])
    edges = pl.read_parquet(d / "edges.parquet", columns=["from", "to", "label", "properties"])
    ids = nodes.select("id")
    ends = pl.concat([edges.select(pl.col("from").alias("id")), edges.select(pl.col("to").alias("id"))]).unique()
    weak = edges.filter(pl.col("label") == "DIS-GEN").with_columns(
        pl.col("properties").str.json_path_match("$.evidence_score").cast(pl.Float64).alias("score"))
    violations = {
        "duplicate_node_ids": nodes.height - ids.unique().height,
        "edges_with_unknown_endpoint": edges.join(ids, left_on="from", right_on="id", how="anti").height
        + edges.join(ids, left_on="to", right_on="id", how="anti").height,
        "edges_with_unexpected_label": edges.filter(~pl.col("label").is_in([*base_labels, "DIS-GEN"])).height,
        "dis_gen_below_cutoff_or_unscored": weak.filter(pl.col("score").is_null() | (pl.col("score") < dis_gen_cutoff)).height,
        "nodes_without_edge": ids.join(ends, on="id", how="anti").height,
    }

    def counts(df: pl.DataFrame) -> dict[str, int]:
        return {str(k): int(v) for k, v in df.group_by("label").len().sort("len", descending=True).iter_rows()}

    return {"dir": str(d), "ok": not any(violations.values()), "violations": violations, "nodes": nodes.height,
            "edges": edges.height, "node_counts_by_label": counts(nodes), "edge_counts_by_label": counts(edges)}


BROWSER_UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"


def load_optimuskg_lcc() -> tuple[pl.DataFrame, pl.DataFrame]:
    """Download the largest connected component through the ``optimuskg`` package (Harvard Dataverse).

    Dataverse answers the package's own user agent with 403, and the package passes its headers explicitly on every
    request (so a session-level header would be overridden): the module's ``_HEADERS`` is replaced instead.
    """
    try:
        import optimuskg
        import optimuskg._dataverse as dv
        import requests
    except ImportError as e:
        raise SystemExit("needs `pip install optimuskg` (see config/sources.yaml)") from e
    dv._HEADERS = {**getattr(dv, "_HEADERS", {}), "User-Agent": BROWSER_UA}
    for attempt in range(1, 4):  # transient DNS/connection failures happen; the download itself is not resumable
        try:
            return optimuskg.load_graph(lcc=True)
        except requests.exceptions.ConnectionError:
            if attempt == 3:
                raise
            time.sleep(10 * attempt)
    raise AssertionError("unreachable")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lcc-nodes", type=Path, default=None)
    ap.add_argument("--lcc-edges", type=Path, default=None)
    ap.add_argument("--dis-gen-cutoff", type=float, default=_SG["dis_gen_cutoff"])
    ap.add_argument("--out-dir", type=Path, default=paths.subgraph_dir())
    ap.add_argument("--check", action="store_true", help="do not build: verify the subgraph in --out-dir follows the build rules")
    ap.add_argument("--compare", type=Path, default=None, metavar="DIR",
                    help="do not build: report how the subgraph in --out-dir differs from the one in DIR")
    a = ap.parse_args(argv)
    if a.check:
        res = check_subgraph(a.out_dir, dis_gen_cutoff=a.dis_gen_cutoff)
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 1
    if a.compare:
        print(json.dumps(compare_subgraphs(a.compare, a.out_dir), indent=2, ensure_ascii=True))
        return 0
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
