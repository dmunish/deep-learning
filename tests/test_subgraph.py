import json

import polars as pl

from polarity.data import subgraph as sg
from polarity.data.graph import classify_drg_dis


def _graph():
    nodes = pl.DataFrame({"id": ["d1", "g1", "x1", "iso"], "label": ["DRG", "GEN", "DIS", "ANA"], "properties": ["{}"] * 4})
    props = lambda s: json.dumps({"evidence_score": s})  # noqa: E731
    edges = pl.DataFrame({
        "from": ["d1", "x1", "x1", "x1"], "to": ["g1", "g1", "g1", "d1"],
        "label": ["DRG-GEN", "DIS-GEN", "DIS-GEN", "DRG-DIS"],
        "relation": ["TARGET", "ASSOCIATED", "ASSOCIATED", "INDICATION"],
        "properties": ["{}", props(0.5), props(0.1), "{}"],
    })
    return nodes, edges


def test_subgraph_keeps_strong_disease_gene_edges_and_drops_unused_nodes():
    nodes, edges = _graph()
    sn, se, stats = sg.build_drug_centric_subgraph(nodes, edges, dis_gen_cutoff=0.3, base_labels=["DRG-GEN", "DRG-DIS"])
    assert se.height == 3 and stats["total_edges"] == 3  # weak DIS-GEN edge (0.1) dropped
    assert set(sn["id"]) == {"d1", "g1", "x1"} and "iso" not in set(sn["id"])
    assert stats["edge_counts_by_label"]["DIS-GEN"] == 1


def test_cli_from_local_parquet(tmp_path):
    nodes, edges = _graph()
    nodes.write_parquet(tmp_path / "n.parquet")
    edges.write_parquet(tmp_path / "e.parquet")
    out = tmp_path / "out"
    assert sg.main(["--lcc-nodes", str(tmp_path / "n.parquet"), "--lcc-edges", str(tmp_path / "e.parquet"), "--out-dir", str(out)]) == 0
    assert (out / "nodes.parquet").exists() and json.loads((out / "stats.json").read_text())["total_nodes"] > 0


def test_classify_drg_dis_separates_benefit_harm_and_conflicts():
    edges = pl.DataFrame({
        "from": ["d1", "d2", "d3", "d3"], "to": ["x", "x", "x", "x"], "label": ["DRG-DIS"] * 4,
        "relation": ["INDICATION", "CONTRAINDICATION", "INDICATION", "CONTRAINDICATION"],
        "properties": ["{}"] * 4,
    })
    benefit, tier1, _ = classify_drg_dis(edges)
    assert ("x", "d1") in benefit and ("x", "d2") in tier1 and ("x", "d3") in benefit and ("x", "d3") in tier1
