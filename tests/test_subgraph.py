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


def test_compare_subgraphs_reports_differences(tmp_path):
    import polars as pl
    from polarity.data.subgraph import compare_subgraphs

    nodes = pl.DataFrame({"id": ["a", "b", "c"], "label": ["DRG", "DIS", "DIS"], "properties": ["{}", "{}", "{}"]})
    edges = pl.DataFrame({"from": ["a", "a"], "to": ["b", "c"], "label": ["DRG-DIS", "DRG-DIS"], "relation": ["x", "x"],
                          "undirected": [False, False], "properties": ["{}", "{}"]})
    for d, n, e in (("one", nodes, edges), ("two", nodes, edges), ("three", nodes.head(2), edges.head(1))):
        (tmp_path / d).mkdir()
        n.write_parquet(tmp_path / d / "nodes.parquet")
        e.write_parquet(tmp_path / d / "edges.parquet")
    same = compare_subgraphs(tmp_path / "one", tmp_path / "two")
    assert same["identical"] and same["nodes"]["only_in_a"] == 0
    diff = compare_subgraphs(tmp_path / "one", tmp_path / "three")
    assert not diff["identical"] and diff["nodes"]["only_in_a"] == 1 and diff["edges"]["only_in_a"] == 1
    assert diff["nodes"]["by_label_differences"] == {"DIS": [2, 1]}


def test_loader_replaces_the_packages_own_headers(monkeypatch):
    """The package passes its headers on every call, so only replacing its module-level headers changes the user agent."""
    import sys
    import types

    import polars as pl
    from polarity.data import subgraph

    seen = {}
    dv = types.ModuleType("optimuskg._dataverse")
    dv._HEADERS = {"User-Agent": "optimuskg-python-client"}
    pkg = types.ModuleType("optimuskg")
    pkg._dataverse = dv

    def load_graph(lcc):
        seen["ua"] = dv._HEADERS["User-Agent"]
        return pl.DataFrame({"id": []}), pl.DataFrame({"from": []})

    pkg.load_graph = load_graph
    monkeypatch.setitem(sys.modules, "optimuskg", pkg)
    monkeypatch.setitem(sys.modules, "optimuskg._dataverse", dv)
    subgraph.load_optimuskg_lcc()
    assert seen["ua"] == subgraph.BROWSER_UA


def test_check_subgraph_accepts_a_built_subgraph_and_flags_violations(tmp_path):
    import polars as pl
    from polarity.data.subgraph import build_drug_centric_subgraph, check_subgraph

    nodes = pl.DataFrame({"id": ["d", "x", "g1", "g2", "iso"], "label": ["DRG", "DIS", "GEN", "GEN", "GEN"], "properties": ["{}"] * 5})
    edges = pl.DataFrame({"from": ["d", "x", "x"], "to": ["x", "g1", "g2"], "label": ["DRG-DIS", "DIS-GEN", "DIS-GEN"],
                          "relation": ["r"] * 3, "undirected": [False] * 3,
                          "properties": ["{}", '{"evidence_score": 0.9}', '{"evidence_score": 0.1}']})
    sn, se, _ = build_drug_centric_subgraph(nodes, edges, base_labels=("DRG-DIS",))
    (tmp_path / "ok").mkdir()
    sn.write_parquet(tmp_path / "ok" / "nodes.parquet")
    se.write_parquet(tmp_path / "ok" / "edges.parquet")
    assert check_subgraph(tmp_path / "ok", base_labels=("DRG-DIS",))["ok"]
    (tmp_path / "bad").mkdir()
    nodes.write_parquet(tmp_path / "bad" / "nodes.parquet")  # has an isolated node and a weak disease-gene edge
    edges.write_parquet(tmp_path / "bad" / "edges.parquet")
    bad = check_subgraph(tmp_path / "bad", base_labels=("DRG-DIS",))
    assert not bad["ok"] and bad["violations"]["nodes_without_edge"] == 1 and bad["violations"]["dis_gen_below_cutoff_or_unscored"] == 1
