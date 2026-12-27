"""The network-proximity test reads the release files and scores drugs by how close their targets sit to a disease's genes."""

from __future__ import annotations

import json

import numpy as np
import polars as pl
from scipy import sparse

from polarity.eval import harness as H
from polarity.experiments import proximity as P


def _path_network(n: int = 6, isolated: int = 1) -> P.Network:
    """Genes g0 - g1 - ... - g(n-1) on a line, plus ``isolated`` genes nothing connects to."""
    total = n + isolated
    rows = list(range(n - 1)) + list(range(1, n))
    cols = list(range(1, n)) + list(range(n - 1))
    adj = sparse.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(total, total))
    return P.Network([f"g{i}" for i in range(total)], adj, np.zeros(total, dtype=int), {}, {})


def test_distance_counts_steps_to_the_nearest_disease_gene_and_unreachable_is_the_longest_plus_one():
    net = _path_network()
    assert P.distance_to(net, np.array([0])).tolist() == [0, 1, 2, 3, 4, 5, 6]
    assert P.distance_to(net, np.array([0, 5])).tolist() == [0, 1, 2, 2, 1, 0, 3]


def test_a_closer_drug_scores_higher_and_the_z_score_is_centred_on_a_random_target_set():
    net = _path_network(isolated=0)
    net.drug_targets = {"near": np.array([1]), "far": np.array([4])}
    s = P.score_disease(net, ["near", "far"], P.distance_to(net, np.array([0])))
    assert s["closest"]["near"] == -1 and s["closest"]["far"] == -4
    # all genes share one degree bin: the expected distance is the mean (2.5) and the spread the population sd
    sd = np.sqrt(np.var([0, 1, 2, 3, 4, 5]))
    assert np.isclose(s["z"]["near"], 1.5 / sd) and np.isclose(s["z"]["far"], -1.5 / sd)


def _release(tmp_path):
    nodes = [("G1", "GEN"), ("G2", "GEN"), ("G3", "GEN"), ("D1", "DIS"), ("DR1", "DRG"), ("DR2", "DRG")]
    pl.DataFrame({"node_id": [n for n, _ in nodes], "node_type": [t for _, t in nodes], "name": [n for n, _ in nodes],
                  "aliases_json": ["[]"] * len(nodes)}).write_parquet(tmp_path / "nodes.parquet")
    edges = [("G1", "INTERACTS_WITH", "G2", False), ("G2", "INTERACTS_WITH", "G1", True),  # the inverse copy is ignored
             ("D1", "ASSOCIATED_WITH", "G3", False), ("DR1", "ASSOCIATED_WITH", "G1", False)]  # a drug-gene edge of that name is not a disease gene
    pl.DataFrame({"head_id": [e[0] for e in edges], "relation": [e[1] for e in edges], "tail_id": [e[2] for e in edges],
                  "source": ["T"] * len(edges), "edge_polarity": [0] * len(edges), "is_inverse": [e[3] for e in edges],
                  "is_drug_drug": [False] * len(edges)}).write_parquet(tmp_path / "triples.parquet")
    pl.DataFrame({"drug_id": ["DR1", "DR2"], "target_action_indices": [[0, 1], []]}).write_parquet(tmp_path / "drug_features.parquet")
    (tmp_path / "target_vocab.json").write_text(json.dumps({"G1": 0, "G2": 1, "G3": 2}), encoding="utf-8")
    return tmp_path


def test_the_network_comes_from_the_release_files(tmp_path):
    net = P.load_network(_release(tmp_path))
    assert net.genes == ["G1", "G2", "G3"]
    assert net.adj.nnz == 2 and net.adj[0, 1] == 1 and net.adj[1, 0] == 1
    assert {d: g.tolist() for d, g in net.disease_genes.items()} == {"D1": [2]}
    assert {d: t.tolist() for d, t in net.drug_targets.items()} == {"DR1": [0, 1]}  # DR2 has no target, so it cannot be scored


def test_the_overlap_breakdown_separates_drugs_that_touch_a_disease_gene_from_drugs_that_are_only_near_it():
    net = _path_network(isolated=0)
    net.drug_targets = {"touch": np.array([0]), "near": np.array([1]), "far": np.array([4]), "far2": np.array([5])}
    dist = {"D": P.distance_to(net, np.array([0])).astype(np.float32)}
    matched = pl.DataFrame({"disease_id": ["D", "D"], "benefit_drug_id": ["touch", "near"], "harm_drug_id": ["far", "far2"]})
    ev = H.EvalSet({}, {}, set(), "warm", "test", matched, ["D"])
    ov = P.overlap_breakdown(net, ev, dist)
    assert ov["benefit_drug_touches_disease_gene"] == 0.5 and ov["harm_drug_touches_disease_gene"] == 0.0
    assert ov["neither_touches"] == {"matched_pair_acc": 1.0, "pairs": 1}
    assert ov["at_least_one_touches"] == {"matched_pair_acc": 1.0, "pairs": 1}
