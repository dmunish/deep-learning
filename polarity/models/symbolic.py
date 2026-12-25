"""KEGG directed signed-path symbolic baseline (M3.3; DeepEvidence-style sign composition).

Question answered: does *explicit* sign composition along drug -> gene -> ... -> disease-gene paths
separate benefit from harm better than an embedding (``RotatE typed``) that never composes signs?

Model. A pathway graph holds signed gene->gene relations (+1 activation, -1 inhibition). A drug's
action on a target gene is its ``edge_polarity`` (-1 inhibitor/antagonist, +1 agonist/activator).
Disease genes carry non-negative evidence weights and are assumed *pathologically active* (the
standard gain-of-function reading of an association). The net effect of a drug on a disease is

    effect(u, d) = sum_{g in targets(u)} a(u,g) * sum_{h in genes(d)} w(d,h) * sum_{paths g->h, len<=L}
                   prod(signs) * decay**len                      (the empty path counts when g == h)

and the score is ``-effect``: net inhibition of disease-driving genes is therapeutic, net
activation is harmful. Pairs with no path are *omitted* (reported as coverage), never scored 0.

KEGG relations come from KGML files: ``parse_kgml`` extracts activation/inhibition edges and
``read_pathway_edges`` loads a normalised CSV (``source_symbol,target_symbol,sign``).
"""

from __future__ import annotations

import csv
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from polarity.eval import harness as H

SIGN_BY_SUBTYPE = {"activation": 1, "expression": 1, "phosphorylation": 1, "inhibition": -1,
                   "repression": -1, "dephosphorylation": -1, "ubiquitination": -1}


def parse_kgml(xml_text: str, entry_to_symbols: Mapping[str, Sequence[str]]) -> list[tuple[str, str, int]]:
    """Signed gene->gene edges from one KGML document.

    ``entry_to_symbols`` maps a KEGG gene id (``hsa:1956``) to HGNC symbols. Relations without a
    signed subtype (e.g. plain binding) are skipped; a relation touching a multi-gene entry yields
    the full cross product (family members share the relation).
    """
    root = ET.fromstring(xml_text)
    entries: dict[str, list[str]] = {}
    for e in root.iter("entry"):
        if e.get("type") != "gene":
            continue
        syms = [s for kid in (e.get("name") or "").split() for s in entry_to_symbols.get(kid, ())]
        if syms:
            entries[e.get("id") or ""] = syms
    out: list[tuple[str, str, int]] = []
    for r in root.iter("relation"):
        a, b = entries.get(r.get("entry1") or ""), entries.get(r.get("entry2") or "")
        if not a or not b:
            continue
        for st in r.findall("subtype"):
            sign = SIGN_BY_SUBTYPE.get((st.get("name") or "").lower())
            if sign is not None:
                out.extend((x, y, sign) for x in a for y in b if x != y)
    return sorted(set(out))


def read_pathway_edges(path: Path | str) -> list[tuple[str, str, int]]:
    with open(path, newline="", encoding="utf-8") as fh:
        return [(r["source_symbol"], r["target_symbol"], int(r["sign"])) for r in csv.DictReader(fh)]


class SignedPathScorer:
    def __init__(self, edges: Iterable[tuple[str, str, int]], *, max_len: int = 3, decay: float = 0.5) -> None:
        self.adj: dict[str, list[tuple[str, int]]] = defaultdict(list)
        self.nodes: set[str] = set()
        for a, b, s in edges:
            if s not in (-1, 1):
                raise ValueError(f"edge sign must be +/-1, got {s}")
            self.adj[a].append((b, s))
            self.nodes.update((a, b))
        self.max_len, self.decay = max_len, decay
        self._reach: dict[str, dict[str, float]] = {}

    def reach(self, gene: str) -> dict[str, float]:
        """``{gene_h: sum over paths gene->h of sign-product * decay**len}`` (the empty path counts)."""
        if gene in self._reach:
            return self._reach[gene]
        out: dict[str, float] = defaultdict(float)
        frontier: list[tuple[str, float]] = [(gene, 1.0)]
        out[gene] += 1.0
        for length in range(1, self.max_len + 1):
            nxt: list[tuple[str, float]] = []
            for node, w in frontier:
                for m, s in self.adj.get(node, ()):
                    nxt.append((m, w * s))
                    out[m] += w * s * (self.decay**length)
            frontier = nxt
        self._reach[gene] = dict(out)
        return self._reach[gene]

    def effect(
        self, drug_targets: Mapping[str, int], disease_genes: Mapping[str, float]
    ) -> float | None:
        """Net signed effect, or ``None`` when no path links any covered target to any disease gene."""
        total, linked = 0.0, False
        for g, a in drug_targets.items():
            if g not in self.nodes or a == 0:
                continue
            r = self.reach(g)
            for h, w in disease_genes.items():
                if h in r:
                    total += a * w * r[h]
                    linked = True
        return total if linked else None

    def covered(self, genes: Iterable[str]) -> bool:
        return any(g in self.nodes for g in genes)


def score_eval_set(
    scorer: SignedPathScorer,
    ev: H.EvalSet,
    drug_targets: Mapping[str, Mapping[str, int]],
    disease_genes: Mapping[str, Mapping[str, float]],
) -> dict[str, dict[str, float]]:
    """Scores ``-effect`` for every (disease, pool drug) pair the pathway graph can link."""
    out: dict[str, dict[str, float]] = {}
    for dis in ev.diseases:
        dg = disease_genes.get(dis, {})
        row = {}
        for drug in ev.pool:
            eff = scorer.effect(drug_targets.get(drug, {}), dg)
            if eff is not None:
                row[drug] = -eff
        if row:
            out[dis] = row
    return out


def load_benchmark_graph(bench_dir: Path | str, symbols: Mapping[str, str] | None = None) -> tuple[dict[str, dict[str, int]], dict[str, dict[str, float]]]:
    """``(drug -> {gene symbol: sign}, disease -> {gene symbol: weight})`` from a benchmark directory.

    ``symbols`` maps gene node ids (ENSG...) to HGNC symbols; without it the benchmark's ``name`` column is used, which
    for OptimusKG is the *full* gene name and will not match pathway databases keyed by symbol.
    """
    import json

    import polars as pl

    bench = Path(bench_dir)
    vocab = json.loads((bench / "target_vocab.json").read_text(encoding="utf-8"))
    inv = {i: g for g, i in vocab.items()}
    nodes = pl.read_parquet(bench / "nodes.parquet")
    sym = dict(nodes.filter(pl.col("node_type") == "GEN").select("node_id", "name").iter_rows())
    name_of = {i: (symbols or {}).get(g) or sym.get(g, g) for i, g in inv.items()}
    drugs = pl.read_parquet(bench / "drug_features.parquet")
    dis = pl.read_parquet(bench / "disease_features.parquet")
    dt = {d: {name_of[i]: int(v) for i, v in zip(idx, vals)}
          for d, idx, vals in drugs.select("drug_id", "target_action_indices", "target_action_vals").iter_rows()}
    dg = {d: {name_of[i]: float(v) for i, v in zip(idx, vals)}
          for d, idx, vals in dis.select("disease_id", "gene_indices", "gene_vals").iter_rows()}
    return dt, dg
