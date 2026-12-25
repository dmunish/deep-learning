"""Graph-level helpers shared by label extraction (benefit / harm edge classification)."""

from __future__ import annotations

import polars as pl

from polarity.core.taxonomy import classify_drg_dis_edge


def classify_drg_dis(edges: pl.DataFrame):
    """Return (benefit {pair: (sources, max_phase)}, tier1 {pair: sources}, conflict pairs)."""
    benefit: dict[tuple[str, str], tuple[set[str], float | None]] = {}
    tier1: dict[tuple[str, str], set[str]] = {}
    conflicts: set[tuple[str, str]] = set()
    sub = edges.filter(pl.col("label") == "DRG-DIS").select("from", "to", "relation", "properties")
    for drug, disease, relation, props in sub.iter_rows():
        pair = (disease, drug)
        c = classify_drg_dis_edge(relation, props)
        if c.label == "conflict":
            conflicts.add(pair)
        elif c.label == "benefit":
            srcs, phase = benefit.get(pair, (set(), None))
            srcs.add(c.source_field)
            if c.phase is not None:
                phase = c.phase if phase is None else max(phase, c.phase)
            benefit[pair] = (srcs, phase)
        elif c.label == "harm":
            tier1.setdefault(pair, set()).add(c.source_field)
    return benefit, tier1, conflicts
