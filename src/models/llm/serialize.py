"""KG-context serializer for Qwen3-8B (M10: Undirected, Signed, and Shuffled regimes).

Builds a lightweight in-memory adjacency index from `train_subgraph` (`nodes` and
`edges` DataFrames) and serializes 1-2 hop paths for any `(drug_id, disease_id)` pair.

Leakage guarantees:
- Any direct `DRG-DIS` edge between the queried `(drug_id, disease_id)` is strictly
  excluded from all regimes (including `Signed`).
- `Shuffled` performs a deterministic, degree-preserving edge-endpoint permutation on
  `DRG-GEN`, `DIS-GEN`, `DRG-PHE`, and `DIS-PHE` edges using a fixed seed (`42`).
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import polars as pl

from src.models.llm.prompts import RegimeName, format_regime_prompt


def _parse_props(raw: Any) -> dict[str, Any]:
    if not raw:
        return {}
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        return json.loads(raw)
    return dict(raw)


@dataclass(frozen=True)
class _NeighborEdge:
    neighbor_id: str
    label: str
    relation: str
    evidence_score: float


class KGContextSerializer:
    """In-memory 1-2 hop KG path extractor and text serializer for M10/M11."""

    def __init__(
        self,
        nodes_df: pl.DataFrame,
        edges_df: pl.DataFrame,
        seed: int = 42,
    ) -> None:
        self.seed = seed
        self.node_names: dict[str, str] = {}
        self.node_labels: dict[str, str] = {}
        self.drug_safety: dict[str, dict[str, bool]] = {}

        for row in nodes_df.select(["id", "label", "properties"]).iter_rows():
            nid, lbl, raw_props = str(row[0]), str(row[1]), row[2]
            props = _parse_props(raw_props)
            self.node_labels[nid] = lbl
            self.node_names[nid] = str(props.get("name") or props.get("symbol") or nid)
            if lbl == "DRG":
                self.drug_safety[nid] = {
                    "black_box_warning": bool(props.get("black_box_warning") is True),
                    "has_been_withdrawn": bool(props.get("has_been_withdrawn") is True),
                }

        # Directed/undirected adjacency keyed by (node_id, edge_label)
        self._drg_to_gen: dict[str, list[_NeighborEdge]] = defaultdict(list)
        self._dis_to_gen: dict[str, list[_NeighborEdge]] = defaultdict(list)
        self._drg_to_phe: dict[str, list[_NeighborEdge]] = defaultdict(list)
        self._dis_to_phe: dict[str, list[_NeighborEdge]] = defaultdict(list)
        self._drg_to_drg: dict[str, list[_NeighborEdge]] = defaultdict(list)
        self._dis_to_dis: dict[str, list[_NeighborEdge]] = defaultdict(list)
        self._drg_dis_other: dict[str, dict[str, str]] = defaultdict(dict)  # drg -> {dis: rel}

        for row in edges_df.select(["from", "to", "label", "relation", "properties"]).iter_rows():
            src, dst, lbl, rel, raw_props = str(row[0]), str(row[1]), str(row[2]), str(row[3]), row[4]
            props = _parse_props(raw_props)
            ev = float(props.get("evidence_score") or 0.0)

            if lbl == "DRG-GEN":
                self._drg_to_gen[src].append(_NeighborEdge(dst, lbl, rel, ev))
            elif lbl == "DIS-GEN":
                self._dis_to_gen[src].append(_NeighborEdge(dst, lbl, rel, ev))
            elif lbl == "DRG-PHE":
                self._drg_to_phe[src].append(_NeighborEdge(dst, lbl, rel, ev))
            elif lbl == "DIS-PHE":
                self._dis_to_phe[src].append(_NeighborEdge(dst, lbl, rel, ev))
            elif lbl == "DRG-DRG":
                self._drg_to_drg[src].append(_NeighborEdge(dst, lbl, rel, ev))
                self._drg_to_drg[dst].append(_NeighborEdge(src, lbl, rel, ev))
            elif lbl == "DIS-DIS":
                self._dis_to_dis[src].append(_NeighborEdge(dst, lbl, rel, ev))
                self._dis_to_dis[dst].append(_NeighborEdge(src, lbl, rel, ev))
            elif lbl == "DRG-DIS":
                self._drg_dis_other[src][dst] = rel

        # Precompute deterministic degree-preserving shuffled maps for M10 Shuffled control
        rng = random.Random(seed)
        self._shuf_drg_to_gen = self._degree_preserving_shuffle(self._drg_to_gen, rng)
        self._shuf_dis_to_gen = self._degree_preserving_shuffle(self._dis_to_gen, rng)
        self._shuf_drg_to_phe = self._degree_preserving_shuffle(self._drg_to_phe, rng)
        self._shuf_dis_to_phe = self._degree_preserving_shuffle(self._dis_to_phe, rng)

    @staticmethod
    def _degree_preserving_shuffle(
        adj: dict[str, list[_NeighborEdge]],
        rng: random.Random,
    ) -> dict[str, list[_NeighborEdge]]:
        """Permute edge targets across nodes while preserving every source node's degree."""
        if not adj:
            return {}
        flat_targets: list[_NeighborEdge] = []
        keys = sorted(adj.keys())
        for k in keys:
            flat_targets.extend(adj[k])
        if len(flat_targets) <= 1:
            return {k: list(adj[k]) for k in keys}

        shuffled_targets = list(flat_targets)
        rng.shuffle(shuffled_targets)
        # Ensure at least one swap if >1 distinct targets exist
        if shuffled_targets == flat_targets and len(set(t.neighbor_id for t in flat_targets)) > 1:
            shuffled_targets = shuffled_targets[1:] + shuffled_targets[:1]

        out: dict[str, list[_NeighborEdge]] = {}
        cursor = 0
        for k in keys:
            deg = len(adj[k])
            out[k] = shuffled_targets[cursor : cursor + deg]
            cursor += deg
        return out

    def _name(self, node_id: str) -> str:
        return self.node_names.get(node_id, node_id)

    def _collect_paths(
        self,
        drug_id: str,
        disease_id: str,
        signed: bool,
        shuffled: bool,
        max_paths: int,
    ) -> list[tuple[float, str]]:
        drg_gen = self._shuf_drg_to_gen if shuffled else self._drg_to_gen
        dis_gen = self._shuf_dis_to_gen if shuffled else self._dis_to_gen
        drg_phe = self._shuf_drg_to_phe if shuffled else self._drg_to_phe
        dis_phe = self._shuf_dis_to_phe if shuffled else self._dis_to_phe

        drug_name = self._name(drug_id)
        dis_name = self._name(disease_id)
        candidates: list[tuple[float, str]] = []

        # 1. Drug -> Gene -> Disease (2-hop mechanistic paths)
        dis_gen_map = {e.neighbor_id: e for e in dis_gen.get(disease_id, [])}
        for e1 in drg_gen.get(drug_id, []):
            e2 = dis_gen_map.get(e1.neighbor_id)
            if e2 is None:
                continue
            gene_name = self._name(e1.neighbor_id)
            score = 2.0 + e2.evidence_score
            if signed:
                ev_str = f" (score={e2.evidence_score:.2f})" if e2.evidence_score > 0 else ""
                text = f"- {drug_name} --[{e1.relation}]--> {gene_name} --[{e2.relation}{ev_str}]--> {dis_name}"
            else:
                text = f"- {drug_name} -- {gene_name} -- {dis_name}"
            candidates.append((score, text))

        # 2. Drug -> Phenotype -> Disease (2-hop symptom/ADR paths)
        dis_phe_map = {e.neighbor_id: e for e in dis_phe.get(disease_id, [])}
        for e1 in drg_phe.get(drug_id, []):
            e2 = dis_phe_map.get(e1.neighbor_id)
            if e2 is None:
                continue
            phe_name = self._name(e1.neighbor_id)
            score = 1.5
            if signed:
                text = f"- {drug_name} --[{e1.relation}]--> {phe_name} <--[{e2.relation}]-- {dis_name}"
            else:
                text = f"- {drug_name} -- {phe_name} -- {dis_name}"
            candidates.append((score, text))

        # 3. Drug -> Other Drug -> Disease (never using queried (drug_id, disease_id))
        if not shuffled:
            for e1 in self._drg_to_drg.get(drug_id, []):
                other_drg = e1.neighbor_id
                if other_drg == drug_id:
                    continue
                other_rel = self._drg_dis_other.get(other_drg, {}).get(disease_id)
                if other_rel is None:
                    continue
                other_name = self._name(other_drg)
                if signed:
                    text = f"- {drug_name} --[{e1.relation}]--> {other_name} --[{other_rel}]--> {dis_name}"
                else:
                    text = f"- {drug_name} -- {other_name} -- {dis_name}"
                candidates.append((1.0, text))

            # 4. Drug -> Other Disease -> Disease (never using queried (drug_id, disease_id))
            dis_neighbors = {e.neighbor_id: e for e in self._dis_to_dis.get(disease_id, [])}
            for other_dis, drg_other_rel in self._drg_dis_other.get(drug_id, {}).items():
                if other_dis == disease_id:
                    continue
                e2 = dis_neighbors.get(other_dis)
                if e2 is None:
                    continue
                other_dis_name = self._name(other_dis)
                if signed:
                    text = f"- {drug_name} --[{drg_other_rel}]--> {other_dis_name} --[{e2.relation}]--> {dis_name}"
                else:
                    text = f"- {drug_name} -- {other_dis_name} -- {dis_name}"
                candidates.append((0.8, text))

        candidates.sort(key=lambda item: item[0], reverse=True)
        # Deduplicate while preserving rank order
        seen: set[str] = set()
        unique: list[tuple[float, str]] = []
        for sc, txt in candidates:
            if txt not in seen:
                seen.add(txt)
                unique.append((sc, txt))
            if len(unique) >= max_paths:
                break
        return unique

    def serialize_context(
        self,
        drug_id: str,
        disease_id: str,
        regime: RegimeName,
        max_paths: int = 20,
        max_chars: int = 3000,
    ) -> str:
        """Serialize 1-2 hop KG context for `(drug_id, disease_id)` under `regime`."""
        if regime == "zeroshot":
            return ""

        signed = regime == "signed"
        shuffled = regime == "shuffled"
        lines: list[str] = []

        if signed:
            flags = self.drug_safety.get(drug_id, {})
            active_flags = [k for k, v in flags.items() if v]
            if active_flags:
                lines.append(f"Drug safety flags for {self._name(drug_id)}: {', '.join(active_flags)}")

        paths = self._collect_paths(
            drug_id=drug_id,
            disease_id=disease_id,
            signed=signed,
            shuffled=shuffled,
            max_paths=max_paths,
        )
        for _sc, path_line in paths:
            lines.append(path_line)

        text = "\n".join(lines)
        if len(text) > max_chars:
            text = text[: max_chars - 3].rstrip() + "..."
        return text

    def build_prompt(
        self,
        drug_id: str,
        disease_id: str,
        regime: RegimeName,
        max_paths: int = 20,
        max_chars: int = 3000,
    ) -> str:
        """Build the complete prompt for `(drug_id, disease_id)` under `regime`."""
        context = self.serialize_context(
            drug_id=drug_id,
            disease_id=disease_id,
            regime=regime,
            max_paths=max_paths,
            max_chars=max_chars,
        )
        return format_regime_prompt(
            regime=regime,
            drug_name=self._name(drug_id),
            disease_name=self._name(disease_id),
            kg_context=context,
        )
