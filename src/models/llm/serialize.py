"""KG-context serializer for Qwen3-8B (M10: Undirected, Signed, Shuffled, and RandomText regimes).

Builds a lightweight in-memory adjacency index from `train_subgraph` (`nodes` and
`edges` DataFrames) and serializes 1-2 hop paths for any `(drug_id, disease_id)` pair.

Leakage guarantees:
- Any direct `DRG-DIS` edge between the queried `(drug_id, disease_id)` is strictly
  excluded from all regimes (including `Signed`).
- `Shuffled` performs a deterministic, degree-preserving edge-endpoint permutation on
  `DRG-GEN`, `DIS-GEN`, `DRG-PHE`, and `DIS-PHE` edges using a fixed seed (`42`).
- `RandomText` produces length-matched, graph-like irrelevant filler text matching
  each pair's `undirected` context character length (control for token count effects).
- DEC-015: a `drug -> phenotype <- disease` path is dropped when the phenotype has the same
  normalized name as the queried disease (`mask_exact_name_phenotype`, on by default). With
  `DEC-013` keeping `DRG-PHE:CONTRAINDICATION` on held-out drugs, such a path would restate the
  Tier 1 label itself. The rule looks only at names, never at the label of the pair, and applies to
  every regime, so `Undirected`, `Signed`, `Shuffled` and `RandomText` stay comparable.
  Related phenotypes (for example "Parkinsonism" for "Parkinson disease") are kept.
"""

from __future__ import annotations

import argparse
import hashlib
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import polars as pl

from src.config import add_config_arg, get_config, load_config
from src.data.io import add_data_dir_arg, load_edges, load_matched_pairs, load_nodes, parse_properties, resolve_data_paths
from src.data.taxonomy import normalize_name
from src.models.llm.prompts import VALID_REGIMES, RegimeName, format_regime_prompt

_RANDOM_TOPICS = (
    "Alpine_Meadow",
    "Basalt_Formation",
    "Cedar_Watershed",
    "Delta_Estuary",
    "granite_ridge",
    "harbor_current",
    "kinetic_lattice",
    "lunar_albedo",
    "quartz_crystal",
    "solar_azimuth",
    "timber_canopy",
    "tundra_lichen",
)


_normalize_name = normalize_name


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
        include_drg_phe_contra: bool = True,
        include_drg_drg: bool = True,
        mask_exact_name_phenotype: bool = True,
    ) -> None:
        self.seed = seed
        self.include_drg_phe_contra = include_drg_phe_contra
        self.include_drg_drg = include_drg_drg
        # DEC-015: drop drug -> phenotype <- disease paths whose phenotype is named like the disease.
        self.mask_exact_name_phenotype = mask_exact_name_phenotype
        self._normalized_names: dict[str, str] = {}
        self.node_names: dict[str, str] = {}
        self.node_labels: dict[str, str] = {}
        self.drug_safety: dict[str, dict[str, bool]] = {}

        for row in nodes_df.select(["id", "label", "properties"]).iter_rows():
            nid, lbl, raw_props = str(row[0]), str(row[1]), row[2]
            props = parse_properties(raw_props)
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
            props = parse_properties(raw_props)
            ev = float(props.get("evidence_score") or 0.0)

            if lbl == "DRG-GEN":
                self._drg_to_gen[src].append(_NeighborEdge(dst, lbl, rel, ev))
            elif lbl == "DIS-GEN":
                self._dis_to_gen[src].append(_NeighborEdge(dst, lbl, rel, ev))
            elif lbl == "DRG-PHE":
                if not include_drg_phe_contra and rel == "CONTRAINDICATION":
                    continue
                self._drg_to_phe[src].append(_NeighborEdge(dst, lbl, rel, ev))
            elif lbl == "DIS-PHE":
                self._dis_to_phe[src].append(_NeighborEdge(dst, lbl, rel, ev))
            elif lbl == "DRG-DRG":
                # DEC-010: never serialize PARENT hierarchy paths; optionally drop DRG-DRG altogether.
                if not include_drg_drg or rel == "PARENT":
                    continue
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
        if shuffled_targets == flat_targets and len({t.neighbor_id for t in flat_targets}) > 1:
            shuffled_targets = shuffled_targets[1:] + shuffled_targets[:1]

        out: dict[str, list[_NeighborEdge]] = {}
        cursor = 0
        for k in keys:
            deg = len(adj[k])
            out[k] = shuffled_targets[cursor : cursor + deg]
            cursor += deg
        return out

    def node_name(self, node_id: str) -> str:
        """Return the human-readable display name for `node_id` (falling back to ID)."""
        return self.node_names.get(node_id, node_id)

    def _same_name(self, node_a: str, node_b: str) -> bool:
        """True when both nodes have a non-empty normalized name and the names are equal."""
        norm = self._normalized_names
        for nid in (node_a, node_b):
            if nid not in norm:
                norm[nid] = _normalize_name(self.node_names.get(nid, ""))
        return norm[node_a] != "" and norm[node_a] == norm[node_b]

    def _gene_paths(
        self,
        drug_id: str,
        disease_id: str,
        drg_gen: dict[str, list[_NeighborEdge]],
        dis_gen: dict[str, list[_NeighborEdge]],
        signed: bool,
    ) -> list[tuple[float, str]]:
        drug_name, dis_name = self.node_name(drug_id), self.node_name(disease_id)
        dis_gen_map = {e.neighbor_id: e for e in dis_gen.get(disease_id, [])}
        out: list[tuple[float, str]] = []
        for e1 in drg_gen.get(drug_id, []):
            e2 = dis_gen_map.get(e1.neighbor_id)
            if e2 is None:
                continue
            gene_name = self.node_name(e1.neighbor_id)
            score = 2.0 + e2.evidence_score
            if signed:
                ev_str = f" (score={e2.evidence_score:.2f})" if e2.evidence_score > 0 else ""
                text = f"- {drug_name} --[{e1.relation}]--> {gene_name} --[{e2.relation}{ev_str}]--> {dis_name}"
            else:
                text = f"- {drug_name} -- {gene_name} -- {dis_name}"
            out.append((score, text))
        return out

    def _phenotype_paths(
        self,
        drug_id: str,
        disease_id: str,
        drg_phe: dict[str, list[_NeighborEdge]],
        dis_phe: dict[str, list[_NeighborEdge]],
        signed: bool,
        mask_exact: bool,
    ) -> list[tuple[float, str]]:
        drug_name, dis_name = self.node_name(drug_id), self.node_name(disease_id)
        dis_phe_map = {e.neighbor_id: e for e in dis_phe.get(disease_id, [])}
        out: list[tuple[float, str]] = []
        for e1 in drg_phe.get(drug_id, []):
            e2 = dis_phe_map.get(e1.neighbor_id)
            if e2 is None:
                continue
            if mask_exact and self._same_name(e1.neighbor_id, disease_id):
                continue  # DEC-015: the path would restate the DRG-DIS label (phenotype *is* the disease)
            phe_name = self.node_name(e1.neighbor_id)
            if signed:
                text = f"- {drug_name} --[{e1.relation}]--> {phe_name} <--[{e2.relation}]-- {dis_name}"
            else:
                text = f"- {drug_name} -- {phe_name} -- {dis_name}"
            out.append((1.5, text))
        return out

    def _drug_bridge_paths(self, drug_id: str, disease_id: str, signed: bool) -> list[tuple[float, str]]:
        drug_name, dis_name = self.node_name(drug_id), self.node_name(disease_id)
        out: list[tuple[float, str]] = []
        for e1 in self._drg_to_drg.get(drug_id, []):
            other_drg = e1.neighbor_id
            if other_drg == drug_id:
                continue
            other_rel = self._drg_dis_other.get(other_drg, {}).get(disease_id)
            if other_rel is None:
                continue
            other_name = self.node_name(other_drg)
            if signed:
                # DEC-010: DrugBank text under SYNERGISTIC_INTERACTION is mostly adverse/PK, not synergy.
                rel_label = "DRUG_INTERACTION" if e1.relation == "SYNERGISTIC_INTERACTION" else e1.relation
                text = f"- {drug_name} --[{rel_label}]--> {other_name} --[{other_rel}]--> {dis_name}"
            else:
                text = f"- {drug_name} -- {other_name} -- {dis_name}"
            out.append((1.0, text))
        return out

    def _disease_bridge_paths(self, drug_id: str, disease_id: str, signed: bool) -> list[tuple[float, str]]:
        drug_name, dis_name = self.node_name(drug_id), self.node_name(disease_id)
        dis_neighbors = {e.neighbor_id: e for e in self._dis_to_dis.get(disease_id, [])}
        out: list[tuple[float, str]] = []
        for other_dis, drg_other_rel in self._drg_dis_other.get(drug_id, {}).items():
            if other_dis == disease_id:
                continue
            e2 = dis_neighbors.get(other_dis)
            if e2 is None:
                continue
            other_dis_name = self.node_name(other_dis)
            if signed:
                text = f"- {drug_name} --[{drg_other_rel}]--> {other_dis_name} --[{e2.relation}]--> {dis_name}"
            else:
                text = f"- {drug_name} -- {other_dis_name} -- {dis_name}"
            out.append((0.8, text))
        return out

    def _collect_paths(
        self,
        drug_id: str,
        disease_id: str,
        signed: bool,
        shuffled: bool,
        max_paths: int,
        mask_exact_name_phenotype: bool | None = None,
    ) -> list[tuple[float, str]]:
        mask_exact = (
            self.mask_exact_name_phenotype
            if mask_exact_name_phenotype is None
            else mask_exact_name_phenotype
        )
        drg_gen = self._shuf_drg_to_gen if shuffled else self._drg_to_gen
        dis_gen = self._shuf_dis_to_gen if shuffled else self._dis_to_gen
        drg_phe = self._shuf_drg_to_phe if shuffled else self._drg_to_phe
        dis_phe = self._shuf_dis_to_phe if shuffled else self._dis_to_phe

        candidates: list[tuple[float, str]] = []
        candidates.extend(self._gene_paths(drug_id, disease_id, drg_gen, dis_gen, signed))
        candidates.extend(self._phenotype_paths(drug_id, disease_id, drg_phe, dis_phe, signed, mask_exact))
        if not shuffled:
            candidates.extend(self._drug_bridge_paths(drug_id, disease_id, signed))
            candidates.extend(self._disease_bridge_paths(drug_id, disease_id, signed))

        candidates.sort(key=lambda item: item[0], reverse=True)
        seen: set[str] = set()
        unique: list[tuple[float, str]] = []
        for sc, txt in candidates:
            if txt not in seen:
                seen.add(txt)
                unique.append((sc, txt))
            if len(unique) >= max_paths:
                break
        return unique

    def _build_random_text(self, drug_id: str, disease_id: str, target_text: str) -> str:
        """Generate irrelevant graph-like text matching `target_text` line-by-line length."""
        if not target_text:
            return ""
        digest = hashlib.sha256(f"{self.seed}:{drug_id}:{disease_id}".encode("utf-8")).digest()
        rng = random.Random(int.from_bytes(digest[:8], "big"))

        out_lines: list[str] = []
        for line in target_text.splitlines():
            target_len = len(line)
            if target_len <= 2:
                out_lines.append("-" * target_len)
                continue
            buf = "- "
            while len(buf) < target_len:
                a, b, c = rng.sample(_RANDOM_TOPICS, 3)
                buf += f"{a} -- {b} -- {c}; "
            out_lines.append(buf[:target_len].rstrip())
        return "\n".join(out_lines)

    def serialize_context(
        self,
        drug_id: str,
        disease_id: str,
        regime: RegimeName,
        max_paths: int = 20,
        max_chars: int = 3000,
        mask_exact_name_phenotype: bool | None = None,
    ) -> str:
        """Serialize 1-2 hop KG context for `(drug_id, disease_id)` under `regime`."""
        if regime == "zeroshot":
            return ""

        if regime == "randomtext":
            undir_text = self.serialize_context(
                drug_id=drug_id,
                disease_id=disease_id,
                regime="undirected",
                max_paths=max_paths,
                max_chars=max_chars,
                mask_exact_name_phenotype=mask_exact_name_phenotype,
            )
            return self._build_random_text(drug_id, disease_id, undir_text)

        signed = regime == "signed"
        shuffled = regime == "shuffled"
        lines: list[str] = []

        if signed:
            flags = self.drug_safety.get(drug_id, {})
            active_flags = [k for k, v in flags.items() if v]
            if active_flags:
                lines.append(f"Drug safety flags for {self.node_name(drug_id)}: {', '.join(active_flags)}")

        paths = self._collect_paths(
            drug_id=drug_id,
            disease_id=disease_id,
            signed=signed,
            shuffled=shuffled,
            max_paths=max_paths,
            mask_exact_name_phenotype=mask_exact_name_phenotype,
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
            drug_name=self.node_name(drug_id),
            disease_name=self.node_name(disease_id),
            kg_context=context,
        )


def export_prompt_examples_markdown(
    serializer: KGContextSerializer,
    pairs: Sequence[tuple[str, str, str]],
    out_path: Path,
    *,
    max_paths: int = 20,
    max_chars: int = 3000,
) -> None:
    """Write 5-regime prompt examples to `results/prompt_examples.md` for A's clinical sign-off."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sections: list[str] = [
        "# M10 LLM Prompt Examples (For Clinical Sign-Off)",
        "",
        "Covers all five regimes (`zeroshot`, `undirected`, `signed`, `shuffled`, `randomtext`).",
        "Verify that `KG-Signed` is clinically readable and never leaks the queried `DRG-DIS` label.",
        "",
    ]
    for idx, (drug_id, disease_id, note) in enumerate(pairs, start=1):
        sections.append(f"## Example {idx}: {serializer.node_name(drug_id)} -> {serializer.node_name(disease_id)} ({note})")
        sections.append("")
        for reg in VALID_REGIMES:
            prompt = serializer.build_prompt(
                drug_id=drug_id,
                disease_id=disease_id,
                regime=reg,
                max_paths=max_paths,
                max_chars=max_chars,
            )
            sections.append(f"### Regime: `{reg}`")
            sections.append("```text")
            sections.append(prompt)
            sections.append("```")
            sections.append("")
    out_path.write_text("\n".join(sections), encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    """Export 5-regime M10 prompt examples for A's sign-off from real or synthetic Stage 2 data."""
    cfg = get_config()
    p = argparse.ArgumentParser(description="Export M10 5-regime LLM prompt examples (DEC-010 compliant).")
    add_config_arg(p)
    add_data_dir_arg(p)
    p.add_argument("--train-nodes", type=Path, default=None)
    p.add_argument("--train-edges", type=Path, default=None)
    p.add_argument("--matched-pairs", type=Path, default=None, help="Optional matched_pairs_v1.parquet to sample pairs from.")
    p.add_argument("--pairs", nargs="+", default=None, help="Explicit DRUG_ID:DISEASE_ID pairs (e.g. CHEMBL1:MONDO_1).")
    p.add_argument("--n-examples", type=int, default=5)
    p.add_argument("--no-drg-phe-contra", action="store_true")
    p.add_argument("--no-drg-drg", action="store_true")
    p.add_argument(
        "--no-mask-exact-name",
        action="store_true",
        help="DEC-015 ablation: keep drug-phenotype-disease paths whose phenotype is named like the disease.",
    )
    p.add_argument("--out-md", type=Path, default=None)
    args = p.parse_args(argv)

    app_cfg = load_config(args.config) if args.config else cfg
    llm_cfg = app_cfg.models.llm
    out_md = args.out_md or (app_cfg.paths.results_dir / "prompt_examples.md")

    paths = resolve_data_paths(args.data_dir, config=app_cfg)
    nodes_df = load_nodes(args.train_nodes or paths.train_nodes, config=app_cfg)
    edges_df = load_edges(args.train_edges or paths.train_edges, config=app_cfg)
    serializer = KGContextSerializer(
        nodes_df,
        edges_df,
        seed=llm_cfg.seed,
        include_drg_phe_contra=(not args.no_drg_phe_contra) and llm_cfg.include_drg_phe_contra,
        include_drg_drg=(not args.no_drg_drg) and llm_cfg.include_drg_drg,
        mask_exact_name_phenotype=(not args.no_mask_exact_name) and llm_cfg.mask_exact_name_phenotype,
    )

    pair_specs: list[tuple[str, str, str]] = []
    if args.pairs:
        for item in args.pairs:
            drg, dis = item.split(":", 1)
            pair_specs.append((drg.strip(), dis.strip(), "explicit pair"))
    else:
        mp_path = args.matched_pairs or paths.matched_pairs
        mp = load_matched_pairs(mp_path, config=app_cfg)
        for row in mp.head(args.n_examples).iter_rows(named=True):
            pair_specs.append((str(row["benefit_drug_id"]), str(row["disease_id"]), f"matched tier {row.get('tier', 1)} benefit"))
            if len(pair_specs) < args.n_examples:
                pair_specs.append((str(row["harm_drug_id"]), str(row["disease_id"]), f"matched tier {row.get('tier', 1)} harm"))
            if len(pair_specs) >= args.n_examples:
                break
        pair_specs = pair_specs[: args.n_examples]

    export_prompt_examples_markdown(
        serializer,
        pair_specs,
        out_md,
        max_paths=llm_cfg.max_paths,
        max_chars=llm_cfg.max_chars,
    )
    print(f"Wrote {len(pair_specs)} 5-regime prompt examples to {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
