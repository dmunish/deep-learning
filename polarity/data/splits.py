"""Decoupled split ladder (M1.2): warm, cold-drug (Tanimoto | UMAP | target/ATC) and double-cold.

Each split is built *independently* (Tanimoto, UMAP and ATC are never merged into one
connected-component split). Cold-drug splits assign whole drug groups to a partition, so no
held-out drug shares a group with a training drug. Every split reports the largest group's share
of drugs; the plan requires it to stay below 0.25 and the builder tightens/refines until it does.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import polars as pl

from polarity.core.taxonomy import parse_properties
from polarity.core.schemas import PARTITION_FRACTIONS, PARTITIONS

MAX_COMPONENT_FRACTION = 0.25


# ----------------------------------------------------------------------------- primitives


class UnionFind:
    def __init__(self, items: Iterable[str]) -> None:
        self.parent = {x: x for x in items}

    def find(self, x: str) -> str:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def tanimoto_pairs(bits: np.ndarray, threshold: float, block: int = 1024) -> list[tuple[int, int]]:
    """Index pairs ``i < j`` with Tanimoto >= ``threshold`` on a binary matrix (block-wise matmul)."""
    a = bits.astype(np.float32)
    counts = a.sum(axis=1)
    out: list[tuple[int, int]] = []
    n = a.shape[0]
    for s in range(0, n, block):
        inter = a[s : s + block] @ a.T
        union = counts[s : s + block, None] + counts[None, :] - inter
        with np.errstate(divide="ignore", invalid="ignore"):
            sim = np.where(union > 0, inter / union, 0.0)
        ii, jj = np.nonzero(sim >= threshold)
        for i, j in zip(ii + s, jj):
            if i < j and counts[i] > 0 and counts[j] > 0:
                out.append((int(i), int(j)))
    return out


def max_cross_tanimoto(bits_a: np.ndarray, bits_b: np.ndarray, block: int = 1024) -> float:
    """Largest Tanimoto similarity between any row of ``bits_a`` and any row of ``bits_b``."""
    if len(bits_a) == 0 or len(bits_b) == 0:
        return 0.0
    a = bits_a.astype(np.float32)
    b = bits_b.astype(np.float32)
    ca, cb = a.sum(axis=1), b.sum(axis=1)
    best = 0.0
    for s in range(0, a.shape[0], block):
        inter = a[s : s + block] @ b.T
        union = ca[s : s + block, None] + cb[None, :] - inter
        with np.errstate(divide="ignore", invalid="ignore"):
            sim = np.where(union > 0, inter / union, 0.0)
        best = max(best, float(sim.max()))
    return best


def group_fractions(group_of: Mapping[str, str]) -> float:
    """Largest group's share of all drugs."""
    if not group_of:
        return 0.0
    return max(Counter(group_of.values()).values()) / len(group_of)


def assign_groups(
    group_of: Mapping[str, str],
    weight: Mapping[str, float],
    *,
    seed: int,
    fractions: Mapping[str, float] = PARTITION_FRACTIONS,
    forced_train: Iterable[str] = (),
) -> dict[str, str]:
    """Assign whole groups to partitions, largest first, to the partition furthest below target.

    ``weight`` is the per-item mass to balance (labelled pairs per drug). Items in ``forced_train``
    go to ``train`` regardless of their group (structure-less biologics, DEC-style fallback).
    """
    forced = set(forced_train)
    groups: dict[str, list[str]] = defaultdict(list)
    for item, g in group_of.items():
        if item not in forced:
            groups[g].append(item)
    mass = {g: sum(max(1.0, float(weight.get(i, 0.0))) for i in items) for g, items in groups.items()}
    total = sum(mass.values()) + sum(max(1.0, float(weight.get(i, 0.0))) for i in forced)
    target = {p: fractions[p] * total for p in PARTITIONS}
    got = {p: 0.0 for p in PARTITIONS}
    for i in forced:
        got["train"] += max(1.0, float(weight.get(i, 0.0)))
    rng = np.random.default_rng(seed)
    order = sorted(groups, key=lambda g: (-mass[g], rng.random()))
    part_of_group: dict[str, str] = {}
    for g in order:
        p = max(PARTITIONS, key=lambda q: (target[q] - got[q], -PARTITIONS.index(q)))
        part_of_group[g] = p
        got[p] += mass[g]
    out = {i: part_of_group[g] for g, items in groups.items() for i in items}
    out.update({i: "train" for i in forced})
    return out


# ----------------------------------------------------------------------------- group builders


def tanimoto_groups(
    ids: Sequence[str], bits: np.ndarray, has_structure: set[str], *, threshold: float = 0.60,
    parent_pairs: Iterable[tuple[str, str]] = (),
) -> tuple[dict[str, str], dict[str, Any]]:
    """Connected components of the ``>= threshold`` Tanimoto graph (+ optional PARENT edges).

    If the largest component exceeds ``MAX_COMPONENT_FRACTION`` the threshold is raised in
    0.05 steps (logged) until it does not.
    """
    usable = [d for d in ids if d in has_structure]
    index = {d: k for k, d in enumerate(ids)}
    sub_bits = bits[[index[d] for d in usable]] if usable else bits[:0]
    thr = threshold
    while True:
        uf = UnionFind(usable)
        for i, j in tanimoto_pairs(sub_bits, thr):
            uf.union(usable[i], usable[j])
        for a, b in parent_pairs:
            if a in uf.parent and b in uf.parent:
                uf.union(a, b)
        group_of = {d: uf.find(d) for d in usable}
        frac = group_fractions(group_of) * (len(usable) / max(1, len(ids)))
        if frac < MAX_COMPONENT_FRACTION or thr >= 0.95:
            break
        thr = round(thr + 0.05, 2)
    return group_of, {"threshold_used": thr, "threshold_requested": threshold,
                      "max_component_fraction": frac, "n_groups": len(set(group_of.values()))}


def umap_groups(
    ids: Sequence[str], bits: np.ndarray, has_structure: set[str], *, seed: int, n_clusters: int = 40
) -> tuple[dict[str, str], dict[str, Any]]:
    """Cluster fingerprints in a 2-D embedding. Uses ``umap-learn`` when installed, else PCA/SVD."""
    from sklearn.cluster import KMeans
    from sklearn.decomposition import TruncatedSVD

    usable = [d for d in ids if d in has_structure]
    if len(usable) < 3:
        return {d: "U0" for d in usable}, {"method": "trivial", "max_component_fraction": 1.0, "n_groups": 1}
    index = {d: k for k, d in enumerate(ids)}
    x = bits[[index[d] for d in usable]].astype(np.float32)
    try:
        import umap  # type: ignore

        emb = umap.UMAP(n_components=2, metric="jaccard", random_state=seed).fit_transform(x.astype(bool))
        method = "umap"
    except Exception:
        k = max(1, min(10, x.shape[1] - 1, x.shape[0] - 1))
        emb = TruncatedSVD(n_components=k, random_state=seed).fit_transform(x)
        method = "svd_fallback"
    k_clusters = max(2, min(n_clusters, len(usable) // 2))
    while True:
        lab = KMeans(n_clusters=k_clusters, n_init=3, random_state=seed).fit_predict(emb)
        group_of = {d: f"U{int(c)}" for d, c in zip(usable, lab)}
        frac = group_fractions(group_of) * (len(usable) / max(1, len(ids)))
        if frac < MAX_COMPONENT_FRACTION or k_clusters >= len(usable) // 2:
            break
        k_clusters = min(len(usable) // 2, k_clusters * 2)
    return group_of, {"method": method, "n_clusters": k_clusters, "max_component_fraction": frac,
                      "n_groups": len(set(group_of.values()))}


def target_atc_groups(
    ids: Sequence[str],
    atc: Mapping[str, str],
    drug_targets: Mapping[str, Mapping[str, int]],
) -> tuple[dict[str, str], dict[str, Any]]:
    """Group drugs by ATC level 2; if no ATC is available use the drug's *primary target*.

    The primary target is the pharmacological target shared with the most other drugs, which is a
    cheap proxy for target class. The key is refined (ATC L3, or the two top targets) while the
    largest group is too big. Drugs with neither ATC nor target form singleton groups.
    """
    target_pop = Counter(g for t in drug_targets.values() for g in t)

    def ranked_targets(d: str) -> list[str]:
        return sorted(drug_targets.get(d, {}), key=lambda g: (-target_pop[g], g))

    def key(d: str, level: int) -> str:
        a = atc.get(d)
        if a:
            return "ATC:" + a[: min(len(a), 3 + (level if level else 0))]
        tg = ranked_targets(d)
        if tg:
            return "TGT:" + "+".join(tg[: 1 + level])
        return f"NONE:{d}"

    source = "atc" if atc else "primary_target"
    for level in range(0, 3):
        group_of = {d: key(d, level) for d in ids}
        frac = group_fractions(group_of)
        if frac < MAX_COMPONENT_FRACTION:
            break
    return group_of, {"grouping_source": source, "refine_level": level,
                      "max_component_fraction": frac, "n_groups": len(set(group_of.values()))}


def disease_area_groups(
    disease_ids: Sequence[str], areas: Mapping[str, Sequence[str]]
) -> dict[str, str]:
    """Disease -> area group (first listed therapeutic area; none -> ``NO_AREA``)."""
    return {d: (sorted(areas.get(d, []))[0] if areas.get(d) else "NO_AREA") for d in disease_ids}


# ----------------------------------------------------------------------------- split columns


def warm_partition(pairs: Sequence[tuple[str, str]], *, seed: int) -> dict[tuple[str, str], str]:
    """Random pair-level split (sorted-pair permutation, seeded)."""
    order = sorted(pairs)
    n = len(order)
    perm = np.random.default_rng(seed).permutation(n)
    bounds = np.cumsum([round(PARTITION_FRACTIONS[p] * n) for p in PARTITIONS])
    out: dict[tuple[str, str], str] = {}
    for rank, idx in enumerate(perm):
        k = min(int(np.searchsorted(bounds, rank, side="right")), len(PARTITIONS) - 1)
        out[order[int(idx)]] = PARTITIONS[k]
    return out


def build_split_columns(
    labels: pl.DataFrame,
    *,
    ids: Sequence[str],
    bits: np.ndarray,
    has_structure: set[str],
    atc: Mapping[str, str],
    drug_targets: Mapping[str, Mapping[str, int]],
    disease_areas: Mapping[str, Sequence[str]],
    seed: int = 42,
    tanimoto_threshold: float = 0.60,
    parent_pairs: Iterable[tuple[str, str]] = (),
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Add the five ``split_*`` columns to ``labels`` and return a per-split report."""
    pairs = list(labels.select("drug_id", "disease_id").iter_rows())
    weight = Counter(d for d, _ in pairs)
    report: dict[str, Any] = {}
    structureless = {d for d in ids if d not in has_structure}

    # warm
    warm = warm_partition(pairs, seed=seed)

    # cold drug splits
    tg, rep = tanimoto_groups(ids, bits, has_structure, threshold=tanimoto_threshold, parent_pairs=parent_pairs)
    for d in structureless:
        tg.setdefault(d, f"S{d}")
    drug_part_t = assign_groups(tg, weight, seed=seed, forced_train=structureless)
    report["cold_drug_tanimoto"] = {**rep, "structureless_forced_to_train": len(structureless)}

    ug, rep = umap_groups(ids, bits, has_structure, seed=seed)
    for d in structureless:
        ug.setdefault(d, f"S{d}")
    drug_part_u = assign_groups(ug, weight, seed=seed + 1, forced_train=structureless)
    report["cold_drug_umap"] = {**rep, "structureless_forced_to_train": len(structureless)}

    ag, rep = target_atc_groups(ids, atc, drug_targets)
    drug_part_a = assign_groups(ag, weight, seed=seed + 2)
    report["cold_drug_target_atc"] = rep

    # double cold: drug partition from the Tanimoto split x disease-area partition
    diseases = sorted({dis for _, dis in pairs})
    dgroups = disease_area_groups(diseases, disease_areas)
    dweight = Counter(dis for _, dis in pairs)
    dis_part = assign_groups(dgroups, dweight, seed=seed + 3, forced_train={d for d, g in dgroups.items() if g == "NO_AREA"})
    report["double_cold"] = {"n_disease_groups": len(set(dgroups.values())),
                             "max_component_fraction": group_fractions(dgroups)}

    def col(fn) -> list[str]:
        return [fn(d, dis) for d, dis in pairs]

    def double(d: str, dis: str) -> str:
        pd_, ps = drug_part_t.get(d, "train"), dis_part.get(dis, "train")
        return pd_ if pd_ == ps else "excluded"

    out = labels.with_columns(
        pl.Series("split_warm", col(lambda d, dis: warm[(d, dis)])),
        pl.Series("split_cold_drug_tanimoto", col(lambda d, dis: drug_part_t.get(d, "train"))),
        pl.Series("split_cold_drug_umap", col(lambda d, dis: drug_part_u.get(d, "train"))),
        pl.Series("split_cold_drug_target_atc", col(lambda d, dis: drug_part_a.get(d, "train"))),
        pl.Series("split_double_cold", col(double)),
    )
    for name in ("warm", "cold_drug_tanimoto", "cold_drug_umap", "cold_drug_target_atc", "double_cold"):
        counts = out.group_by(f"split_{name}").len()
        report.setdefault(name, {})["pair_counts"] = {k: int(v) for k, v in counts.iter_rows()}
    report["_partitions"] = {
        "tanimoto": drug_part_t, "umap": drug_part_u, "target_atc": drug_part_a, "disease": dis_part,
    }
    return out, report


def parent_pairs_from_edges(edges: pl.DataFrame, drug_ids: set[str]) -> list[tuple[str, str]]:
    """``DRG-DRG:PARENT`` pairs among ``drug_ids`` (kept in one Tanimoto group, as in Phase 1)."""
    sub = edges.filter((pl.col("label") == "DRG-DRG") & (pl.col("relation") == "PARENT"))
    return [(str(a), str(b)) for a, b in sub.select("from", "to").iter_rows() if a in drug_ids and b in drug_ids]


def disease_areas_from_nodes(nodes: pl.DataFrame) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for nid, props in nodes.filter(pl.col("label") == "DIS").select("id", "properties").iter_rows():
        ta = parse_properties(props).get("therapeutic_areas")
        out[str(nid)] = [str(a) for a in ta] if isinstance(ta, list) else []
    return out
