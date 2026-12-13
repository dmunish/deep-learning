"""M7: analogue-aware drug splits and leak-free ``train_subgraph/``.

Pipeline
--------
1. Fingerprint every drug that has a parsable ``canonical_smiles`` (Morgan, radius 2, 2048 bits).
2. Link two drugs when their Tanimoto similarity is >= ``threshold`` (default 0.60), and also link
   every ``DRG-DRG`` ``PARENT`` pair (a parent molecule and its salt/prodrug share indications;
   see DEC-010). Each connected component is one *cluster*.
3. Assign whole clusters to ``train`` / ``cal`` / ``test`` (default 60/20/20, seed 42).
4. Remove every ``DRG-DIS`` edge that touches a ``cal`` or ``test`` drug from the graph to get
   ``train_subgraph/`` (their ``DRG-GEN`` / ``DRG-PHE`` / ``DRG-DRG`` edges stay).

Why connected components and not plain Butina
---------------------------------------------
Butina only guarantees that members are within the threshold of their cluster *centre*, so two
drugs in different Butina clusters can still be above the threshold (similarity is not
transitive). Components guarantee the opposite: every pair of drugs with similarity >= threshold
is in the same cluster, hence in the same split, so ``max Tanimoto(test, train) < threshold``
holds by construction (and ``check_leakage.py`` verifies it). On the real data the largest
component is 1.7% of the drugs, so balance is not a problem (DEC-012).

Drugs without a usable SMILES
-----------------------------
``--no-smiles-policy train_only`` (default): a cluster in which *no* member has a usable SMILES
(typically biologics) can only be in ``train``. A structure-less drug that is linked through a
``PARENT`` edge to a drug that does have a SMILES (a salt or prodrug of a known molecule) is part
of that drug's cluster and moves with it, because its parent's structure is known and is checked
against the training drugs. (Forcing the *whole* cluster into ``train`` because of such a link
wrongly excluded about 3,700 structured drugs on the real data.)
``singleton``: structure-less drugs are assigned like any other cluster; nothing can be verified
about their similarity to other drugs.

CLI::

    python -m src.data.build_splits --subgraph-dir data/drug_centric_subgraph --out-dir data \\
        --sets data/harm_benefit_sets.parquet --stats-csv results/split_stats.csv
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import polars as pl

from src.config import add_config_arg, get_config, load_config
from src.data.target_loader import group_sets_by_disease
from src.data.taxonomy import parse_properties

_SPLITS_CFG = get_config().data.splits
SPLIT_NAMES: tuple[str, str, str] = ("train", "cal", "test")
HELD_OUT: tuple[str, str] = ("cal", "test")
DEFAULT_FRACTIONS: tuple[float, float, float] = _SPLITS_CFG.fractions
DEFAULT_THRESHOLD = _SPLITS_CFG.threshold
DEFAULT_SEED = _SPLITS_CFG.seed
FP_RADIUS = _SPLITS_CFG.fp_radius
FP_BITS = _SPLITS_CFG.fp_bits
NO_SMILES_POLICIES: tuple[str, str] = ("train_only", "singleton")
# Non-DRG-DIS edges that directly encode drug-level therapeutic intent (DEC-013).
STRIPPED_HELDOUT_RELATIONS: tuple[tuple[str, str], ...] = _SPLITS_CFG.stripped_heldout_relations


# ------------------------------------------------------------------ inputs and fingerprints


def load_drug_smiles(nodes_df: pl.DataFrame) -> tuple[list[str], dict[str, str]]:
    """All drug ids (sorted) and ``{drug_id: canonical_smiles}`` for those that have one."""
    drugs = nodes_df.filter(pl.col("label") == "DRG")
    all_ids = sorted(str(i) for i in drugs["id"].to_list())
    smiles: dict[str, str] = {}
    for node_id, props in drugs.select(["id", "properties"]).iter_rows():
        s = parse_properties(props).get("canonical_smiles")
        if isinstance(s, str) and s.strip():
            smiles[str(node_id)] = s.strip()
    return all_ids, smiles


def morgan_fingerprints(
    smiles_by_drug: Mapping[str, str],
    *,
    fp_radius: int = FP_RADIUS,
    fp_bits: int = FP_BITS,
) -> tuple[list[str], list[Any], list[str]]:
    """Fingerprint drugs in sorted-id order. Returns ``(ids, fingerprints, unparsable_ids)``."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=fp_radius, fpSize=fp_bits)
    ids: list[str] = []
    fps: list[Any] = []
    unparsable: list[str] = []
    for drug_id in sorted(smiles_by_drug):
        mol = Chem.MolFromSmiles(smiles_by_drug[drug_id])
        if mol is None:
            unparsable.append(drug_id)
            continue
        ids.append(drug_id)
        fps.append(gen.GetFingerprint(mol))
    return ids, fps, unparsable


def similar_pairs(fps: Sequence[Any], threshold: float) -> list[tuple[int, int]]:
    """Index pairs ``(i, j)``, ``i < j``, with Tanimoto similarity >= ``threshold``."""
    from rdkit import DataStructs

    out: list[tuple[int, int]] = []
    for k in range(len(fps) - 1):
        sims = np.asarray(DataStructs.BulkTanimotoSimilarity(fps[k], list(fps[k + 1 :])))
        out.extend((k, int(j) + k + 1) for j in np.nonzero(sims >= threshold)[0])
    return out


def parent_pairs(edges_df: pl.DataFrame, drug_ids: set[str]) -> list[tuple[str, str]]:
    """``DRG-DRG`` ``PARENT`` pairs with both endpoints among ``drug_ids``."""
    sub = edges_df.filter((pl.col("label") == "DRG-DRG") & (pl.col("relation") == "PARENT"))
    return [
        (str(a), str(b))
        for a, b in sub.select(["from", "to"]).iter_rows()
        if str(a) in drug_ids and str(b) in drug_ids
    ]


# ------------------------------------------------------------------------------ clustering


class _UnionFind:
    def __init__(self, items: Iterable[str]) -> None:
        self.parent = {x: x for x in items}

    def find(self, x: str) -> str:
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:  # path compression
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def group_drugs(
    all_drug_ids: Sequence[str],
    similar_id_pairs: Iterable[tuple[str, str]],
    linked_id_pairs: Iterable[tuple[str, str]] = (),
    no_smiles_ids: Iterable[str] = (),
    no_smiles_policy: str = "train_only",
) -> tuple[dict[str, str], set[str]]:
    """Connected components over similarity and ``PARENT`` links.

    Returns ``(cluster_of, forced_train)``. ``cluster_of`` maps each drug to a stable id
    ``C00000``, ``C00001``, ... (clusters ordered by their smallest drug id). ``forced_train`` is
    the set of drugs that may only be in ``train`` (policy ``train_only``): every member of a
    cluster in which *no* drug has a usable SMILES.
    """
    if no_smiles_policy not in NO_SMILES_POLICIES:
        raise ValueError(f"no_smiles_policy must be one of {NO_SMILES_POLICIES}, got {no_smiles_policy!r}")
    uf = _UnionFind(all_drug_ids)
    for a, b in list(similar_id_pairs) + list(linked_id_pairs):
        uf.union(a, b)

    members: dict[str, list[str]] = defaultdict(list)
    for d in all_drug_ids:
        members[uf.find(d)].append(d)
    ordered = sorted(members.values(), key=lambda m: min(m))
    cluster_of: dict[str, str] = {}
    for n, group in enumerate(ordered):
        for d in group:
            cluster_of[d] = f"C{n:05d}"

    forced: set[str] = set()
    if no_smiles_policy == "train_only":
        no_smiles = set(no_smiles_ids)
        cluster_members: dict[str, list[str]] = defaultdict(list)
        for d, c in cluster_of.items():
            cluster_members[c].append(d)
        structureless = {c for c, m in cluster_members.items() if all(d in no_smiles for d in m)}
        forced = {d for d, c in cluster_of.items() if c in structureless}
    return cluster_of, forced


def assign_splits(
    cluster_sizes: Mapping[str, int],
    forced_train_clusters: set[str] = frozenset(),  # type: ignore[assignment]
    fractions: Sequence[float] = DEFAULT_FRACTIONS,
    seed: int = DEFAULT_SEED,
) -> dict[str, str]:
    """Assign whole clusters to splits.

    Clusters are visited in a seeded random order and each goes to the split that is furthest
    below its target share, so splits stay balanced without systematically placing the big
    clusters in one split. Forced clusters go to ``train`` and do not count towards the targets
    (``cal``/``test`` are fractions of the assignable drugs).
    """
    if len(fractions) != 3 or abs(sum(fractions) - 1.0) > 1e-9 or min(fractions) <= 0:
        raise ValueError(f"fractions must be three positive numbers summing to 1, got {fractions!r}")
    out = {c: "train" for c in forced_train_clusters}
    assignable = sorted(c for c in cluster_sizes if c not in forced_train_clusters)
    total = sum(cluster_sizes[c] for c in assignable)
    targets = [f * total for f in fractions]
    current = [0.0, 0.0, 0.0]
    rng = np.random.default_rng(seed)
    for i in rng.permutation(len(assignable)):
        cid = assignable[int(i)]
        deficits = [targets[k] - current[k] for k in range(3)]
        k = int(np.argmax(deficits))  # ties go to the earlier split (train, cal, test)
        out[cid] = SPLIT_NAMES[k]
        current[k] += cluster_sizes[cid]
    return out


# -------------------------------------------------------------------------- full pipeline


def count_eligible_diseases(sets_df: pl.DataFrame, drugs: set[str], tier: int, min_each: int = 1) -> int:
    """Count diseases with >= ``min_each`` benefit drugs and >= ``min_each`` tier-``tier`` harm drugs."""
    benefit, harm = group_sets_by_disease(sets_df, pool=drugs, harm_tiers=(tier,))
    return sum(
        1 for d in set(benefit) & set(harm) if len(benefit[d]) >= min_each and len(harm[d]) >= min_each
    )


eligible_diseases = count_eligible_diseases


def content_sha256(splits_df: pl.DataFrame) -> str:
    """Hash of the split assignment itself (independent of parquet byte layout)."""
    h = hashlib.sha256()
    for row in splits_df.sort("drug_id").select(["drug_id", "split", "cluster_id"]).iter_rows():
        h.update(("\t".join(map(str, row)) + "\n").encode("utf-8"))
    return h.hexdigest()


def build_splits(
    nodes_df: pl.DataFrame,
    edges_df: pl.DataFrame,
    *,
    threshold: float = DEFAULT_THRESHOLD,
    fractions: Sequence[float] = DEFAULT_FRACTIONS,
    seed: int = DEFAULT_SEED,
    no_smiles_policy: str = "train_only",
    sets_df: pl.DataFrame | None = None,
    fp_radius: int = FP_RADIUS,
    fp_bits: int = FP_BITS,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Return ``(splits_df, stats)``.

    ``splits_df`` columns: ``drug_id, split, cluster_id, seed, has_smiles, forced_train``.
    """
    all_ids, smiles = load_drug_smiles(nodes_df)
    fp_ids, fps, unparsable = morgan_fingerprints(smiles, fp_radius=fp_radius, fp_bits=fp_bits)
    no_smiles = set(all_ids) - set(fp_ids)

    sim_idx = similar_pairs(fps, threshold)
    sim_pairs = [(fp_ids[i], fp_ids[j]) for i, j in sim_idx]
    par_pairs = parent_pairs(edges_df, set(all_ids))

    cluster_of, forced = group_drugs(all_ids, sim_pairs, par_pairs, no_smiles, no_smiles_policy)
    sizes: dict[str, int] = defaultdict(int)
    for d, c in cluster_of.items():
        sizes[c] += 1
    forced_clusters = {cluster_of[d] for d in forced}
    split_of_cluster = assign_splits(sizes, forced_clusters, fractions, seed)

    splits_df = pl.DataFrame(
        {
            "drug_id": all_ids,
            "split": [split_of_cluster[cluster_of[d]] for d in all_ids],
            "cluster_id": [cluster_of[d] for d in all_ids],
            "seed": [seed] * len(all_ids),
            "has_smiles": [d not in no_smiles for d in all_ids],
            "forced_train": [d in forced for d in all_ids],
        }
    )

    by_split = {s: set(splits_df.filter(pl.col("split") == s)["drug_id"].to_list()) for s in SPLIT_NAMES}
    cluster_counts = sorted(sizes.values(), reverse=True)
    stats: dict[str, Any] = {
        "n_drugs": len(all_ids),
        "n_drugs_with_smiles": len(fp_ids),
        "n_drugs_without_smiles": len(no_smiles),
        "n_unparsable_smiles": len(unparsable),
        "n_similar_pairs_at_threshold": len(sim_pairs),
        "n_parent_pairs_used": len(par_pairs),
        "n_clusters": len(sizes),
        "largest_clusters": cluster_counts[:5],
        "largest_cluster_pct_of_drugs": round(100.0 * cluster_counts[0] / len(all_ids), 2) if all_ids else 0.0,
        "n_forced_train_drugs": len(forced),
        **{f"n_drugs_{s}": len(by_split[s]) for s in SPLIT_NAMES},
        **{
            f"n_clusters_{s}": len({cluster_of[d] for d in by_split[s]})
            for s in SPLIT_NAMES
        },
        "threshold": threshold,
        "fractions": list(fractions),
        "seed": seed,
        "no_smiles_policy": no_smiles_policy,
        "fingerprint": f"morgan_r{fp_radius}_{fp_bits}bit",
        "splits_content_sha256": content_sha256(splits_df),
    }
    if sets_df is not None:
        for s in HELD_OUT:
            for tier in (1, 2, 3):
                stats[f"{s}_eligible_diseases_tier{tier}"] = eligible_diseases(sets_df, by_split[s], tier)
                stats[f"{s}_eligible_diseases_tier{tier}_ge3"] = eligible_diseases(sets_df, by_split[s], tier, 3)
    return splits_df, stats


def _heldout_leak_expr(
    stripped_relations: Sequence[tuple[str, str]] = STRIPPED_HELDOUT_RELATIONS,
) -> pl.Expr:
    """Match ``DRG-DIS`` edges plus non-``DRG-DIS`` indication relations (DEC-013)."""
    expr = pl.col("label") == "DRG-DIS"
    for lbl, rel in stripped_relations:
        expr = expr | ((pl.col("label") == lbl) & (pl.col("relation") == rel))
    return expr


def build_train_subgraph(
    nodes_df: pl.DataFrame,
    edges_df: pl.DataFrame,
    splits_df: pl.DataFrame,
    *,
    stripped_relations: Sequence[tuple[str, str]] = STRIPPED_HELDOUT_RELATIONS,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Drop ``DRG-DIS`` and DEC-013 indication edges touching ``cal``/``test`` drugs."""
    held = splits_df.filter(pl.col("split").is_in(list(HELD_OUT)))["drug_id"].cast(pl.String).to_list()
    touches_held = pl.col("from").is_in(held) | pl.col("to").is_in(held)
    train_edges = edges_df.filter(~(_heldout_leak_expr(stripped_relations) & touches_held))
    return nodes_df, train_edges


def write_stats_csv(stats: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["metric", "value"])
        for k, v in stats.items():
            writer.writerow([k, json.dumps(v) if isinstance(v, (list, dict)) else v])


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="M7: analogue-aware splits and train_subgraph.")
    add_config_arg(p)
    p.add_argument("--subgraph-dir", type=Path, required=True, help="Dir with nodes.parquet and edges.parquet (M4a).")
    p.add_argument("--out-dir", type=Path, default=None, help="Writes splits_v1.parquet and train_subgraph/.")
    p.add_argument("--sets", type=Path, default=None, help="harm_benefit_sets.parquet (adds eligible-disease counts).")
    p.add_argument("--threshold", type=float, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--no-smiles-policy", choices=list(NO_SMILES_POLICIES), default=None)
    p.add_argument("--stats-csv", type=Path, default=None)
    args = p.parse_args(argv)

    app_cfg = load_config(args.config) if args.config else get_config()
    sp_cfg = app_cfg.data.splits
    out_dir = args.out_dir or app_cfg.paths.data_dir
    threshold = args.threshold if args.threshold is not None else sp_cfg.threshold
    seed = args.seed if args.seed is not None else sp_cfg.seed
    policy = args.no_smiles_policy or sp_cfg.no_smiles_policy
    stats_csv = args.stats_csv or (app_cfg.paths.results_dir / "split_stats.csv")

    nodes_df = pl.read_parquet(args.subgraph_dir / "nodes.parquet")
    edges_df = pl.read_parquet(args.subgraph_dir / "edges.parquet")
    sets_df = pl.read_parquet(args.sets) if args.sets else None

    splits_df, stats = build_splits(
        nodes_df,
        edges_df,
        threshold=threshold,
        fractions=sp_cfg.fractions,
        seed=seed,
        no_smiles_policy=policy,
        sets_df=sets_df,
        fp_radius=sp_cfg.fp_radius,
        fp_bits=sp_cfg.fp_bits,
    )
    train_nodes, train_edges = build_train_subgraph(
        nodes_df,
        edges_df,
        splits_df,
        stripped_relations=sp_cfg.stripped_heldout_relations,
    )
    stats["edges_total"] = edges_df.height
    stats["edges_train_subgraph"] = train_edges.height
    drg_dis_full = edges_df.filter(pl.col("label") == "DRG-DIS").height
    drg_dis_kept = train_edges.filter(pl.col("label") == "DRG-DIS").height
    stats["drg_dis_edges_removed"] = drg_dis_full - drg_dis_kept
    stats["heldout_leak_edges_removed"] = edges_df.height - train_edges.height

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train_subgraph").mkdir(parents=True, exist_ok=True)
    splits_df.write_parquet(out_dir / "splits_v1.parquet")
    train_nodes.write_parquet(out_dir / "train_subgraph" / "nodes.parquet")
    train_edges.write_parquet(out_dir / "train_subgraph" / "edges.parquet")
    write_stats_csv(stats, stats_csv)

    print(json.dumps(stats, indent=2))
    print(f"\nWrote {out_dir / 'splits_v1.parquet'}, {out_dir / 'train_subgraph'}, {stats_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
