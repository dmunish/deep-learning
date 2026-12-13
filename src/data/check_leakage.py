"""M7: automated leakage report for ``splits_v1.parquet`` and ``train_subgraph/``.

Checks (each is pass/fail in ``results/leakage_report.json``; the CLI exits 1 if any fails):

1. ``max_tanimoto``: the highest Morgan Tanimoto similarity between a ``test`` drug and any
   ``train`` drug is below the threshold (same for ``cal`` vs ``train`` and ``test`` vs ``cal``).
2. ``no_drg_dis_for_heldout``: ``train_subgraph/`` has zero ``DRG-DIS`` edges touching a
   ``cal``/``test`` drug (reuses ``target_loader.find_drg_dis_leakage``).
3. ``parent_edges_do_not_bridge``: no ``DRG-DRG`` ``PARENT`` edge connects a ``train`` drug with a
   ``cal``/``test`` drug (DEC-010; reuses ``inventory_drg_drg``).
4. ``clusters_not_split``: every ``cluster_id`` lives in exactly one split.
5. ``only_drg_dis_removed`` (needs ``--subgraph-dir``): the only edges missing from
   ``train_subgraph/`` are ``DRG-DIS`` edges, so nothing else was stripped by accident.

It also reports, for information, the relation types of every remaining edge that touches a
``cal``/``test`` drug (project.md 2.2 step 4) and how many held-out drugs have no SMILES.

CLI::

    python -m src.data.check_leakage --splits data/splits_v1.parquet \\
        --train-subgraph data/train_subgraph --subgraph-dir data/drug_centric_subgraph
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import polars as pl

from src.config import add_config_arg, get_config, load_config
from src.data.build_splits import (
    DEFAULT_THRESHOLD,
    FP_BITS,
    FP_RADIUS,
    STRIPPED_HELDOUT_RELATIONS,
    load_drug_smiles,
    morgan_fingerprints,
)
from src.data.io import split_pool
from src.data.inventory_drg_drg import inventory_drg_drg
from src.data.target_loader import find_drg_dis_leakage


def _drugs(splits_df: pl.DataFrame, names: Sequence[str]) -> set[str]:
    out: set[str] = set()
    for name in names:
        out |= split_pool(splits_df, name)
    return out


def max_cross_similarity(
    fp_by_drug: Mapping[str, Any],
    group_a: set[str],
    group_b: set[str],
) -> dict[str, Any]:
    """Highest Tanimoto similarity between a drug in ``group_a`` and one in ``group_b``."""
    from rdkit import DataStructs

    a_ids = sorted(d for d in group_a if d in fp_by_drug)
    b_ids = sorted(d for d in group_b if d in fp_by_drug)
    if not a_ids or not b_ids:
        return {"max_similarity": None, "pair": None, "n_a": len(a_ids), "n_b": len(b_ids)}
    b_fps = [fp_by_drug[d] for d in b_ids]
    best, best_pair = -1.0, None
    for a in a_ids:
        sims = np.asarray(DataStructs.BulkTanimotoSimilarity(fp_by_drug[a], b_fps))
        j = int(np.argmax(sims))
        if float(sims[j]) > best:
            best, best_pair = float(sims[j]), (a, b_ids[j])
    return {"max_similarity": best, "pair": list(best_pair) if best_pair else None, "n_a": len(a_ids), "n_b": len(b_ids)}


def relation_types_touching(edges_df: pl.DataFrame, drugs: set[str]) -> dict[str, int]:
    """Edge counts per ``label:relation`` for edges with an endpoint in ``drugs``."""
    held = sorted(drugs)
    sub = edges_df.filter(pl.col("from").is_in(held) | pl.col("to").is_in(held))
    counts = sub.group_by(["label", "relation"]).len().sort("len", descending=True)
    return {f"{lbl}:{rel}": int(n) for lbl, rel, n in counts.iter_rows()}


def check_leakage(
    splits_df: pl.DataFrame,
    nodes_df: pl.DataFrame,
    train_edges_df: pl.DataFrame,
    *,
    full_edges_df: pl.DataFrame | None = None,
    threshold: float = DEFAULT_THRESHOLD,
    fp_radius: int = FP_RADIUS,
    fp_bits: int = FP_BITS,
    stripped_relations: Sequence[tuple[str, str]] = STRIPPED_HELDOUT_RELATIONS,
) -> dict[str, Any]:
    """Run every check; returns the report (``report["passed"]`` is the overall verdict)."""
    train = _drugs(splits_df, ["train"])
    cal = _drugs(splits_df, ["cal"])
    test = _drugs(splits_df, ["test"])
    held = cal | test

    _, smiles = load_drug_smiles(nodes_df)
    fp_ids, fps, _ = morgan_fingerprints(smiles, fp_radius=fp_radius, fp_bits=fp_bits)
    fp_by_drug = dict(zip(fp_ids, fps))

    checks: dict[str, dict[str, Any]] = {}

    sims = {
        "test_vs_train": max_cross_similarity(fp_by_drug, test, train),
        "cal_vs_train": max_cross_similarity(fp_by_drug, cal, train),
        "test_vs_cal": max_cross_similarity(fp_by_drug, test, cal),
    }
    worst = max((v["max_similarity"] for v in sims.values() if v["max_similarity"] is not None), default=None)
    checks["max_tanimoto"] = {
        "passed": worst is None or worst < threshold,
        "threshold": threshold,
        "fingerprint": f"morgan_r{fp_radius}_{fp_bits}bit",
        **sims,
    }

    drg_dis = train_edges_df.filter(pl.col("label") == "DRG-DIS")
    leaks = find_drg_dis_leakage(drg_dis.select(["from", "to", "label"]).iter_rows(named=True), held)
    checks["no_drg_dis_for_heldout"] = {
        "passed": len(leaks) == 0,
        "n_leaking_edges": len(leaks),
        "examples": [list(x) for x in leaks[:5]],
    }

    inv = inventory_drg_drg(train_edges_df, splits_df)
    parent = inv["relations"].get("PARENT", {})
    bridging = int(parent.get("split_bridges", {}).get("heldout-train", 0))
    checks["parent_edges_do_not_bridge"] = {
        "passed": bridging == 0,
        "n_parent_edges_total": int(parent.get("count", 0)),
        "n_parent_edges_bridging_train_and_heldout": bridging,
    }

    spans = (
        splits_df.group_by("cluster_id").agg(pl.col("split").n_unique().alias("n_splits")).filter(pl.col("n_splits") > 1)
    )
    checks["clusters_not_split"] = {
        "passed": spans.height == 0,
        "n_clusters_spanning_splits": spans.height,
        "examples": spans["cluster_id"].head(5).to_list(),
    }

    if full_edges_df is not None:
        full_rel = full_edges_df.group_by(["label", "relation"]).len().rename({"len": "full"})
        kept_rel = train_edges_df.group_by(["label", "relation"]).len().rename({"len": "kept"})
        diff_rel = full_rel.join(kept_rel, on=["label", "relation"], how="left").with_columns(
            pl.col("kept").fill_null(0)
        )
        removed_by_pair: dict[tuple[str, str], int] = {}
        removed_by_label: dict[str, int] = defaultdict(int)
        for lbl, rel, f_cnt, k_cnt in diff_rel.select(["label", "relation", "full", "kept"]).iter_rows():
            delta = int(f_cnt - k_cnt)
            if delta != 0:
                removed_by_pair[(str(lbl), str(rel))] = delta
                removed_by_label[str(lbl)] += delta
        allowed_extra = set(stripped_relations)
        all_allowed = all(
            (lbl == "DRG-DIS" or (lbl, rel) in allowed_extra) and cnt > 0
            for (lbl, rel), cnt in removed_by_pair.items()
        )
        checks["only_drg_dis_removed"] = {
            "passed": all_allowed,
            "edges_removed_by_label": dict(sorted(removed_by_label.items())),
            "edges_removed_by_relation": {f"{lbl}:{rel}": cnt for (lbl, rel), cnt in sorted(removed_by_pair.items())},
        }

    rel_counts = relation_types_touching(train_edges_df, held)
    extra_leaks = {
        f"{lbl}:{rel}": rel_counts[f"{lbl}:{rel}"]
        for lbl, rel in stripped_relations
        if rel_counts.get(f"{lbl}:{rel}", 0) > 0
    }
    checks["no_extra_indication_for_heldout"] = {
        "passed": len(extra_leaks) == 0,
        "n_leaking_edges": sum(extra_leaks.values()),
        "leaking_relations": extra_leaks,
    }

    report: dict[str, Any] = {
        "passed": all(c["passed"] for c in checks.values()),
        "n_drugs": {"train": len(train), "cal": len(cal), "test": len(test)},
        "heldout_drugs_without_smiles": len([d for d in held if d not in fp_by_drug]),
        "checks": checks,
        "relation_types_on_edges_touching_heldout_drugs": rel_counts,
    }
    return report


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="M7: leakage report for splits and train_subgraph.")
    add_config_arg(p)
    p.add_argument("--splits", type=Path, required=True, help="data/splits_v1.parquet")
    p.add_argument("--train-subgraph", type=Path, required=True, help="Dir with nodes.parquet and edges.parquet.")
    p.add_argument("--subgraph-dir", type=Path, default=None, help="Full M4a subgraph dir (enables only_drg_dis_removed).")
    p.add_argument("--threshold", type=float, default=None)
    p.add_argument("--out-json", type=Path, default=None)
    args = p.parse_args(argv)

    app_cfg = load_config(args.config) if args.config else get_config()
    sp_cfg = app_cfg.data.splits
    threshold = args.threshold if args.threshold is not None else sp_cfg.threshold
    out_json = args.out_json or (app_cfg.paths.results_dir / "leakage_report.json")

    report = check_leakage(
        pl.read_parquet(args.splits),
        pl.read_parquet(args.train_subgraph / "nodes.parquet"),
        pl.read_parquet(args.train_subgraph / "edges.parquet"),
        full_edges_df=pl.read_parquet(args.subgraph_dir / "edges.parquet") if args.subgraph_dir else None,
        threshold=threshold,
        fp_radius=sp_cfg.fp_radius,
        fp_bits=sp_cfg.fp_bits,
        stripped_relations=sp_cfg.stripped_heldout_relations,
    )
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    for name, c in report["checks"].items():
        print(f"[{'PASS' if c['passed'] else 'FAIL'}] {name}")
    print(f"\nOverall: {'PASS' if report['passed'] else 'FAIL'}  ->  {out_json}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
