"""Automated leakage assertions for a built the benchmark directory (M1.3).

Run ``check_benchmark_dir`` after every build; the builder stores the result in ``manifest.json``
and tests assert every check passes. A check returns ``{"pass": bool, "detail": ...}``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from polarity.data.features import unpack_fp_b64
from polarity.data.splits import MAX_COMPONENT_FRACTION, max_cross_tanimoto
from polarity.core.schemas import FORBIDDEN_TRIPLE_RELATIONS, SPLIT_NAMES

HELD_OUT = ("val", "cal", "test")
COLD_DRUG_SPLITS = ("cold_drug_tanimoto", "cold_drug_umap", "cold_drug_target_atc")


def _res(ok: bool, detail: Any = None) -> dict[str, Any]:
    return {"pass": bool(ok), "detail": detail}


def drug_partitions(labels: pl.DataFrame, split_name: str) -> dict[str, set[str]]:
    col = f"split_{split_name}"
    out: dict[str, set[str]] = {}
    for part, sub in labels.group_by(col):
        out[str(part[0])] = set(sub["drug_id"].to_list())
    return out


def check_benchmark_dir(path: Path | str, *, manifest: dict[str, Any] | None = None) -> dict[str, dict[str, Any]]:
    path = Path(path)
    labels = pl.read_parquet(path / "labels_safety.parquet")
    triples = pl.read_parquet(path / "triples.parquet")
    matched = pl.read_parquet(path / "matched_pairs.parquet")
    drugs = pl.read_parquet(path / "drug_features.parquet")
    if manifest is None and (path / "manifest.json").exists():
        manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    report = (manifest or {}).get("split_report", {})
    results: dict[str, dict[str, Any]] = {}

    # 1. triples hold no drug-disease labels
    bad = set(triples["relation"].unique().to_list()) & FORBIDDEN_TRIPLE_RELATIONS
    results["triples_have_no_drug_disease_labels"] = _res(not bad, sorted(bad))

    # 2. no inverse leak: no two non-inverse rows that are mirror images
    fwd = triples.filter(~pl.col("is_inverse")).select("head_id", "relation", "tail_id")
    rev = fwd.select(pl.col("tail_id").alias("head_id"), "relation", pl.col("head_id").alias("tail_id"))
    mirrored = fwd.join(rev, on=["head_id", "relation", "tail_id"], how="inner").filter(
        pl.col("head_id") != pl.col("tail_id")
    )
    # relations that ever carry an inverse flag are the symmetric ones; any surviving mirror is a leak
    sym_rels = set(triples.filter(pl.col("is_inverse"))["relation"].unique().to_list())
    leak = mirrored.filter(pl.col("relation").is_in(sorted(sym_rels))).height
    results["no_inverse_leak"] = _res(leak == 0, int(leak))

    # 3. cold-drug splits: partitions are drug-disjoint, hence zero cold-start labels in train
    for name in COLD_DRUG_SPLITS:
        parts = drug_partitions(labels, name)
        train = parts.get("train", set())
        overlap = {d for p in HELD_OUT for d in parts.get(p, set()) & train}
        results[f"{name}_drug_disjoint"] = _res(not overlap, len(overlap))
        mcf = report.get(name, {}).get("max_component_fraction")
        if mcf is not None:
            results[f"{name}_max_component_fraction"] = _res(
                mcf < MAX_COMPONENT_FRACTION, round(float(mcf), 4)
            )

    # 4. Tanimoto: no held-out structure above the (possibly tightened) threshold to any train drug
    if "cold_drug_tanimoto" in report and drugs["has_structure"].any():
        thr = float(report["cold_drug_tanimoto"].get("threshold_used", 0.60))
        parts = drug_partitions(labels, "cold_drug_tanimoto")
        fp = {
            d: unpack_fp_b64(b)
            for d, b, h in drugs.select("drug_id", "morgan_fp_1024_b64", "has_structure").iter_rows()
            if h
        }
        tr = np.array([fp[d] for d in parts.get("train", set()) if d in fp])
        ho = np.array([fp[d] for p in HELD_OUT for d in parts.get(p, set()) if d in fp])
        best = max_cross_tanimoto(ho, tr) if len(tr) and len(ho) else 0.0
        # connected components guarantee < threshold only for pairs that were *linked*; any pair at
        # or above the threshold is linked, so cross-partition max must stay below it
        results["tanimoto_cross_partition_below_threshold"] = _res(best < thr, round(best, 4))

    # 5. double-cold: held-out drugs and diseases are both unseen in training
    col = "split_double_cold"
    tr = labels.filter(pl.col(col) == "train")
    ho = labels.filter(pl.col(col).is_in(list(HELD_OUT)))
    d_over = set(tr["drug_id"].to_list()) & set(ho["drug_id"].to_list())
    s_over = set(tr["disease_id"].to_list()) & set(ho["disease_id"].to_list())
    results["double_cold_unseen_drugs_and_diseases"] = _res(not d_over and not s_over, [len(d_over), len(s_over)])

    # 6. matched pairs sit inside one partition and use labelled benefit/harm drugs only
    problems = 0
    if matched.height:
        lab = labels.select("drug_id", "disease_id", "tier", *[f"split_{n}" for n in SPLIT_NAMES])
        for name in SPLIT_NAMES:
            m = matched.filter(pl.col("split_name") == name)
            if not m.height:
                continue
            c = f"split_{name}"
            ben = m.join(
                lab.select(pl.col("drug_id").alias("benefit_drug_id"), "disease_id", pl.col("tier").alias("bt"),
                           pl.col(c).alias("bp")),
                on=["benefit_drug_id", "disease_id"], how="left",
            )
            har = m.join(
                lab.select(pl.col("drug_id").alias("harm_drug_id"), "disease_id", pl.col("tier").alias("ht"),
                           pl.col(c).alias("hp")),
                on=["harm_drug_id", "disease_id"], how="left",
            )
            problems += int(ben.filter((pl.col("bt") != "indication") | (pl.col("bp") != pl.col("split_partition"))).height)
            problems += int(har.filter(pl.col("ht").is_null() | (pl.col("hp") != pl.col("split_partition"))).height)
            problems += int(har.filter(pl.col("ht") == "dual_polarity_overlap").height)
    results["matched_pairs_consistent_with_labels"] = _res(problems == 0, problems)

    return results


def assert_all_pass(results: dict[str, dict[str, Any]]) -> None:
    failed = {k: v for k, v in results.items() if not v["pass"]}
    if failed:
        raise AssertionError(f"the benchmark leakage checks failed: {failed}")
