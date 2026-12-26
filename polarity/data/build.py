"""Build the benchmark release (``data/releases/v<version>/``) (M1.1-M1.7): labels, decoupled splits, matched pairs, features.

    python -m polarity.data.build

The builder runs on CPU. External safety tables (SIDEKICK, DrugCentral, WITHDRAWN, SIDER 4) are
optional inputs under ``data/external/``; without them the benchmark is built from OptimusKG's own
indication / contraindication / withdrawn / boxed-warning information and the manifest says so.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from polarity.core import paths
import polars as pl

from polarity.core import config, paths
from polarity.data import features, inputs, leakage, matching, splits
from polarity.data.inputs import RawInputs
from polarity.core.schemas import (
    ALL_FILES,
    LABELS_COLUMNS,
    MANIFEST_FILE,
    SPLIT_NAMES,
    validate_benchmark_dir,
)

TARGET_VOCAB_FILE = "target_vocab.json"


_B = config.section("benchmark")["build"]


@dataclass(frozen=True)
class BuildConfig:
    """Defaults come from ``config/benchmark.yaml``; change them there (and bump ``benchmark_version``)."""

    seed: int = _B["seed"]
    tanimoto_threshold: float = _B["tanimoto_threshold"]
    min_test_pairs: int = _B["min_test_pairs"]
    degree_caliper: float = _B["degree_caliper"]
    target_caliper: int | None = _B["target_caliper"]
    contra_tier: str = _B["contra_tier"]
    flag_propagation: str = _B["flag_propagation"]  # none | target_overlap | all (DEC-017)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_labels(
    raw: RawInputs, cfg: BuildConfig, drug_targets: Mapping[str, Mapping[str, int]] | None = None
) -> pl.DataFrame:
    rows = inputs.kg_label_rows(
        raw.nodes, raw.edges, contra_tier=cfg.contra_tier, flag_propagation=cfg.flag_propagation,
        drug_targets=drug_targets if drug_targets is not None else features.pharmacological_target_actions(raw.edges),
        extra_drug_flags=raw.drug_flags or None,
    )
    if raw.external_labels is not None and raw.external_labels.height:
        rows = pl.concat([rows, raw.external_labels.select(rows.columns)])
    drugs = set(raw.nodes.filter(pl.col("label") == "DRG")["id"].to_list())
    dis = set(raw.nodes.filter(pl.col("label") == "DIS")["id"].to_list())
    rows = rows.filter(pl.col("drug_id").is_in(drugs) & pl.col("disease_id").is_in(dis))
    return inputs.resolve_label_rows(rows)


def build_benchmark(raw: RawInputs, out_dir: Path | str, cfg: BuildConfig = BuildConfig()) -> dict[str, Any]:
    """Build all benchmark files into ``out_dir`` and return the manifest dict."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    drug_targets = features.pharmacological_target_actions(raw.edges)
    labels = build_labels(raw, cfg, drug_targets)
    ids, bits, has_structure = features.drug_fingerprints(raw)
    vocab_list = features.gene_vocab(raw.edges, drug_targets)
    vocab = {g: i for i, g in enumerate(vocab_list)}

    parents = splits.parent_pairs_from_edges(raw.edges, set(ids))
    labels, split_report = splits.build_split_columns(
        labels,
        ids=ids,
        bits=bits,
        has_structure=has_structure,
        atc=raw.atc,
        drug_targets=drug_targets,
        disease_areas=splits.disease_areas_from_nodes(raw.nodes),
        seed=cfg.seed,
        tanimoto_threshold=cfg.tanimoto_threshold,
        parent_pairs=parents,
    )
    split_report.pop("_partitions", None)
    labels = labels.select(LABELS_COLUMNS)

    triples = features.build_triples_table(raw)
    nodes = features.build_nodes_table(raw)
    drug_feat = features.build_drug_features(raw, ids, bits, has_structure, drug_targets, vocab)
    dis_feat = features.build_disease_features(raw, labels, vocab)

    # matching inputs
    base_deg = matching.background_degree(triples)
    target_counts = {d: len(t) for d, t in drug_targets.items()}
    drug_target_idx = {d: {vocab[g] for g in t if g in vocab} for d, t in drug_targets.items()}
    dis_genes = {d: set(i) for d, i in dis_feat.select("disease_id", "gene_indices").iter_rows()}
    rare = set(dis_feat.filter(pl.col("is_rare_disease"))["disease_id"].to_list())
    matched_frames: list[pl.DataFrame] = []
    match_report: dict[str, Any] = {}
    for name in SPLIT_NAMES:
        deg = matching.split_local_degree(base_deg, labels, f"split_{name}")
        m, info = matching.build_matched_pairs_for_split(
            labels,
            split_name=name,
            degree=deg,
            target_counts=target_counts,
            drug_targets=drug_target_idx,
            disease_genes=dis_genes,
            rare_diseases=rare,
            deg_caliper=cfg.degree_caliper,
            target_caliper=cfg.target_caliper,
            min_test_pairs=cfg.min_test_pairs,
            seed=cfg.seed,
        )
        matched_frames.append(m)
        match_report[name] = info
    matched = pl.concat(matched_frames)

    for fname, df in {
        "triples.parquet": triples,
        "nodes.parquet": nodes,
        "labels_safety.parquet": labels,
        "matched_pairs.parquet": matched,
        "drug_features.parquet": drug_feat,
        "disease_features.parquet": dis_feat,
    }.items():
        df.write_parquet(out / fname)
    (out / TARGET_VOCAB_FILE).write_text(json.dumps(vocab, sort_keys=True), encoding="utf-8")

    tier_counts = {k: int(v) for k, v in labels.group_by("tier").len().iter_rows()}
    manifest: dict[str, Any] = {
        "version": out.name,  # the release folder is its version; the configured default is not necessarily what is being built
        "config": asdict(cfg),
        "label_sources": {
            "optimuskg": True,
            "external": sorted(raw.notes.get("external", {}) or {}),
            "external_report": raw.notes.get("external", {}),
            "atc_available": bool(raw.atc),
            "enabled": raw.notes.get("label_sources_enabled", []),
        },
        "inputs": raw.notes.get("input_hashes", {}),
        "tier_counts": tier_counts,
        "split_report": split_report,
        "matching": match_report,
        "n_drugs": len(ids),
        "n_drugs_with_structure": len(has_structure),
        "target_vocab_path": TARGET_VOCAB_FILE,
        "n_target_vocab": len(vocab),
        "files": {},
    }
    manifest["leakage"] = leakage.check_benchmark_dir(out, manifest=manifest)
    manifest["leakage_all_pass"] = all(v["pass"] for v in manifest["leakage"].values())
    for fname in (*[f for f in ALL_FILES if f != MANIFEST_FILE], TARGET_VOCAB_FILE):
        f = out / fname
        manifest["files"][fname] = {
            "sha256": sha256_file(f),
            "rows": int(pl.read_parquet(f).height) if fname.endswith(".parquet") else len(vocab),
        }
    (out / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2, sort_keys=True, default=str), encoding="utf-8")
    validate_benchmark_dir(out)
    return manifest


def verify_manifest(path: Path | str) -> dict[str, bool]:
    """Re-hash every file listed in the manifest; ``{file: matches}``."""
    path = Path(path)
    manifest = json.loads((path / MANIFEST_FILE).read_text(encoding="utf-8"))
    return {f: (path / f).is_file() and sha256_file(path / f) == meta["sha256"] for f, meta in manifest["files"].items()}  # missing = False


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--subgraph-dir", default=str(paths.subgraph_dir()), help="drug-centric subgraph (nodes/edges parquet)")
    ap.add_argument("--external-dir", default=str(paths.external_dir()))
    ap.add_argument("--out-dir", default=str(paths.release_dir()))
    ap.add_argument("--seed", type=int, default=BuildConfig.seed)
    ap.add_argument("--min-test-pairs", type=int, default=BuildConfig.min_test_pairs)
    ap.add_argument("--flag-propagation", choices=["none", "target_overlap", "all"], default=BuildConfig.flag_propagation)
    ap.add_argument("--verify", metavar="DIR", help="only re-hash an existing benchmark directory")
    args = ap.parse_args(argv)
    if args.verify:
        res = verify_manifest(args.verify)
        for f, ok in res.items():
            print(("OK   " if ok else "FAIL ") + f)
        return 0 if all(res.values()) else 1
    raw = inputs.load_inputs(args.subgraph_dir, args.external_dir, config.section("benchmark")["label_sources"])
    cfg = BuildConfig(
        seed=args.seed, min_test_pairs=args.min_test_pairs,
        flag_propagation=args.flag_propagation,
    )
    manifest = build_benchmark(raw, args.out_dir, cfg)
    print(json.dumps({k: manifest[k] for k in ("tier_counts", "leakage_all_pass")}, indent=2))
    return 0 if manifest["leakage_all_pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
