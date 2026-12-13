"""Resume-safe batch LLM inference runner for M11 (Systems S4 & S5).

Runs `Qwen3-8B` (`qwen3-8b-hf`) across all five regimes:
    zeroshot, undirected, signed, shuffled, randomtext
on either:
  - `--pairs-parquet data/matched_pairs_v1.parquet` (matched-pair probe first), or
  - `--diseases <txt> --pool <txt>` (optionally stratified via `--sample-diseases N`).

Checkpoints every pair into `results/llm_raw/<regime>.jsonl` so interrupted runs
resume cleanly without recomputing completed `(disease_id, drug_id)` pairs, and
exports M3-compliant `results/preds/llm_<regime>.jsonl` files.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Iterable, Sequence

import polars as pl

from src.config import add_config_arg, get_config, load_config
from src.data.io import (
    add_data_dir_arg,
    extract_disease_areas,
    load_edges,
    load_matched_pairs,
    load_nodes,
    resolve_data_paths,
    resolve_targets,
)
from src.eval.validate_predictions import validate_file, write_predictions_jsonl
from src.models.llm.prompts import VALID_REGIMES, RegimeName
from src.models.llm.score_yes_no import BACKEND_REGISTRY, QwenYesNoScorer
from src.models.llm.serialize import KGContextSerializer


def sample_stratified_diseases(
    eligible_diseases: Sequence[str],
    nodes_df: pl.DataFrame,
    n_diseases: int = 150,
    seed: int = 42,
) -> list[str]:
    """Stratified sample of `n_diseases` eligible diseases across `therapeutic_areas`."""
    unique_dis = sorted(set(eligible_diseases))
    if n_diseases <= 0 or len(unique_dis) <= n_diseases:
        return unique_dis

    areas_map = extract_disease_areas(nodes_df, unique_dis, default_area="unknown")
    area_by_dis = {dis_id: areas[0] for dis_id, areas in areas_map.items()}

    groups: dict[str, list[str]] = defaultdict(list)
    for dis_id in unique_dis:
        groups[area_by_dis.get(dis_id, "unknown")].append(dis_id)

    rng = random.Random(seed)
    for g_list in groups.values():
        rng.shuffle(g_list)

    # Round-robin proportional allocation across therapeutic areas
    selected: list[str] = []
    area_keys = sorted(groups.keys())
    total = len(unique_dis)
    quotas = {k: max(1, round(n_diseases * len(groups[k]) / total)) for k in area_keys}

    for k in area_keys:
        take = min(quotas[k], len(groups[k]))
        selected.extend(groups[k][:take])
        groups[k] = groups[k][take:]

    if len(selected) > n_diseases:
        rng.shuffle(selected)
        selected = selected[:n_diseases]
    elif len(selected) < n_diseases:
        leftovers = [d for k in area_keys for d in groups[k]]
        rng.shuffle(leftovers)
        selected.extend(leftovers[: n_diseases - len(selected)])

    return sorted(selected)


def _load_completed_pairs(raw_path: Path) -> set[tuple[str, str]]:
    done: set[tuple[str, str]] = set()
    if not raw_path.exists():
        return done
    with raw_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            done.add((str(obj["disease_id"]), str(obj["drug_id"])))
    return done


def run_regime_inference(
    pairs: Iterable[tuple[str, str]],
    regime: RegimeName,
    serializer: KGContextSerializer,
    scorer: QwenYesNoScorer,
    raw_out: Path,
    pred_out: Path,
    split_id: str = "test_v1",
    *,
    max_paths: int = 20,
    max_chars: int = 3000,
) -> dict[str, int | str]:
    """Score all `(disease_id, drug_id)` pairs for `regime`, resuming from `raw_out`."""
    pair_list = list(pairs)
    raw_out.parent.mkdir(parents=True, exist_ok=True)
    pred_out.parent.mkdir(parents=True, exist_ok=True)

    done = _load_completed_pairs(raw_out)
    newly_scored = 0

    with raw_out.open("a", encoding="utf-8") as raw_fh:
        for dis_id, drg_id in pair_list:
            if (dis_id, drg_id) in done:
                continue
            prompt = serializer.build_prompt(
                drug_id=drg_id,
                disease_id=dis_id,
                regime=regime,
                max_paths=max_paths,
                max_chars=max_chars,
            )
            res = scorer.score_prompt(
                prompt=prompt,
                drug_name=serializer.node_name(drg_id),
                disease_name=serializer.node_name(dis_id),
            )
            record = {
                "disease_id": dis_id,
                "drug_id": drg_id,
                "regime": regime,
                **asdict(res),
            }
            raw_fh.write(json.dumps(record) + "\n")
            raw_fh.flush()
            done.add((dis_id, drg_id))
            newly_scored += 1

    target_set = set(pair_list)
    model_name = f"qwen3_8b_{regime}"

    def _iter_pred_rows():
        seen_pred: set[tuple[str, str]] = set()
        with raw_out.open("r", encoding="utf-8") as raw_fh:
            for line in raw_fh:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                key = (str(obj["disease_id"]), str(obj["drug_id"]))
                if key not in target_set or key in seen_pred:
                    continue
                seen_pred.add(key)
                yield {
                    "disease_id": key[0],
                    "drug_id": key[1],
                    "score": float(obj["score"]),
                    "model_name": model_name,
                    "split_id": split_id,
                }

    written = write_predictions_jsonl(_iter_pred_rows(), pred_out)

    if written > 0:
        errs, _ = validate_file(pred_out, strict_pool=False)
        if errs:
            raise ValueError(f"Generated LLM predictions '{pred_out}' failed M3 schema validation: {errs[:5]}")

    return {
        "regime": regime,
        "requested_pairs": len(pair_list),
        "newly_scored": newly_scored,
        "predictions_written": written,
    }


def _pairs_from_matched_parquet(
    matched_path: Path,
    *,
    pair_split: str | None = "test",
    pair_tier: int | None = None,
) -> list[tuple[str, str]]:
    mp = load_matched_pairs(matched_path)
    if pair_split and "split" in mp.columns:
        mp = mp.filter(pl.col("split") == pair_split)
    if pair_tier is not None and "tier" in mp.columns:
        mp = mp.filter(pl.col("tier") == int(pair_tier))

    pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for row in mp.iter_rows(named=True):
        dis_id = row.get("disease_id")
        if dis_id is None:
            continue
        for col in ("benefit_drug_id", "harm_drug_id"):
            drg_id = row.get(col)
            if drg_id is None:
                continue
            k = (str(dis_id), str(drg_id))
            if k not in seen:
                seen.add(k)
                pairs.append(k)
    return pairs


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run resume-safe M11 Qwen3-8B inference.")
    add_config_arg(parser)
    add_data_dir_arg(parser)
    parser.add_argument("--train-nodes", type=Path, default=None)
    parser.add_argument("--train-edges", type=Path, default=None)
    parser.add_argument("--diseases", type=Path, default=None)
    parser.add_argument("--pool", type=Path, default=None)
    parser.add_argument("--sets", type=Path, default=None)
    parser.add_argument("--splits", type=Path, default=None)
    parser.add_argument("--split-name", choices=["train", "cal", "test"], default=None)
    parser.add_argument("--sample-diseases", type=int, default=0, help="If >0, stratified sample N diseases.")
    parser.add_argument("--out-sampled-diseases", type=Path, default=None, help="Optional path to save sampled disease IDs.")
    parser.add_argument("--pairs-parquet", type=Path, default=None, help="Optional matched_pairs_v1.parquet")
    parser.add_argument("--use-matched-pairs", action="store_true", help="Load matched_pairs_v1.parquet from --data-dir.")
    parser.add_argument("--pair-split", type=str, default=None, help="Split filter for matched_pairs (`''` disables).")
    parser.add_argument("--pair-tier", type=int, default=None, help="Optional tier filter for matched_pairs.")
    parser.add_argument("--regimes", nargs="+", choices=list(VALID_REGIMES), default=None)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--backend", choices=list(BACKEND_REGISTRY), default=None)
    parser.add_argument("--base-url", type=str, default=None)
    parser.add_argument("--num-ctx", type=int, default=None)
    parser.add_argument("--no-drg-phe-contra", action="store_true", help="Exclude DRG-PHE CONTRAINDICATION in Signed.")
    parser.add_argument("--no-drg-drg", action="store_true", help="Exclude DRG-DRG edges from KG context (DEC-010 fallback).")
    parser.add_argument(
        "--no-mask-exact-name",
        action="store_true",
        help="DEC-015 ablation: keep drug-phenotype-disease paths whose phenotype is named like the disease.",
    )
    parser.add_argument("--split-id", type=str, default=None)
    parser.add_argument("--raw-dir", type=Path, default=None)
    parser.add_argument("--pred-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    app_cfg = load_config(args.config) if args.config else get_config()
    lc = app_cfg.models.llm
    pc = app_cfg.paths
    split_name = args.split_name or app_cfg.eval.split
    pair_split = args.pair_split if args.pair_split is not None else app_cfg.eval.split
    regimes = args.regimes if args.regimes is not None else list(lc.regimes)
    model_name = args.model or lc.model
    backend = args.backend or lc.backend
    base_url = args.base_url or lc.base_url
    num_ctx = args.num_ctx if args.num_ctx is not None else lc.num_ctx
    split_id = args.split_id or lc.split_id
    raw_dir = args.raw_dir or pc.llm_raw_dir
    pred_dir = args.pred_dir or pc.preds_dir

    paths = resolve_data_paths(args.data_dir, config=app_cfg)
    nodes_df = load_nodes(args.train_nodes or paths.train_nodes, config=app_cfg)
    edges_df = load_edges(args.train_edges or paths.train_edges, config=app_cfg)
    serializer = KGContextSerializer(
        nodes_df,
        edges_df,
        seed=lc.seed,
        include_drg_phe_contra=(not args.no_drg_phe_contra) and lc.include_drg_phe_contra,
        include_drg_drg=(not args.no_drg_drg) and lc.include_drg_drg,
        mask_exact_name_phenotype=(not args.no_mask_exact_name) and lc.mask_exact_name_phenotype,
    )
    scorer = QwenYesNoScorer(
        model=model_name,
        backend=backend,
        base_url=base_url,
        top_logprobs=lc.top_logprobs,
        num_ctx=num_ctx,
        timeout_s=lc.timeout_s,
    )

    pairs: list[tuple[str, str]] = []
    if args.pairs_parquet is not None or args.use_matched_pairs:
        mp_path = args.pairs_parquet or paths.matched_pairs
        pairs = _pairs_from_matched_parquet(
            mp_path,
            pair_split=pair_split.strip() or None,
            pair_tier=args.pair_tier,
        )
    else:
        try:
            diseases, pool, _, _ = resolve_targets(
                sets_path=args.sets,
                splits_path=args.splits,
                diseases_path=args.diseases,
                pool_path=args.pool,
                data_dir=args.data_dir,
                config=app_cfg,
                split_name=split_name,
            )
        except (FileNotFoundError, ValueError) as exc:
            parser.error(str(exc))

        if args.sample_diseases > 0:
            diseases = sample_stratified_diseases(diseases, nodes_df, n_diseases=args.sample_diseases, seed=lc.seed)
        if args.out_sampled_diseases is not None:
            args.out_sampled_diseases.parent.mkdir(parents=True, exist_ok=True)
            args.out_sampled_diseases.write_text("\n".join(diseases) + ("\n" if diseases else ""), encoding="utf-8")
        pairs = [(dis_id, drg_id) for dis_id in diseases for drg_id in pool]

    summaries = []
    pair_sets_by_regime: dict[str, set[tuple[str, str]]] = {}
    for reg in regimes:
        pred_out = pred_dir / f"llm_{reg}.jsonl"
        s = run_regime_inference(
            pairs=pairs,
            regime=reg,  # type: ignore[arg-type]
            serializer=serializer,
            scorer=scorer,
            raw_out=raw_dir / f"{reg}.jsonl",
            pred_out=pred_out,
            split_id=split_id,
            max_paths=lc.max_paths,
            max_chars=lc.max_chars,
        )
        summaries.append(s)
        if pred_out.is_file() and s["predictions_written"] > 0:
            df_reg = pl.read_ndjson(pred_out).select(["disease_id", "drug_id"])
            pair_sets_by_regime[reg] = {(str(d), str(r)) for d, r in df_reg.iter_rows()}

    # Guarantee identical (disease, drug) coverage across all executed regimes.
    if len(pair_sets_by_regime) > 1:
        ref = next(iter(pair_sets_by_regime.values()))
        mismatched = [reg for reg, pset in pair_sets_by_regime.items() if pset != ref]
        if mismatched:
            raise RuntimeError(f"Cross-regime (disease, drug) coverage mismatch for regimes: {mismatched}")

    print(json.dumps(summaries, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
