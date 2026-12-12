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

from src.data.taxonomy import parse_properties
from src.models.llm.prompts import VALID_REGIMES, RegimeName
from src.models.llm.score_yes_no import QwenYesNoScorer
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

    area_by_dis: dict[str, str] = {}
    target_set = set(unique_dis)
    for row in nodes_df.filter(pl.col("id").is_in(list(target_set))).select(["id", "properties"]).iter_rows():
        props = parse_properties(row[1])
        areas = props.get("therapeutic_areas")
        primary = str(areas[0]) if isinstance(areas, list) and areas else "unknown"
        area_by_dis[str(row[0])] = primary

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
            prompt = serializer.build_prompt(drug_id=drg_id, disease_id=dis_id, regime=regime)
            res = scorer.score_prompt(
                prompt=prompt,
                drug_name=serializer._name(drg_id),
                disease_name=serializer._name(dis_id),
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
    seen_pred: set[tuple[str, str]] = set()
    written = 0

    with raw_out.open("r", encoding="utf-8") as raw_fh, pred_out.open("w", encoding="utf-8") as pred_fh:
        for line in raw_fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            key = (str(obj["disease_id"]), str(obj["drug_id"]))
            if key not in target_set or key in seen_pred:
                continue
            seen_pred.add(key)
            pred_row = {
                "disease_id": key[0],
                "drug_id": key[1],
                "score": float(obj["score"]),
                "model_name": model_name,
                "split_id": split_id,
            }
            pred_fh.write(json.dumps(pred_row) + "\n")
            written += 1

    return {
        "regime": regime,
        "requested_pairs": len(pair_list),
        "newly_scored": newly_scored,
        "predictions_written": written,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run resume-safe M11 Qwen3-8B inference.")
    parser.add_argument("--train-nodes", type=Path, required=True)
    parser.add_argument("--train-edges", type=Path, required=True)
    parser.add_argument("--diseases", type=Path, default=None)
    parser.add_argument("--pool", type=Path, default=None)
    parser.add_argument("--sample-diseases", type=int, default=0, help="If >0, stratified sample N diseases.")
    parser.add_argument("--pairs-parquet", type=Path, default=None, help="Optional matched_pairs_v1.parquet")
    parser.add_argument("--regimes", nargs="+", choices=list(VALID_REGIMES), default=list(VALID_REGIMES))
    parser.add_argument("--model", type=str, default="qwen3-8b-hf")
    parser.add_argument("--num-ctx", type=int, default=2048)
    parser.add_argument("--no-drg-phe-contra", action="store_true", help="Exclude DRG-PHE CONTRAINDICATION in Signed.")
    parser.add_argument("--split-id", type=str, default="test_v1")
    parser.add_argument("--raw-dir", type=Path, default=Path("results/llm_raw"))
    parser.add_argument("--pred-dir", type=Path, default=Path("results/preds"))
    args = parser.parse_args()

    nodes_df = pl.read_parquet(args.train_nodes)
    edges_df = pl.read_parquet(args.train_edges)
    serializer = KGContextSerializer(
        nodes_df,
        edges_df,
        seed=42,
        include_drg_phe_contra=not args.no_drg_phe_contra,
    )
    scorer = QwenYesNoScorer(model=args.model, backend="ollama", num_ctx=args.num_ctx)

    pairs: list[tuple[str, str]] = []
    if args.pairs_parquet is not None:
        mp = pl.read_parquet(args.pairs_parquet)
        seen: set[tuple[str, str]] = set()
        for row in mp.iter_rows(named=True):
            dis_id = str(row["disease_id"])
            for col in ("benefit_drug_id", "harm_drug_id"):
                k = (dis_id, str(row[col]))
                if k not in seen:
                    seen.add(k)
                    pairs.append(k)
    elif args.diseases is not None and args.pool is not None:
        diseases = [x.strip() for x in args.diseases.read_text(encoding="utf-8").splitlines() if x.strip()]
        if args.sample_diseases > 0:
            diseases = sample_stratified_diseases(diseases, nodes_df, n_diseases=args.sample_diseases, seed=42)
        pool = [x.strip() for x in args.pool.read_text(encoding="utf-8").splitlines() if x.strip()]
        pairs = [(dis_id, drg_id) for dis_id in diseases for drg_id in pool]
    else:
        parser.error("Provide either --pairs-parquet or both --diseases and --pool.")

    summaries = []
    for reg in args.regimes:
        s = run_regime_inference(
            pairs=pairs,
            regime=reg,
            serializer=serializer,
            scorer=scorer,
            raw_out=args.raw_dir / f"{reg}.jsonl",
            pred_out=args.pred_dir / f"llm_{reg}.jsonl",
            split_id=args.split_id,
        )
        summaries.append(s)
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
