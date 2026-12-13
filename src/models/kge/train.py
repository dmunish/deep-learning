"""PyKEEN KGE training, polarity ablation, and scoring pipeline (System S3 / M8).

Trains `RotatE` or `ComplEx` (dim 200-256) on `data/train_subgraph/edges.parquet`
across seeds `[42, 43, 44]` under controlled polarity-ablation modes defined in
`project.md` Table 2.4a:
  - `blind` (optional): collapse `DRG-GEN` to `TARGETS` and `INDICATION`/`CONTRAINDICATION` to `ASSOCIATED`.
  - `undirected`: collapse `DRG-GEN` to `TARGETS`, keep `DRG-DIS` relations distinct.
  - `typed`: preserve full `DRG-GEN` and `DRG-DIS` relation types.
  - `harm_aware`: `typed` + train-drug `CONTRAINDICATION` pairs injected as hard negatives.

Isolated test drugs not present in `train_subgraph` are omitted (never scored `0`)
and counted in `results/kge_training_log.csv` per `docs/prediction_schema.md`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import numpy as np
import polars as pl

from src.config import add_config_arg, get_config, load_config
from src.data.io import add_data_dir_arg, resolve_data_paths, resolve_targets
from src.data.target_loader import assert_no_drg_dis_leakage
from src.eval.validate_predictions import validate_file, write_predictions_jsonl
from src.models.kge.log_utils import (
    build_kge_log_row,
    write_kge_loss_curves,
    write_kge_training_log,
)

AblationMode = Literal["blind", "undirected", "typed", "harm_aware"]
VALID_ABLATION_MODES: tuple[AblationMode, ...] = ("blind", "undirected", "typed", "harm_aware")


def target_relation_for_mode(mode: AblationMode) -> str:
    """Return the scored DRG-DIS relation string for `mode`."""
    if mode not in VALID_ABLATION_MODES:
        raise ValueError(f"Unsupported ablation mode {mode!r}; expected {VALID_ABLATION_MODES}.")
    return "DRG-DIS:ASSOCIATED" if mode == "blind" else "DRG-DIS:INDICATION"


def filter_drg_drg_edges(
    edges_df: pl.DataFrame,
    *,
    drop_drg_drg_relations: Sequence[str] | None = None,
    drop_all_drg_drg: bool = False,
) -> pl.DataFrame:
    """Optionally drop all or selected `DRG-DRG` edges per DEC-010."""
    if drop_all_drg_drg:
        return edges_df.filter(pl.col("label") != "DRG-DRG")
    if drop_drg_drg_relations:
        drop_set = {str(r) for r in drop_drg_drg_relations}
        return edges_df.filter(
            ~((pl.col("label") == "DRG-DRG") & pl.col("relation").cast(pl.String).is_in(list(drop_set)))
        )
    return edges_df


def build_pykeen_triples(
    edges_df: pl.DataFrame,
    mode: AblationMode = "typed",
    *,
    drop_drg_drg_relations: Sequence[str] | None = None,
    drop_all_drg_drg: bool = False,
) -> np.ndarray:
    """Convert `edges_df` into an `(N, 3)` string array following Table 2.4a ablation modes."""
    if mode not in VALID_ABLATION_MODES:
        raise ValueError(f"Unsupported ablation mode {mode!r}; expected {VALID_ABLATION_MODES}.")

    filtered = filter_drg_drg_edges(
        edges_df,
        drop_drg_drg_relations=drop_drg_drg_relations,
        drop_all_drg_drg=drop_all_drg_drg,
    )

    base_rel = pl.col("label").cast(pl.String) + pl.lit(":") + pl.col("relation").cast(pl.String)
    if mode == "blind":
        rel_expr = (
            pl.when(pl.col("label") == "DRG-GEN")
            .then(pl.lit("DRG-GEN:TARGETS"))
            .when(
                (pl.col("label") == "DRG-DIS")
                & pl.col("relation").cast(pl.String).is_in(["INDICATION", "CONTRAINDICATION"])
            )
            .then(pl.lit("DRG-DIS:ASSOCIATED"))
            .otherwise(base_rel)
        )
    elif mode == "undirected":
        rel_expr = (
            pl.when(pl.col("label") == "DRG-GEN")
            .then(pl.lit("DRG-GEN:TARGETS"))
            .otherwise(base_rel)
        )
    else:
        rel_expr = base_rel

    triples_df = filtered.select(
        [
            pl.col("from").cast(pl.String).alias("head"),
            rel_expr.alias("rel"),
            pl.col("to").cast(pl.String).alias("tail"),
        ]
    )
    return triples_df.to_numpy().astype(str)


def extract_contraindication_hard_negatives(
    edges_df: pl.DataFrame,
    target_relation: str = "DRG-DIS:INDICATION",
) -> list[tuple[str, str, str]]:
    """Extract train-only `CONTRAINDICATION` edges as hard negatives for `target_relation`."""
    con_df = edges_df.filter(
        (pl.col("label") == "DRG-DIS") & (pl.col("relation") == "CONTRAINDICATION")
    ).select(["from", "to"])
    return [(str(src), target_relation, str(dst)) for src, dst in con_df.iter_rows()]


def build_hard_negative_index(
    hard_negatives: Sequence[tuple[str, str, str]],
    entity_to_id: Mapping[str, int],
    relation_to_id: Mapping[str, int],
) -> dict[int, np.ndarray]:
    """Map relation ID -> unique `(N, 2)` `(head_id, tail_id)` array of hard negatives."""
    grouped: dict[int, set[tuple[int, int]]] = {}
    for head, rel, tail in hard_negatives:
        if head in entity_to_id and rel in relation_to_id and tail in entity_to_id:
            grouped.setdefault(relation_to_id[rel], set()).add((entity_to_id[head], entity_to_id[tail]))
    return {
        rel_id: np.array(sorted(pairs), dtype=np.int64)
        for rel_id, pairs in grouped.items()
        if pairs
    }


def inject_hard_negatives_into_batch(
    corrupted_batch: np.ndarray,
    positive_batch: np.ndarray,
    hard_pairs_by_rel: Mapping[int, np.ndarray],
    *,
    fraction: float = 0.5,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Replace `fraction` of corrupted negatives on matching relations with known hard negatives.

    `corrupted_batch` may be shape `(B, 3)` or `(B, k, 3)` (PyKEEN multi-negative shape);
    returns a modified copy with the exact same shape.
    """
    if not hard_pairs_by_rel or fraction <= 0.0:
        return corrupted_batch
    if rng is None:
        rng = np.random.default_rng(42)

    out = corrupted_batch.copy()
    is_3d = out.ndim == 3
    if not is_3d:
        out = out[:, np.newaxis, :]

    pos_rels = positive_batch[:, 1]
    n_neg = out.shape[1]
    for rel_id, hard_pairs in hard_pairs_by_rel.items():
        row_idx = np.where(pos_rels == rel_id)[0]
        if len(row_idx) == 0 or len(hard_pairs) == 0:
            continue
        for i in row_idx:
            # Replace up to `fraction` of negative slots for this positive triple.
            n_replace = max(1, int(round(n_neg * min(1.0, fraction))))
            neg_slots = rng.choice(n_neg, size=n_replace, replace=False) if n_replace < n_neg else np.arange(n_neg)
            chosen_idx = rng.integers(0, len(hard_pairs), size=len(neg_slots))
            chosen_pairs = hard_pairs[chosen_idx]
            out[i, neg_slots, 0] = chosen_pairs[:, 0]
            out[i, neg_slots, 1] = rel_id
            out[i, neg_slots, 2] = chosen_pairs[:, 1]

    return out if is_3d else out[:, 0, :]


def _make_harm_aware_sampler(
    training_factory: Any,
    hard_pairs_by_rel: Mapping[int, np.ndarray],
    fraction: float,
    seed: int,
) -> Any:
    """Construct a PyKEEN `BasicNegativeSampler` subclass injecting train contraindications."""
    import torch
    from pykeen.sampling import BasicNegativeSampler

    class HarmAwareNegativeSampler(BasicNegativeSampler):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self._hard_rng = np.random.default_rng(seed)

        def corrupt_batch(self, positive_batch: torch.Tensor) -> torch.Tensor:
            neg = super().corrupt_batch(positive_batch)
            if not hard_pairs_by_rel or fraction <= 0.0:
                return neg
            neg_np = neg.detach().cpu().numpy()
            pos_np = positive_batch.detach().cpu().numpy()
            mixed = inject_hard_negatives_into_batch(
                neg_np,
                pos_np,
                hard_pairs_by_rel,
                fraction=fraction,
                rng=self._hard_rng,
            )
            return torch.as_tensor(mixed, dtype=neg.dtype, device=neg.device)

    return HarmAwareNegativeSampler(
        mapped_triples=training_factory.mapped_triples,
        num_entities=training_factory.num_entities,
        num_relations=training_factory.num_relations,
    )


def _build_negative_sampler(
    ablation_mode: AblationMode,
    edges_df: pl.DataFrame,
    training: Any,
    scored_relation: str,
    hard_negative_fraction: float,
    seed: int,
) -> tuple[Any | None, int]:
    """Build a harm-aware negative sampler when `ablation_mode == 'harm_aware'`."""
    if ablation_mode != "harm_aware":
        return None, 0
    hard_neg_triples = extract_contraindication_hard_negatives(edges_df, target_relation=scored_relation)
    if not hard_neg_triples:
        return None, 0
    hard_idx = build_hard_negative_index(
        hard_neg_triples,
        training.entity_to_id,
        training.relation_to_id,
    )
    if not hard_idx:
        return None, len(hard_neg_triples)
    sampler = _make_harm_aware_sampler(training, hard_idx, fraction=hard_negative_fraction, seed=seed)
    return sampler, len(hard_neg_triples)


def _score_candidate_grid(
    model: Any,
    e2id: Mapping[str, int],
    rel_idx: int,
    covered_diseases: Sequence[str],
    covered_drugs: Sequence[str],
    *,
    model_tag: str,
    split_id: str,
    out_jsonl: Path,
) -> int:
    """Score `(covered_diseases x covered_drugs)` batches and write M3 JSONL rows."""
    import torch

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    if not covered_drugs or not covered_diseases:
        out_jsonl.write_text("", encoding="utf-8")
        return 0

    model.eval()
    device = next(model.parameters()).device
    drug_ids_tensor = torch.tensor([e2id[d] for d in covered_drugs], dtype=torch.long, device=device)

    def _iter_rows():
        with torch.no_grad():
            for dis_id in covered_diseases:
                dis_idx = e2id[dis_id]
                hrt_batch = torch.stack(
                    [
                        drug_ids_tensor,
                        torch.full_like(drug_ids_tensor, rel_idx),
                        torch.full_like(drug_ids_tensor, dis_idx),
                    ],
                    dim=1,
                )
                # PyKEEN `score_hrt` returns shape (batch, 1); flatten to 1D scalars.
                scores = model.score_hrt(hrt_batch).detach().cpu().numpy().reshape(-1).tolist()
                for drg_id, sc in zip(covered_drugs, scores):
                    yield {
                        "disease_id": dis_id,
                        "drug_id": drg_id,
                        "score": float(sc),
                        "model_name": model_tag,
                        "split_id": split_id,
                    }

    return write_predictions_jsonl(_iter_rows(), out_jsonl)


def train_and_score_seed(
    train_edges_path: Path,
    diseases: Sequence[str],
    candidate_drugs: Sequence[str],
    model_name: str = "RotatE",
    embedding_dim: int = 200,
    num_epochs: int = 100,
    batch_size: int = 2048,
    seed: int = 42,
    split_id: str = "test_v1",
    ablation_mode: AblationMode = "typed",
    target_relation: str | None = None,
    drop_drg_drg_relations: Sequence[str] | None = None,
    drop_all_drg_drg: bool = False,
    hard_negative_fraction: float = 0.5,
    ckpt_dir: Path = Path("data/ckpt/kge"),
    out_jsonl: Path | None = None,
    validate_output: bool = True,
    val_fraction: float | None = None,
    early_stop_frequency: int | None = None,
    early_stop_patience: int | None = None,
    early_stop_delta: float | None = None,
) -> dict[str, Any]:
    """Train one PyKEEN KGE seed on `train_subgraph` and export test-pool predictions."""
    edges_df = pl.read_parquet(train_edges_path)

    # Always assert zero DRG-DIS leakage for held-out candidate drugs before loading PyKEEN.
    drg_dis_rows = edges_df.filter(pl.col("label") == "DRG-DIS").select(["from", "to", "label"]).iter_rows(named=True)
    assert_no_drg_dis_leakage(drg_dis_rows, set(candidate_drugs))

    try:
        import torch
        from pykeen.pipeline import pipeline
        from pykeen.triples import TriplesFactory
    except ImportError as exc:
        raise RuntimeError("PyKEEN and PyTorch are required for M8 GPU training (`pip install torch pykeen`).") from exc

    kge_cfg = get_config().models.kge
    val_frac = val_fraction if val_fraction is not None else kge_cfg.val_fraction
    es_freq = early_stop_frequency if early_stop_frequency is not None else kge_cfg.early_stop_frequency
    es_patience = early_stop_patience if early_stop_patience is not None else kge_cfg.early_stop_patience
    es_delta = early_stop_delta if early_stop_delta is not None else kge_cfg.early_stop_delta
    scored_relation = target_relation or target_relation_for_mode(ablation_mode)
    if out_jsonl is None:
        out_jsonl = get_config().paths.preds_dir / f"kge_{ablation_mode}_seed{seed}.jsonl"

    triples = build_pykeen_triples(
        edges_df,
        mode=ablation_mode,
        drop_drg_drg_relations=drop_drg_drg_relations,
        drop_all_drg_drg=drop_all_drg_drg,
    )

    tf_full = TriplesFactory.from_labeled_triples(triples)
    training, validation = tf_full.split([1.0 - val_frac, val_frac], random_state=seed)
    negative_sampler, n_hard_negatives = _build_negative_sampler(
        ablation_mode, edges_df, training, scored_relation, hard_negative_fraction, seed
    )

    pipeline_kwargs: dict[str, Any] = {
        "training": training,
        "testing": validation,
        "validation": validation,
        "model": model_name,
        "model_kwargs": {"embedding_dim": embedding_dim},
        "training_kwargs": {"num_epochs": num_epochs, "batch_size": batch_size},
        "stopper": "early",
        "stopper_kwargs": {
            "frequency": es_freq,
            "patience": es_patience,
            "relative_delta": es_delta,
        },
        "random_seed": seed,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
    }
    if negative_sampler is not None:
        pipeline_kwargs["negative_sampler"] = negative_sampler

    result = pipeline(**pipeline_kwargs)

    seed_ckpt = ckpt_dir / f"{model_name.lower()}_{ablation_mode}_seed{seed}"
    seed_ckpt.mkdir(parents=True, exist_ok=True)
    result.save_to_directory(seed_ckpt)

    e2id = training.entity_to_id
    r2id = training.relation_to_id
    if scored_relation not in r2id:
        raise KeyError(f"Target relation {scored_relation!r} not found in training triples.")
    rel_idx = r2id[scored_relation]

    covered_drugs = [d for d in candidate_drugs if d in e2id]
    covered_diseases = [d for d in diseases if d in e2id]
    n_written = _score_candidate_grid(
        result.model,
        e2id,
        rel_idx,
        covered_diseases,
        covered_drugs,
        model_tag=f"kge_{ablation_mode}_s{seed}",
        split_id=split_id,
        out_jsonl=out_jsonl,
    )

    if validate_output and n_written > 0:
        errs, _ = validate_file(out_jsonl, candidate_pool=set(candidate_drugs), strict_pool=False)
        if errs:
            raise ValueError(f"Generated KGE file {out_jsonl} failed schema check: {errs[:5]}")

    raw_losses = getattr(result, "losses", None)
    losses_list = [float(x) for x in raw_losses] if raw_losses is not None else []

    return {
        "seed": seed,
        "ablation_mode": ablation_mode,
        "model": f"{model_name}_{ablation_mode}",
        "embedding_dim": embedding_dim,
        "epochs_run": len(losses_list),
        "losses": losses_list,
        "n_hard_negatives": n_hard_negatives,
        "covered_diseases": len(covered_diseases),
        "total_diseases": len(diseases),
        "covered_drugs": len(covered_drugs),
        "total_drugs": len(candidate_drugs),
        "rows_written": n_written,
        "out_jsonl": str(out_jsonl),
    }


def main(argv: Sequence[str] | None = None) -> int:
    cfg = get_config()
    kge_cfg = cfg.models.kge
    parser = argparse.ArgumentParser(description="Train PyKEEN KGE polarity ablation model (M8 / S3).")
    add_config_arg(parser)
    add_data_dir_arg(parser)
    parser.add_argument("--train-edges", type=Path, default=None)
    parser.add_argument("--diseases", type=Path, default=None)
    parser.add_argument("--pool", type=Path, default=None)
    parser.add_argument("--sets", type=Path, default=None, help="Optional harm_benefit_sets.parquet")
    parser.add_argument("--splits", type=Path, default=None, help="Optional splits_v1.parquet")
    parser.add_argument("--split-name", choices=["train", "cal", "test"], default=None)
    parser.add_argument("--model", choices=["RotatE", "ComplEx"], default=None)
    parser.add_argument("--ablation-mode", choices=list(VALID_ABLATION_MODES), default=None)
    parser.add_argument("--drop-all-drg-drg", action="store_true")
    parser.add_argument("--drop-drg-drg-relations", nargs="+", default=None)
    parser.add_argument("--hard-neg-fraction", type=float, default=None)
    parser.add_argument("--dim", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--split-id", type=str, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--out-log", type=Path, default=None)
    parser.add_argument("--out-curves", type=Path, default=None)
    args = parser.parse_args(argv)

    app_cfg = load_config(args.config) if args.config else cfg
    kc = app_cfg.models.kge
    pc = app_cfg.paths
    model_name = args.model or kc.model
    ablation_mode = args.ablation_mode or kc.ablation_mode
    hard_neg_fraction = args.hard_neg_fraction if args.hard_neg_fraction is not None else kc.hard_negative_fraction
    dim = args.dim if args.dim is not None else kc.embedding_dim
    epochs = args.epochs if args.epochs is not None else kc.num_epochs
    batch_size = args.batch_size if args.batch_size is not None else kc.batch_size
    seeds = args.seeds if args.seeds is not None else list(kc.seeds)
    split_id = args.split_id or kc.split_id
    split_name = args.split_name or app_cfg.eval.split
    out_dir = args.out_dir or pc.preds_dir
    out_log = args.out_log or (pc.results_dir / "kge_training_log.csv")
    out_curves = args.out_curves or (pc.results_dir / "kge_loss_curves.json")

    paths = resolve_data_paths(args.data_dir, config=app_cfg)
    train_edges_path = args.train_edges or paths.train_edges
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

    log_rows = []
    losses_by_seed: dict[int, list[float]] = {}
    for seed in seeds:
        res = train_and_score_seed(
            train_edges_path=train_edges_path,
            diseases=diseases,
            candidate_drugs=pool,
            model_name=model_name,
            embedding_dim=dim,
            num_epochs=epochs,
            batch_size=batch_size,
            seed=seed,
            split_id=split_id,
            ablation_mode=ablation_mode,  # type: ignore[arg-type]
            drop_drg_drg_relations=args.drop_drg_drg_relations,
            drop_all_drg_drg=args.drop_all_drg_drg,
            hard_negative_fraction=hard_neg_fraction,
            ckpt_dir=pc.kge_ckpt_dir,
            out_jsonl=out_dir / f"kge_{ablation_mode}_seed{seed}.jsonl",
            val_fraction=kc.val_fraction,
            early_stop_frequency=kc.early_stop_frequency,
            early_stop_patience=kc.early_stop_patience,
            early_stop_delta=kc.early_stop_delta,
        )
        losses_by_seed[seed] = res.pop("losses", [])
        log_rows.append(build_kge_log_row(res, losses=losses_by_seed[seed]))

    write_kge_training_log(log_rows, out_csv=out_log)
    write_kge_loss_curves(losses_by_seed, out_json=out_curves)
    print(json.dumps(log_rows, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
