"""PyKEEN KGE training and scoring pipeline (System S3 / M8).

Trains `RotatE` or `ComplEx` (dim 200-256) on `data/train_subgraph/edges.parquet`
across seeds `[42, 43, 44]` and exports M3-compliant JSONL predictions for
`(drug_id, "DRG-DIS:INDICATION", disease_id)`.

Isolated test drugs not present in `train_subgraph` are omitted (never scored `0`)
and counted in coverage logs per `docs/prediction_schema.md`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import polars as pl


def build_pykeen_triples(edges_df: pl.DataFrame) -> np.ndarray:
    """Convert a subgraph `edges` DataFrame into an `(N, 3)` string array of `(head, rel, tail)`.

    Keeps relation types distinct by forming `f"{label}:{relation}"` so e.g.
    `DRG-DIS:INDICATION`, `DRG-DIS:CONTRAINDICATION`, `DRG-GEN:ANTAGONIST`, and
    `DRG-GEN:AGONIST` receive separate relation embeddings.
    """
    triples_df = edges_df.select(
        [
            pl.col("from").cast(pl.String).alias("head"),
            (pl.col("label").cast(pl.String) + pl.lit(":") + pl.col("relation").cast(pl.String)).alias("rel"),
            pl.col("to").cast(pl.String).alias("tail"),
        ]
    )
    return triples_df.to_numpy().astype(str)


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
    target_relation: str = "DRG-DIS:INDICATION",
    ckpt_dir: Path = Path("data/ckpt/kge"),
    out_jsonl: Path = Path("results/preds/kge_seed42.jsonl"),
) -> dict[str, object]:
    """Train one PyKEEN KGE seed on `train_subgraph` and export test-pool predictions."""
    try:
        import torch
        from pykeen.pipeline import pipeline
        from pykeen.triples import TriplesFactory
    except ImportError as exc:
        raise RuntimeError("PyKEEN and PyTorch are required for M8 GPU training (`pip install torch pykeen`).") from exc

    edges_df = pl.read_parquet(train_edges_path)
    triples = build_pykeen_triples(edges_df)

    tf_full = TriplesFactory.from_labeled_triples(triples)
    training, validation = tf_full.split([0.95, 0.05], random_state=seed)

    result = pipeline(
        training=training,
        testing=validation,
        validation=validation,
        model=model_name,
        model_kwargs={"embedding_dim": embedding_dim},
        training_kwargs={"num_epochs": num_epochs, "batch_size": batch_size},
        stopper="early",
        stopper_kwargs={"frequency": 10, "patience": 3, "relative_delta": 0.002},
        random_seed=seed,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )

    seed_ckpt = ckpt_dir / f"{model_name.lower()}_seed{seed}"
    seed_ckpt.mkdir(parents=True, exist_ok=True)
    result.save_to_directory(seed_ckpt)

    e2id = training.entity_to_id
    r2id = training.relation_to_id
    if target_relation not in r2id:
        raise KeyError(f"Target relation {target_relation!r} not found in training triples.")
    rel_idx = r2id[target_relation]

    covered_drugs = [d for d in candidate_drugs if d in e2id]
    covered_diseases = [d for d in diseases if d in e2id]

    model = result.model
    model.eval()
    device = next(model.parameters()).device

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    n_written = 0
    model_tag = f"pykeen_{model_name.lower()}_s{seed}"
    drug_ids_tensor = torch.tensor([e2id[d] for d in covered_drugs], dtype=torch.long, device=device)

    with torch.no_grad(), out_jsonl.open("w", encoding="utf-8") as fh:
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
            scores = model.score_hrt(hrt_batch).detach().cpu().numpy().tolist()
            for drg_id, sc in zip(covered_drugs, scores):
                row = {
                    "disease_id": dis_id,
                    "drug_id": drg_id,
                    "score": float(sc),
                    "model_name": model_tag,
                    "split_id": split_id,
                }
                fh.write(json.dumps(row) + "\n")
                n_written += 1

    return {
        "seed": seed,
        "model": model_name,
        "embedding_dim": embedding_dim,
        "covered_diseases": len(covered_diseases),
        "total_diseases": len(diseases),
        "covered_drugs": len(covered_drugs),
        "total_drugs": len(candidate_drugs),
        "rows_written": n_written,
        "out_jsonl": str(out_jsonl),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PyKEEN KGE model (M8 / S3).")
    parser.add_argument("--train-edges", type=Path, required=True)
    parser.add_argument("--diseases", type=Path, required=True)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--model", choices=["RotatE", "ComplEx"], default="RotatE")
    parser.add_argument("--dim", type=int, default=200)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--split-id", type=str, default="test_v1")
    parser.add_argument("--out-dir", type=Path, default=Path("results/preds"))
    args = parser.parse_args()

    diseases = [x.strip() for x in args.diseases.read_text(encoding="utf-8").splitlines() if x.strip()]
    pool = [x.strip() for x in args.pool.read_text(encoding="utf-8").splitlines() if x.strip()]

    logs = []
    for seed in args.seeds:
        log = train_and_score_seed(
            train_edges_path=args.train_edges,
            diseases=diseases,
            candidate_drugs=pool,
            model_name=args.model,
            embedding_dim=args.dim,
            num_epochs=args.epochs,
            batch_size=args.batch_size,
            seed=seed,
            split_id=args.split_id,
            out_jsonl=args.out_dir / f"kge_seed{seed}.jsonl",
        )
        logs.append(log)
    print(json.dumps(logs, indent=2))


if __name__ == "__main__":
    main()
