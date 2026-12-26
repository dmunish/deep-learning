"""Training graph for one split of the benchmark (M2.1).

Only ``train``-partition drug-disease labels enter training; held-out drugs keep their background
(drug-gene, drug-phenotype) edges so they can be embedded (cold-start = no *label* edges).
Drug-drug edges are excluded by default in every split (``include_ddi_warm`` is the sole,
warm-split-only ablation switch from the plan).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
import polars as pl

from polarity.core import arms
from polarity.core.schemas import HEADLINE_HARM_TIERS

REL_IND = "INDICATION"
REL_CONTRA = "CONTRAINDICATION"
DEFAULT_CONTRA_TIERS: tuple[str, ...] = arms.train_contra_tiers()  # config/training.yaml, decision Q1


@dataclass
class GraphData:
    split_name: str
    entity2id: dict[str, int]
    relation2id: dict[str, int]
    bg: np.ndarray  # (N, 3) background triples
    ind: np.ndarray  # (M, 3) train indications
    contra: np.ndarray  # (K, 3) train contraindications
    drug_ids: np.ndarray  # entity ids of drugs
    disease_ids: np.ndarray  # entity ids of diseases
    degree: np.ndarray  # train-graph degree per entity
    scorable_drugs: set[str]  # drugs with >= 1 train-graph edge (others are omitted, not scored 0)
    labels: pl.DataFrame
    matched: pl.DataFrame
    id2entity: list[str] = field(default_factory=list)

    @property
    def n_entities(self) -> int:
        return len(self.entity2id)

    @property
    def n_relations(self) -> int:
        return len(self.relation2id)

    @property
    def rel_ind(self) -> int:
        return self.relation2id[REL_IND]

    @property
    def rel_contra(self) -> int:
        return self.relation2id[REL_CONTRA]


def load_graph(
    bench_dir: Path | str,
    split_name: str,
    *,
    include_ddi_warm: bool = False,
    contra_tiers: Sequence[str] = DEFAULT_CONTRA_TIERS,
) -> GraphData:
    bench = Path(bench_dir)
    if include_ddi_warm and split_name != "warm":
        raise ValueError("include_ddi_warm is only allowed for the warm split (plan M2 edge policy)")
    nodes = pl.read_parquet(bench / "nodes.parquet")
    triples = pl.read_parquet(bench / "triples.parquet").filter(~pl.col("is_inverse"))
    if not include_ddi_warm:
        triples = triples.filter(~pl.col("is_drug_drug"))
    labels = pl.read_parquet(bench / "labels_safety.parquet")
    matched = pl.read_parquet(bench / "matched_pairs.parquet")
    col = f"split_{split_name}"

    entities = sorted(nodes["node_id"].to_list())
    entity2id = {e: i for i, e in enumerate(entities)}
    relations = sorted(set(triples["relation"].to_list()) | {REL_IND, REL_CONTRA})
    relation2id = {r: i for i, r in enumerate(relations)}

    def enc(df: pl.DataFrame, h: str, r: str | None, t: str, fixed_rel: int | None = None) -> np.ndarray:
        if df.height == 0:
            return np.zeros((0, 3), dtype=np.int64)
        hs = np.array([entity2id[x] for x in df[h].to_list()], dtype=np.int64)
        ts = np.array([entity2id[x] for x in df[t].to_list()], dtype=np.int64)
        rs = (np.full(len(hs), fixed_rel, dtype=np.int64) if fixed_rel is not None
              else np.array([relation2id[x] for x in df[r].to_list()], dtype=np.int64))
        return np.stack([hs, rs, ts], axis=1)

    known = set(entity2id)
    triples = triples.filter(pl.col("head_id").is_in(known) & pl.col("tail_id").is_in(known))
    bg = enc(triples, "head_id", "relation", "tail_id")
    train = labels.filter(pl.col(col) == "train")
    ind = enc(train.filter(pl.col("tier") == "indication"), "drug_id", None, "disease_id", relation2id[REL_IND])
    contra = enc(train.filter(pl.col("tier").is_in(list(contra_tiers))), "drug_id", None, "disease_id",
                 relation2id[REL_CONTRA])

    deg = np.zeros(len(entities), dtype=np.int64)
    for arr in (bg, ind, contra):
        if len(arr):
            np.add.at(deg, arr[:, 0], 1)
            np.add.at(deg, arr[:, 2], 1)
    node_type = dict(nodes.select("node_id", "node_type").iter_rows())
    drug_ids = np.array([i for e, i in entity2id.items() if node_type.get(e) == "DRG"], dtype=np.int64)
    disease_ids = np.array([i for e, i in entity2id.items() if node_type.get(e) == "DIS"], dtype=np.int64)
    scorable = {entities[i] for i in drug_ids if deg[i] > 0}
    return GraphData(split_name, entity2id, relation2id, bg, ind, contra, drug_ids, disease_ids, deg,
                     scorable, labels, matched, entities)


def headline_harm_tiers() -> frozenset[str]:
    return HEADLINE_HARM_TIERS
