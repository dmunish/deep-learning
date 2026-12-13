"""Unit tests for M8 KGE polarity ablation modes, hard negatives, and leakage guards."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import polars as pl
import pytest

from src.models.kge.train import (
    build_hard_negative_index,
    build_pykeen_triples,
    extract_contraindication_hard_negatives,
    inject_hard_negatives_into_batch,
    target_relation_for_mode,
    train_and_score_seed,
)


def _sample_edges() -> pl.DataFrame:
    return pl.DataFrame(
        [
            {"from": "DRG1", "to": "DIS1", "label": "DRG-DIS", "relation": "INDICATION"},
            {"from": "DRG2", "to": "DIS1", "label": "DRG-DIS", "relation": "CONTRAINDICATION"},
            {"from": "DRG1", "to": "GEN1", "label": "DRG-GEN", "relation": "AGONIST"},
            {"from": "DRG2", "to": "GEN1", "label": "DRG-GEN", "relation": "ANTAGONIST"},
            {"from": "DRG1", "to": "DRG2", "label": "DRG-DRG", "relation": "SYNERGISTIC_INTERACTION"},
            {"from": "DRG1", "to": "DRG3", "label": "DRG-DRG", "relation": "SIMILAR_INDICATION"},
        ]
    )


def test_ablation_modes_produce_exact_table_2_4a_vocabularies() -> None:
    edges = _sample_edges()

    blind = build_pykeen_triples(edges, mode="blind")
    assert set(blind[:, 1].tolist()) == {
        "DRG-DIS:ASSOCIATED",
        "DRG-GEN:TARGETS",
        "DRG-DRG:SYNERGISTIC_INTERACTION",
        "DRG-DRG:SIMILAR_INDICATION",
    }
    assert target_relation_for_mode("blind") == "DRG-DIS:ASSOCIATED"

    undir = build_pykeen_triples(edges, mode="undirected")
    assert set(undir[:, 1].tolist()) == {
        "DRG-DIS:INDICATION",
        "DRG-DIS:CONTRAINDICATION",
        "DRG-GEN:TARGETS",
        "DRG-DRG:SYNERGISTIC_INTERACTION",
        "DRG-DRG:SIMILAR_INDICATION",
    }
    assert target_relation_for_mode("undirected") == "DRG-DIS:INDICATION"

    typed = build_pykeen_triples(edges, mode="typed")
    assert set(typed[:, 1].tolist()) == {
        "DRG-DIS:INDICATION",
        "DRG-DIS:CONTRAINDICATION",
        "DRG-GEN:AGONIST",
        "DRG-GEN:ANTAGONIST",
        "DRG-DRG:SYNERGISTIC_INTERACTION",
        "DRG-DRG:SIMILAR_INDICATION",
    }

    harm_aware = build_pykeen_triples(edges, mode="harm_aware")
    assert np.array_equal(harm_aware, typed)


def test_drg_drg_filtering_options() -> None:
    edges = _sample_edges()

    filtered = build_pykeen_triples(edges, mode="typed", drop_drg_drg_relations=["SIMILAR_INDICATION"])
    assert "DRG-DRG:SIMILAR_INDICATION" not in set(filtered[:, 1].tolist())
    assert "DRG-DRG:SYNERGISTIC_INTERACTION" in set(filtered[:, 1].tolist())

    no_drg_drg = build_pykeen_triples(edges, mode="typed", drop_all_drg_drg=True)
    assert all(not r.startswith("DRG-DRG:") for r in no_drg_drg[:, 1].tolist())


def test_harm_aware_hard_negative_extraction_and_batch_injection() -> None:
    edges = _sample_edges()
    hard_triples = extract_contraindication_hard_negatives(edges)
    assert hard_triples == [("DRG2", "DRG-DIS:INDICATION", "DIS1")]

    e2id = {"DRG1": 0, "DRG2": 1, "DIS1": 2}
    r2id = {"DRG-DIS:INDICATION": 10, "DRG-GEN:AGONIST": 11}
    hard_idx = build_hard_negative_index(hard_triples, e2id, r2id)
    assert 10 in hard_idx
    assert hard_idx[10].tolist() == [[1, 2]]

    # Simulate PyKEEN (B=2, k=2, 3) negative batch: row 0 is INDICATION, row 1 is AGONIST.
    pos = np.array([[0, 10, 2], [0, 11, 0]], dtype=np.int64)
    corrupted = np.full((2, 2, 3), 99, dtype=np.int64)
    mixed = inject_hard_negatives_into_batch(
        corrupted,
        pos,
        hard_idx,
        fraction=0.5,
        rng=np.random.default_rng(42),
    )
    # Row 0 (INDICATION) must receive at least one (1, 10, 2) hard negative; row 1 stays untouched.
    assert any(tuple(slot) == (1, 10, 2) for slot in mixed[0].tolist())
    assert mixed[1].tolist() == [[99, 99, 99], [99, 99, 99]]


def test_train_and_score_seed_blocks_held_out_drg_dis_leakage(tmp_path: Path) -> None:
    leaky_edges = pl.DataFrame(
        [
            {"from": "DRG_TEST", "to": "DIS1", "label": "DRG-DIS", "relation": "INDICATION"},
            {"from": "DRG_TRAIN", "to": "GEN1", "label": "DRG-GEN", "relation": "AGONIST"},
        ]
    )
    pq_path = tmp_path / "leaky.parquet"
    leaky_edges.write_parquet(pq_path)

    with pytest.raises(ValueError, match="DRG-DIS leakage detected"):
        train_and_score_seed(
            train_edges_path=pq_path,
            diseases=["DIS1"],
            candidate_drugs=["DRG_TEST"],
            ablation_mode="typed",
        )


def test_pykeen_cpu_smoke_if_installed(tmp_path: Path) -> None:
    pytest.importorskip("pykeen")
    pytest.importorskip("torch")
    import math
    from src.eval.validate_predictions import validate_file

    edges = pl.DataFrame(
        [
            {"from": "DRG_TR1", "to": "DIS1", "label": "DRG-DIS", "relation": "INDICATION"},
            {"from": "DRG_TR3", "to": "DIS1", "label": "DRG-DIS", "relation": "INDICATION"},
            {"from": "DRG_TR1", "to": "DIS2", "label": "DRG-DIS", "relation": "INDICATION"},
            {"from": "DRG_TR2", "to": "DIS1", "label": "DRG-DIS", "relation": "CONTRAINDICATION"},
            {"from": "DRG_TR2", "to": "DIS2", "label": "DRG-DIS", "relation": "CONTRAINDICATION"},
            {"from": "DRG_TR1", "to": "GEN1", "label": "DRG-GEN", "relation": "AGONIST"},
            {"from": "DRG_TR3", "to": "GEN1", "label": "DRG-GEN", "relation": "AGONIST"},
            {"from": "DRG_TR2", "to": "GEN1", "label": "DRG-GEN", "relation": "ANTAGONIST"},
            {"from": "DRG_TEST", "to": "GEN1", "label": "DRG-GEN", "relation": "AGONIST"},
            {"from": "DIS1", "to": "GEN1", "label": "DIS-GEN", "relation": "ASSOCIATED_WITH"},
            {"from": "DIS2", "to": "GEN1", "label": "DIS-GEN", "relation": "ASSOCIATED_WITH"},
        ]
    )
    pq_path = tmp_path / "train.parquet"
    edges.write_parquet(pq_path)

    out_jsonl = tmp_path / "kge_harm_aware_seed42.jsonl"
    res = train_and_score_seed(
        train_edges_path=pq_path,
        diseases=["DIS1", "DIS2"],
        candidate_drugs=["DRG_TEST", "DRG_ISOLATED"],
        model_name="RotatE",
        embedding_dim=8,
        num_epochs=2,
        batch_size=4,
        seed=42,
        split_id="test_toy",
        ablation_mode="harm_aware",
        ckpt_dir=tmp_path / "ckpt",
        out_jsonl=out_jsonl,
    )
    assert res["covered_drugs"] == 1
    assert res["rows_written"] == 2
    assert res["epochs_run"] == 2
    assert len(res["losses"]) == 2 and all(math.isfinite(x) for x in res["losses"])
    errs, _ = validate_file(out_jsonl, candidate_pool={"DRG_TEST", "DRG_ISOLATED"}, strict_pool=False)
    assert errs == []

    # Verify `blind` mode with ComplEx also trains and scores DRG-DIS:ASSOCIATED cleanly.
    blind_jsonl = tmp_path / "kge_blind_seed42.jsonl"
    res_blind = train_and_score_seed(
        train_edges_path=pq_path,
        diseases=["DIS1"],
        candidate_drugs=["DRG_TEST"],
        model_name="ComplEx",
        embedding_dim=8,
        num_epochs=2,
        batch_size=4,
        seed=42,
        split_id="test_toy",
        ablation_mode="blind",
        ckpt_dir=tmp_path / "ckpt",
        out_jsonl=blind_jsonl,
    )
    assert res_blind["rows_written"] == 1
    errs_b, _ = validate_file(blind_jsonl)
    assert errs_b == []
