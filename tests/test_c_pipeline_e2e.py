"""End-to-end CPU integration tests for Person C's Stage 2 -> Stage 3 CLIs."""

from __future__ import annotations

import contextlib
import csv
import json
import pickle
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from src.data.build_sets import build_sets
from src.data.inventory_drg_drg import main as inventory_main
from src.data.target_loader import main as target_loader_main
from src.eval.validate_predictions import validate_file
from src.models.baselines import main as baselines_main
from src.models.kge.train import main as kge_main
from src.models.txgnn.infer import main as txgnn_infer_main
from src.models.txgnn.sample_id_map import EXPECTED_COLUMNS


def _build_synthetic_stage2_artifacts(tmp_path: Path) -> dict[str, Path]:
    nodes = pl.DataFrame(
        [
            {"id": "DIS1", "label": "DIS", "properties": json.dumps({"name": "Parkinson disease"})},
            {"id": "DIS2", "label": "DIS", "properties": json.dumps({"name": "Asthma"})},
            {"id": "DRG_TR_B", "label": "DRG", "properties": json.dumps({"name": "Levodopa"})},
            {"id": "DRG_TR_H", "label": "DRG", "properties": json.dumps({"name": "Haloperidol"})},
            {"id": "DRG_TE_B", "label": "DRG", "properties": json.dumps({"name": "Pramipexole"})},
            {"id": "DRG_TE_H", "label": "DRG", "properties": json.dumps({"name": "Metoclopramide"})},
            {"id": "GEN1", "label": "GEN", "properties": json.dumps({"name": "DRD2"})},
            {"id": "GEN2", "label": "GEN", "properties": json.dumps({"name": "ADRB2"})},
        ]
    )
    all_edges = pl.DataFrame(
        [
            # Train drug DRG-DIS edges (stay in train_subgraph)
            {"from": "DRG_TR_B", "to": "DIS1", "label": "DRG-DIS", "relation": "INDICATION", "properties": json.dumps({"highest_clinical_trial_phase": 4.0})},
            {"from": "DRG_TR_H", "to": "DIS1", "label": "DRG-DIS", "relation": "CONTRAINDICATION", "properties": json.dumps({})},
            {"from": "DRG_TR_B", "to": "DIS2", "label": "DRG-DIS", "relation": "INDICATION", "properties": json.dumps({"highest_clinical_trial_phase": 3.0})},
            {"from": "DRG_TR_H", "to": "DIS2", "label": "DRG-DIS", "relation": "CONTRAINDICATION", "properties": json.dumps({})},
            # Test drug DRG-DIS edges (present in full subgraph for M4b sets, stripped from train_subgraph)
            {"from": "DRG_TE_B", "to": "DIS1", "label": "DRG-DIS", "relation": "INDICATION", "properties": json.dumps({"highest_clinical_trial_phase": 4.0})},
            {"from": "DRG_TE_H", "to": "DIS1", "label": "DRG-DIS", "relation": "CONTRAINDICATION", "properties": json.dumps({})},
            {"from": "DRG_TE_B", "to": "DIS2", "label": "DRG-DIS", "relation": "INDICATION", "properties": json.dumps({"highest_clinical_trial_phase": 3.0})},
            {"from": "DRG_TE_H", "to": "DIS2", "label": "DRG-DIS", "relation": "CONTRAINDICATION", "properties": json.dumps({})},
            # Non-DRG-DIS mechanistic edges (preserved in train_subgraph)
            {"from": "DRG_TR_B", "to": "GEN1", "label": "DRG-GEN", "relation": "AGONIST", "properties": json.dumps({})},
            {"from": "DRG_TR_H", "to": "GEN1", "label": "DRG-GEN", "relation": "ANTAGONIST", "properties": json.dumps({})},
            {"from": "DRG_TE_B", "to": "GEN1", "label": "DRG-GEN", "relation": "AGONIST", "properties": json.dumps({})},
            {"from": "DRG_TE_H", "to": "GEN1", "label": "DRG-GEN", "relation": "ANTAGONIST", "properties": json.dumps({})},
            {"from": "DIS1", "to": "GEN1", "label": "DIS-GEN", "relation": "ASSOCIATED_WITH", "properties": json.dumps({"evidence_score": 0.9})},
            {"from": "DIS2", "to": "GEN2", "label": "DIS-GEN", "relation": "ASSOCIATED_WITH", "properties": json.dumps({"evidence_score": 0.8})},
            {"from": "GEN1", "to": "GEN2", "label": "GEN-GEN", "relation": "INTERACTS", "properties": json.dumps({})},
            {"from": "DRG_TR_B", "to": "DRG_TE_B", "label": "DRG-DRG", "relation": "SYNERGISTIC_INTERACTION", "properties": json.dumps({"sources": ["DrugBank"]})},
        ]
    )

    sets_df, _ = build_sets(nodes, all_edges, min_shared_targets=1)
    splits_df = pl.DataFrame(
        [
            {"drug_id": "DRG_TR_B", "split": "train"},
            {"drug_id": "DRG_TR_H", "split": "train"},
            {"drug_id": "DRG_TE_B", "split": "test"},
            {"drug_id": "DRG_TE_H", "split": "test"},
        ]
    )
    train_edges = all_edges.filter(
        ~((pl.col("label") == "DRG-DIS") & pl.col("from").is_in(["DRG_TE_B", "DRG_TE_H"]))
    )

    paths = {
        "train_edges": tmp_path / "train_edges.parquet",
        "sets": tmp_path / "harm_benefit_sets.parquet",
        "splits": tmp_path / "splits_v1.parquet",
    }
    train_edges.write_parquet(paths["train_edges"])
    sets_df.write_parquet(paths["sets"])
    splits_df.write_parquet(paths["splits"])
    return paths


def test_e2e_target_loader_baselines_inventory_and_txgnn_clis(tmp_path: Path, monkeypatch) -> None:
    paths = _build_synthetic_stage2_artifacts(tmp_path)

    # 1. target_loader CLI with leakage check
    dis_txt = tmp_path / "test_diseases.txt"
    pool_txt = tmp_path / "test_pool.txt"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "target_loader",
            "--sets",
            str(paths["sets"]),
            "--splits",
            str(paths["splits"]),
            "--split",
            "test",
            "--out-diseases",
            str(dis_txt),
            "--out-pool",
            str(pool_txt),
            "--check-train-edges",
            str(paths["train_edges"]),
        ],
    )
    target_loader_main()
    assert dis_txt.read_text(encoding="utf-8").splitlines() == ["DIS1", "DIS2"]
    assert pool_txt.read_text(encoding="utf-8").splitlines() == ["DRG_TE_B", "DRG_TE_H"]

    # 2. baselines CLI -> JSONLs + baselines.csv
    preds_dir = tmp_path / "preds"
    baselines_csv = tmp_path / "baselines.csv"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "baselines",
            "--train-edges",
            str(paths["train_edges"]),
            "--sets",
            str(paths["sets"]),
            "--splits",
            str(paths["splits"]),
            "--out-dir",
            str(preds_dir),
            "--out-csv",
            str(baselines_csv),
            "--split-id",
            "test_e2e",
        ],
    )
    baselines_main()
    assert baselines_csv.exists()
    for fname in ("degree.jsonl", "proximity.jsonl", "pathcount.jsonl"):
        errs, summary = validate_file(preds_dir / fname, candidate_pool={"DRG_TE_B", "DRG_TE_H"}, strict_pool=True)
        assert errs == []
        assert summary["rows"] == 4

    # 3. DEC-010 DRG-DRG inventory CLI
    inv_json = tmp_path / "drg_drg_inventory.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "inventory_drg_drg",
            "--edges",
            str(paths["train_edges"]),
            "--splits",
            str(paths["splits"]),
            "--out-json",
            str(inv_json),
        ],
    )
    inventory_main()
    inv_data = json.loads(inv_json.read_text(encoding="utf-8"))
    assert inv_data["total_drg_drg_edges"] == 1
    assert inv_data["relations"]["SYNERGISTIC_INTERACTION"]["split_bridges"] == {"heldout-train": 1}

    # 4. TxGNN infer CLI with Parquet inputs + coverage JSON
    id_map_csv = tmp_path / "id_map.csv"
    with id_map_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(EXPECTED_COLUMNS))
        w.writeheader()
        w.writerow({"entity_type": "disease", "optimuskg_id": "DIS1", "optimuskg_name": "PD", "primekg_id": "1.0", "primekg_name": "PD", "match_type": "exact_id"})
        w.writerow({"entity_type": "drug", "optimuskg_id": "DRG_TE_B", "optimuskg_name": "Pramipexole", "primekg_id": "DB1", "primekg_name": "Pramipexole", "match_type": "exact_id"})

    pkl_path = tmp_path / "eval.pkl"
    pkl_path.write_bytes(pickle.dumps({"prediction": {"1.0": {"DB1": 3.25}}}))
    tx_jsonl = preds_dir / "txgnn.jsonl"
    tx_cov = tmp_path / "tx_cov.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "infer",
            "--eval-pkl",
            str(pkl_path),
            "--id-map",
            str(id_map_csv),
            "--sets",
            str(paths["sets"]),
            "--splits",
            str(paths["splits"]),
            "--out-jsonl",
            str(tx_jsonl),
            "--out-coverage",
            str(tx_cov),
            "--split-id",
            "test_e2e",
        ],
    )
    txgnn_infer_main()
    cov = json.loads(tx_cov.read_text(encoding="utf-8"))
    assert cov["rows_written"] == 1
    assert cov["eligible_test_diseases_coverage_pct"] == 50.0


def test_kge_cli_e2e_with_lightweight_pykeen_stub(tmp_path: Path, monkeypatch) -> None:
    """Test `kge/train.py` CLI end-to-end across harm_aware & blind modes without GPU/PyKEEN."""
    paths = _build_synthetic_stage2_artifacts(tmp_path)

    # Lightweight stub modules for torch & pykeen so CLI, sampler construction, scoring, and CSV logs run on CPU.
    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = np.asarray(arr)
            self.dtype = self._arr.dtype
            self.device = "cpu"

        def detach(self) -> "_FakeTensor":
            return self

        def cpu(self) -> "_FakeTensor":
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

    fake_torch = types.ModuleType("torch")
    fake_torch.long = np.int64
    fake_torch.Tensor = _FakeTensor
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    fake_torch.no_grad = contextlib.nullcontext
    fake_torch.tensor = lambda data, dtype=None, device=None: _FakeTensor(np.array(data, dtype=dtype or np.int64))
    fake_torch.full_like = lambda t, fill: _FakeTensor(np.full_like(t._arr, fill))
    fake_torch.stack = lambda tensors, dim=1: _FakeTensor(np.stack([t._arr for t in tensors], axis=dim))
    fake_torch.as_tensor = lambda arr, dtype=None, device=None: _FakeTensor(np.asarray(arr, dtype=dtype))

    class _FakeFactory:
        def __init__(self, triples: np.ndarray) -> None:
            entities = sorted(set(triples[:, 0].tolist()) | set(triples[:, 2].tolist()))
            rels = sorted(set(triples[:, 1].tolist()))
            self.entity_to_id = {e: i for i, e in enumerate(entities)}
            self.relation_to_id = {r: i for i, r in enumerate(rels)}
            self.num_entities = len(entities)
            self.num_relations = len(rels)
            self.mapped_triples = np.array(
                [[self.entity_to_id[h], self.relation_to_id[r], self.entity_to_id[t]] for h, r, t in triples],
                dtype=np.int64,
            )

        @classmethod
        def from_labeled_triples(cls, triples: np.ndarray) -> "_FakeFactory":
            return cls(triples)

        def split(self, ratios: list[float], random_state: int = 42) -> tuple["_FakeFactory", "_FakeFactory"]:
            return self, self

    class _FakeBasicNegSampler:
        def __init__(self, mapped_triples: Any = None, **kwargs: Any) -> None:
            self.mapped_triples = mapped_triples

        def corrupt_batch(self, positive_batch: _FakeTensor) -> _FakeTensor:
            b = positive_batch._arr.shape[0]
            return _FakeTensor(np.zeros((b, 2, 3), dtype=np.int64))

    class _FakeModel:
        def eval(self) -> None:
            pass

        def parameters(self):
            yield types.SimpleNamespace(device="cpu")

        def score_hrt(self, hrt_batch: _FakeTensor) -> _FakeTensor:
            # Return deterministic finite scores per row in batch.
            return _FakeTensor(np.linspace(1.0, 0.1, hrt_batch._arr.shape[0]))

    captured_calls: list[dict[str, Any]] = []

    def _fake_pipeline(**kwargs: Any) -> Any:
        captured_calls.append(kwargs)
        if kwargs.get("negative_sampler") is not None:
            # Exercise HarmAwareNegativeSampler.corrupt_batch() directly!
            pos = _FakeTensor(kwargs["training"].mapped_triples[:2])
            mixed = kwargs["negative_sampler"].corrupt_batch(pos)
            assert mixed._arr.shape[1] == 2
        return types.SimpleNamespace(
            model=_FakeModel(),
            losses=[0.9, 0.4],
            save_to_directory=lambda d: Path(d).mkdir(parents=True, exist_ok=True),
        )

    fake_pykeen = types.ModuleType("pykeen")
    fake_pipeline_mod = types.ModuleType("pykeen.pipeline")
    fake_pipeline_mod.pipeline = _fake_pipeline  # type: ignore[attr-defined]
    fake_triples_mod = types.ModuleType("pykeen.triples")
    fake_triples_mod.TriplesFactory = _FakeFactory  # type: ignore[attr-defined]
    fake_sampling_mod = types.ModuleType("pykeen.sampling")
    fake_sampling_mod.BasicNegativeSampler = _FakeBasicNegSampler  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "pykeen", fake_pykeen)
    monkeypatch.setitem(sys.modules, "pykeen.pipeline", fake_pipeline_mod)
    monkeypatch.setitem(sys.modules, "pykeen.triples", fake_triples_mod)
    monkeypatch.setitem(sys.modules, "pykeen.sampling", fake_sampling_mod)

    preds_dir = tmp_path / "kge_preds"
    out_log = tmp_path / "kge_training_log.csv"
    out_curves = tmp_path / "kge_loss_curves.json"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train",
            "--train-edges",
            str(paths["train_edges"]),
            "--sets",
            str(paths["sets"]),
            "--splits",
            str(paths["splits"]),
            "--ablation-mode",
            "harm_aware",
            "--seeds",
            "42",
            "43",
            "--epochs",
            "2",
            "--dim",
            "16",
            "--out-dir",
            str(preds_dir),
            "--out-log",
            str(out_log),
            "--out-curves",
            str(out_curves),
            "--split-id",
            "test_e2e",
        ],
    )
    kge_main()

    assert len(captured_calls) == 2
    assert captured_calls[0].get("negative_sampler") is not None
    assert out_log.exists()
    assert out_curves.exists()

    with out_log.open("r", encoding="utf-8", newline="") as fh:
        log_rows = list(csv.DictReader(fh))
    assert len(log_rows) == 2
    assert {r["seed"] for r in log_rows} == {"42", "43"}
    assert all(r["final_loss"] == "0.4" for r in log_rows)

    for seed in (42, 43):
        p = preds_dir / f"kge_harm_aware_seed{seed}.jsonl"
        errs, summary = validate_file(p, candidate_pool={"DRG_TE_B", "DRG_TE_H"}, strict_pool=True)
        assert errs == []
        assert summary["rows"] == 4

    # Also verify kge/train CLI works with --data-dir alone (without --train-edges/--sets/--splits).
    ddir = tmp_path / "kge_data_dir"
    (ddir / "train_subgraph").mkdir(parents=True)
    pl.read_parquet(paths["train_edges"]).write_parquet(ddir / "train_subgraph" / "edges.parquet")
    pl.read_parquet(paths["sets"]).write_parquet(ddir / "harm_benefit_sets.parquet")
    pl.read_parquet(paths["splits"]).write_parquet(ddir / "splits_v1.parquet")
    ddir_preds = tmp_path / "kge_ddir_preds"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train",
            "--data-dir",
            str(ddir),
            "--ablation-mode",
            "typed",
            "--seeds",
            "42",
            "--epochs",
            "2",
            "--dim",
            "8",
            "--out-dir",
            str(ddir_preds),
            "--out-log",
            str(tmp_path / "kge_ddir_log.csv"),
            "--out-curves",
            str(tmp_path / "kge_ddir_curves.json"),
        ],
    )
    kge_main()
    errs, summary = validate_file(ddir_preds / "kge_typed_seed42.jsonl", candidate_pool={"DRG_TE_B", "DRG_TE_H"}, strict_pool=True)
    assert errs == [] and summary["rows"] == 4


def test_c_clis_resolve_paths_from_data_dir_and_env(tmp_path: Path, monkeypatch) -> None:
    """Verify `--data-dir` and `$CURE_DATA_DIR` work across C's CLIs without explicit Parquet flags."""
    src_tmp = tmp_path / "src_tmp"
    src_tmp.mkdir()
    src_paths = _build_synthetic_stage2_artifacts(src_tmp)
    data_root = tmp_path / "data_root"
    (data_root / "drug_centric_subgraph").mkdir(parents=True)
    (data_root / "train_subgraph").mkdir(parents=True)

    train_edges_df = pl.read_parquet(src_paths["train_edges"])
    train_edges_df.write_parquet(data_root / "drug_centric_subgraph" / "edges.parquet")
    train_edges_df.write_parquet(data_root / "train_subgraph" / "edges.parquet")
    pl.read_parquet(src_paths["sets"]).write_parquet(data_root / "harm_benefit_sets.parquet")
    pl.read_parquet(src_paths["splits"]).write_parquet(data_root / "splits_v1.parquet")

    # 1. baselines CLI using only --data-dir
    preds_dir = tmp_path / "out_preds"
    out_csv = tmp_path / "out_baselines.csv"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "baselines",
            "--data-dir",
            str(data_root),
            "--out-dir",
            str(preds_dir),
            "--out-csv",
            str(out_csv),
            "--split-id",
            "test_ddir",
        ],
    )
    baselines_main()
    assert out_csv.exists()
    errs, summary = validate_file(preds_dir / "degree.jsonl", candidate_pool={"DRG_TE_B", "DRG_TE_H"}, strict_pool=True)
    assert errs == [] and summary["rows"] == 4

    # 2. inventory_drg_drg & txgnn/infer using $CURE_DATA_DIR
    monkeypatch.setenv("CURE_DATA_DIR", str(data_root))
    inv_json = tmp_path / "inv_env.json"
    monkeypatch.setattr(sys, "argv", ["inventory_drg_drg", "--out-json", str(inv_json)])
    inventory_main()
    assert json.loads(inv_json.read_text(encoding="utf-8"))["total_drg_drg_edges"] == 1

    id_map_csv = data_root / "id_map_primekg_optimuskg.csv"
    with id_map_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(EXPECTED_COLUMNS))
        w.writeheader()
        w.writerow({"entity_type": "disease", "optimuskg_id": "DIS1", "optimuskg_name": "PD", "primekg_id": "1.0", "primekg_name": "PD", "match_type": "exact_id"})
        w.writerow({"entity_type": "drug", "optimuskg_id": "DRG_TE_B", "optimuskg_name": "Pramipexole", "primekg_id": "DB1", "primekg_name": "Pramipexole", "match_type": "exact_id"})

    pkl_path = tmp_path / "eval.pkl"
    pkl_path.write_bytes(pickle.dumps({"prediction": {"1.0": {"DB1": 2.5}}}))
    tx_jsonl = tmp_path / "tx_env.jsonl"
    tx_cov = tmp_path / "tx_env_cov.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "infer",
            "--eval-pkl",
            str(pkl_path),
            "--out-jsonl",
            str(tx_jsonl),
            "--out-coverage",
            str(tx_cov),
        ],
    )
    txgnn_infer_main()
    assert json.loads(tx_cov.read_text(encoding="utf-8"))["rows_written"] == 1
