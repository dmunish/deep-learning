"""Unit tests for central YAML config loader (`src/config.py`), CCDS paths, and LLMBackend DIP."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import polars as pl
import pytest

from src.config import (
    ENV_CONFIG_PATH,
    AppConfig,
    load_config,
    reset_config_cache,
)
from src.data.io import resolve_data_dir, resolve_data_paths
from src.models.llm.score_yes_no import QwenYesNoScorer


def test_default_config_matches_dataclass_defaults() -> None:
    cfg = load_config()
    assert isinstance(cfg, AppConfig)
    assert cfg == AppConfig()
    assert cfg.paths.data_dir == Path("data")
    assert cfg.data.subgraph.dis_gen_cutoff == 0.30
    assert cfg.data.sets.min_shared_targets == 2
    assert cfg.data.splits.threshold == 0.60
    assert cfg.models.kge.seeds == (42, 43, 44)
    assert cfg.safety.crc.alphas == (0.20, 0.10, 0.05)


def test_custom_config_override_via_env_and_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg_file = tmp_path / "custom.yaml"
    cfg_file.write_text(
        "paths:\n"
        "  data_dir: custom_data\n"
        "data:\n"
        "  splits:\n"
        "    threshold: 0.75\n"
        "    seed: 99\n"
        "models:\n"
        "  kge:\n"
        "    num_epochs: 15\n",
        encoding="utf-8",
    )
    direct = load_config(cfg_file)
    assert direct.paths.data_dir == Path("custom_data")
    assert direct.data.splits.threshold == 0.75
    assert direct.data.splits.seed == 99
    assert direct.models.kge.num_epochs == 15

    monkeypatch.setenv(ENV_CONFIG_PATH, str(cfg_file))
    reset_config_cache()
    try:
        from_env = load_config()
        assert from_env.paths.data_dir == Path("custom_data")
    finally:
        reset_config_cache()


def test_io_resolves_ccds_interim_processed_external(tmp_path: Path) -> None:
    (tmp_path / "interim/drug_centric_subgraph").mkdir(parents=True)
    (tmp_path / "processed/train_subgraph").mkdir(parents=True)
    (tmp_path / "external").mkdir(parents=True)
    pl.DataFrame([{"id": "D1", "label": "DRG", "properties": "{}"}]).write_parquet(
        tmp_path / "interim/drug_centric_subgraph/nodes.parquet"
    )
    pl.DataFrame([{"from": "D1", "to": "DIS1", "label": "DRG-DIS", "relation": "INDICATION"}]).write_parquet(
        tmp_path / "processed/train_subgraph/edges.parquet"
    )
    pl.DataFrame([{"disease_id": "DIS1", "drug_id": "D1", "label": "benefit", "tier": 0}]).write_parquet(
        tmp_path / "processed/harm_benefit_sets.parquet"
    )
    (tmp_path / "external/id_map_primekg_optimuskg.csv").write_text("entity_type\n", encoding="utf-8")

    paths = resolve_data_paths(tmp_path)
    assert paths.subgraph_nodes == tmp_path / "interim/drug_centric_subgraph/nodes.parquet"
    assert paths.train_edges == tmp_path / "processed/train_subgraph/edges.parquet"
    assert paths.sets == tmp_path / "processed/harm_benefit_sets.parquet"
    assert paths.id_map == tmp_path / "external/id_map_primekg_optimuskg.csv"


def test_qwen_scorer_accepts_injected_backend() -> None:
    class StubBackend:
        name = "stub"

        def request_top_logprobs(self, **kwargs: Any) -> list[dict[str, Any]]:
            assert kwargs["model"] == "stub-model"
            return [{"token": "Yes", "logprob": -0.2}, {"token": "No", "logprob": -1.7}]

    scorer = QwenYesNoScorer(model="stub-model", backend=StubBackend())
    res = scorer.score_pair("Metformin", "Type 2 diabetes")
    assert scorer.backend == "stub"
    assert res.score == pytest.approx(1.5)


def test_config_data_dir_propagates_to_resolve_data_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CURE_DATA_DIR", raising=False)
    cfg_file = tmp_path / "custom_paths.yaml"
    alt_dir = tmp_path / "alt_data"
    cfg_file.write_text(f"paths:\n  data_dir: {alt_dir.as_posix()}\n", encoding="utf-8")
    custom_cfg = load_config(cfg_file)
    assert resolve_data_dir(config=custom_cfg) == alt_dir
    assert resolve_data_paths(config=custom_cfg).base_dir == alt_dir


def test_run_inference_wires_max_paths_and_max_chars_from_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import src.models.llm.run_inference as ri_mod
    from src.models.llm.score_yes_no import YesNoScore

    data_dir = tmp_path / "data"
    train_sub = data_dir / "train_subgraph"
    train_sub.mkdir(parents=True)
    pl.DataFrame(
        [
            {"id": "DIS1", "label": "DIS", "properties": '{"name": "Disease One"}'},
            {"id": "DRG1", "label": "DRG", "properties": '{"name": "Drug One"}'},
        ]
    ).write_parquet(train_sub / "nodes.parquet")
    pl.DataFrame(
        [{"from": "X", "to": "Y", "label": "GEN-GEN", "relation": "INTERACTS", "properties": "{}"}]
    ).write_parquet(train_sub / "edges.parquet")
    pl.DataFrame(
        [
            {"disease_id": "DIS1", "drug_id": "DRG1", "label": "benefit", "tier": 0},
            {"disease_id": "DIS1", "drug_id": "DRG2", "label": "harm", "tier": 1},
        ]
    ).write_parquet(data_dir / "harm_benefit_sets.parquet")
    pl.DataFrame(
        [{"drug_id": "DRG1", "split": "test"}, {"drug_id": "DRG2", "split": "test"}]
    ).write_parquet(data_dir / "splits_v1.parquet")

    cfg_file = tmp_path / "llm_cfg.yaml"
    cfg_file.write_text(
        f"paths:\n  data_dir: {data_dir.as_posix()}\nmodels:\n  llm:\n    max_paths: 7\n    max_chars: 123\n",
        encoding="utf-8",
    )

    seen_limits: list[tuple[int, int]] = []
    orig_build = ri_mod.KGContextSerializer.build_prompt

    def spy_build(self, drug_id, disease_id, regime, max_paths=20, max_chars=3000):
        seen_limits.append((max_paths, max_chars))
        return orig_build(self, drug_id, disease_id, regime, max_paths=max_paths, max_chars=max_chars)

    class StubScorer:
        def score_prompt(self, prompt, drug_name="", disease_name=""):
            return YesNoScore(drug_name, disease_name, 0.5, -0.2, -0.7, True, True, "Yes", 1.0)

    monkeypatch.setattr(ri_mod.KGContextSerializer, "build_prompt", spy_build)
    monkeypatch.setattr(ri_mod, "QwenYesNoScorer", lambda **kw: StubScorer())

    rc = ri_mod.main(
        [
            "--config",
            str(cfg_file),
            "--regimes",
            "zeroshot",
            "--raw-dir",
            str(tmp_path / "raw"),
            "--pred-dir",
            str(tmp_path / "preds"),
        ]
    )
    assert rc == 0
    assert seen_limits == [(7, 123), (7, 123)]


def test_crc_main_wires_config_k_loss_bound_and_n_lambdas(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import src.safety.crc as crc_mod

    data_dir = tmp_path / "data"
    train_sub = data_dir / "train_subgraph"
    train_sub.mkdir(parents=True)
    pl.DataFrame([{"id": "DIS1", "label": "DIS", "properties": '{"name": "D1"}'}]).write_parquet(
        train_sub / "nodes.parquet"
    )
    pl.DataFrame(
        [{"from": "D", "to": "DIS1", "label": "DIS-PHE", "relation": "PHENOTYPE_PRESENT"}]
    ).write_parquet(train_sub / "edges.parquet")
    pl.DataFrame(
        [
            {"disease_id": "DIS1", "drug_id": "DCAL1", "label": "benefit", "tier": 0},
            {"disease_id": "DIS1", "drug_id": "DCAL2", "label": "harm", "tier": 1},
            {"disease_id": "DIS1", "drug_id": "DTEST1", "label": "benefit", "tier": 0},
            {"disease_id": "DIS1", "drug_id": "DTEST2", "label": "harm", "tier": 1},
        ]
    ).write_parquet(data_dir / "harm_benefit_sets.parquet")
    pl.DataFrame(
        [
            {"drug_id": "DCAL1", "split": "cal"},
            {"drug_id": "DCAL2", "split": "cal"},
            {"drug_id": "DTEST1", "split": "test"},
            {"drug_id": "DTEST2", "split": "test"},
        ]
    ).write_parquet(data_dir / "splits_v1.parquet")

    preds = tmp_path / "preds.jsonl"
    preds.write_text(
        "\n".join(
            [
                '{"disease_id":"DIS1","drug_id":"DCAL1","score":0.9,"model_name":"m","split_id":"s"}',
                '{"disease_id":"DIS1","drug_id":"DCAL2","score":0.1,"model_name":"m","split_id":"s"}',
                '{"disease_id":"DIS1","drug_id":"DTEST1","score":0.8,"model_name":"m","split_id":"s"}',
                '{"disease_id":"DIS1","drug_id":"DTEST2","score":0.2,"model_name":"m","split_id":"s"}',
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    cfg_file = tmp_path / "crc_cfg.yaml"
    cfg_file.write_text(
        f"paths:\n  data_dir: {data_dir.as_posix()}\n"
        "safety:\n  crc:\n    k: 5\n    loss_bound: 0.75\n    n_lambdas: 11\n",
        encoding="utf-8",
    )

    seen_kwargs: dict[str, Any] = {}
    orig_cal = crc_mod.run_crc_calibration

    def spy_cal(*args, **kwargs):
        seen_kwargs["k"] = kwargs.get("k")
        seen_kwargs["loss_bound"] = kwargs.get("loss_bound")
        seen_kwargs["n_lambdas"] = kwargs.get("n_lambdas")
        return orig_cal(*args, **kwargs)

    monkeypatch.setattr(crc_mod, "run_crc_calibration", spy_cal)
    rc = crc_mod.main(["--config", str(cfg_file), "--preds", str(preds), "--out-pareto", str(tmp_path / "pareto.csv")])
    assert rc == 0
    assert seen_kwargs == {"k": 5, "loss_bound": 0.75, "n_lambdas": 11}
