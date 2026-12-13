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
from src.data.io import resolve_data_paths
from src.models.llm.score_yes_no import QwenYesNoScorer


def test_default_config_loads_repo_yaml() -> None:
    cfg = load_config()
    assert isinstance(cfg, AppConfig)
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
