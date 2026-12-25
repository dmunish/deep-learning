"""Single source of truth for where data and results live.

Layout (everything relative to the repository root unless an environment variable points elsewhere)::

    data/external/          normalized external tables (+ raw/ downloads, ot/ Open Targets snapshots)
    data/processed/subgraph drug-centric subgraph built from OptimusKG
    data/releases/<version>/   benchmark release (7 files + manifest.json)
    results/<version>/         every output computed on that release
"""

from __future__ import annotations

import os
from pathlib import Path

from polarity.core import config

ENV_DATA, ENV_RESULTS, ENV_VERSION = "POLARITY_DATA_DIR", "POLARITY_RESULTS_DIR", "POLARITY_BENCHMARK_VERSION"


def _abs(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else config.ROOT / p


def _paths() -> dict:
    return config.section("project")["paths"]


def benchmark_version() -> str:
    return str(os.environ.get(ENV_VERSION) or config.section("project")["benchmark_version"])


def data_dir() -> Path:
    return _abs(os.environ.get(ENV_DATA) or _paths()["data_dir"])


def results_root() -> Path:
    return _abs(os.environ.get(ENV_RESULTS) or _paths()["results_dir"])


def _data_sub(key: str) -> Path:
    return data_dir() / _paths()[key]


def external_dir() -> Path:
    return _data_sub("external")


def raw_dir() -> Path:
    return _data_sub("raw")


def subgraph_dir() -> Path:
    return _data_sub("subgraph")


def mock_dir() -> Path:
    return _data_sub("mock")


def checkpoints_dir() -> Path:
    return _data_sub("checkpoints")


def phase1_data_dir() -> Path:
    """Frozen Phase 1 (v1) artifacts: splits_v1, harm_benefit_sets, train_subgraph."""
    return config.ROOT / "archive" / "phase1" / "data"


def phase1_results_dir() -> Path:
    return config.ROOT / "archive" / "phase1" / "results"


def release_dir(version: str | None = None) -> Path:
    return _data_sub("releases") / (version or benchmark_version())


def results_dir(version: str | None = None) -> Path:
    return results_root() / (version or benchmark_version())
