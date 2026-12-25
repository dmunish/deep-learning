"""Central configuration: YAML files under ``config/``.

``section("benchmark")`` returns the parsed ``config/benchmark.yaml``. Machine-specific paths are overridden with
environment variables (see ``polarity.core.paths``), never by editing the YAML.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
ENV_CONFIG_DIR = "POLARITY_CONFIG_DIR"


def config_dir() -> Path:
    return Path(os.environ.get(ENV_CONFIG_DIR, ROOT / "config"))


@lru_cache(maxsize=None)
def section(name: str) -> dict[str, Any]:
    """Parsed ``config/<name>.yaml`` (cached). Raises ``FileNotFoundError`` rather than falling back silently."""
    path = config_dir() / f"{name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"missing config file {path}")
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def reload() -> None:
    """Drop the cache (tests and long-lived notebooks after editing a YAML file)."""
    section.cache_clear()
