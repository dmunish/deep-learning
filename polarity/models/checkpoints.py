"""Checkpoint policy: a finished run keeps its results; weights are kept only when asked for.

Weights are hundreds of MB per KGE run and, since every run now emits its predictions and temporal-test scores itself,
nothing downstream needs them. ``keep="best"`` retains ``best.pt`` for the runs a diagnostic needs.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from polarity.core import config

KEEP = ("none", "best")


def default_keep() -> str:
    return config.section("training")["checkpoints"]["keep"]


def apply_policy(ckpt_dir: Path | str, keep: str | None = None) -> None:
    """Call after a run's ``result.json`` is written: until then ``last.pt`` is what makes the run resumable."""
    keep = default_keep() if keep is None else keep
    if keep not in KEEP:
        raise ValueError(f"checkpoints keep must be one of {KEEP}, got {keep!r}")
    d = Path(ckpt_dir)
    if not d.exists():
        return
    if keep == "none":
        shutil.rmtree(d)
        return
    for p in d.iterdir():
        if p.name != "best.pt":
            shutil.rmtree(p) if p.is_dir() else p.unlink()
