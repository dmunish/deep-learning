"""Settled choices about what the arms train on, read from ``config/training.yaml`` (never hard-coded in a model file)."""

from __future__ import annotations

from polarity.core import config
from polarity.core.schemas import HARM_TIERS, SPLIT_NAMES


def train_contra_tiers() -> tuple[str, ...]:
    """Tiers whose train-partition pairs are used as contraindication edges / negatives."""
    tiers = tuple(config.section("training")["arms"]["train_contra_tiers"])
    unknown = set(tiers) - set(HARM_TIERS)
    if unknown:
        raise ValueError(f"config/training.yaml arms.train_contra_tiers has non-harm tiers {sorted(unknown)}; "
                         f"allowed: {HARM_TIERS}")
    return tiers


def splits() -> tuple[str, ...]:
    """Splits every arm runs on."""
    return _checked_splits("splits")


def splits_for_promoted() -> tuple[str, ...]:
    """Extra splits, run only for the cells promoted to stage 2."""
    return _checked_splits("splits_for_promoted")


def _checked_splits(key: str) -> tuple[str, ...]:
    out = tuple(config.section("training")["arms"][key])
    unknown = set(out) - set(SPLIT_NAMES)
    if unknown:
        raise ValueError(f"config/training.yaml arms.{key} has unknown splits {sorted(unknown)}; known: {SPLIT_NAMES}")
    return out


def kge_models() -> tuple[str, ...]:
    """KGE model families the grid and the heads ablation use (names understood by ``models.make_model``)."""
    out = tuple(config.section("training")["arms"]["kge_models"])
    if not out:
        raise ValueError("config/training.yaml arms.kge_models is empty")
    return out
