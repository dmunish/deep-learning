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


def _arms() -> dict:
    return config.section("training")["arms"]


def seeds() -> tuple[int, ...]:
    out = tuple(int(x) for x in _arms()["seeds"])
    if not out or len(set(out)) != len(out):
        raise ValueError(f"config/training.yaml arms.seeds must be a non-empty list of distinct seeds, got {list(out)}")
    return out


def k_promote() -> int:
    k = int(_arms()["k_promote"])
    if k < 1:
        raise ValueError("config/training.yaml arms.k_promote must be at least 1")
    return k


def patience() -> int:
    n = int(_arms()["patience"])
    if n < 1:
        raise ValueError("config/training.yaml arms.patience must be at least 1")
    return n


def selection_split() -> str:
    """The split stage 1 runs on, and the one the decision gate reads."""
    name = str(_arms()["selection_split"])
    if name not in SPLIT_NAMES:
        raise ValueError(f"config/training.yaml arms.selection_split {name!r} is not one of {SPLIT_NAMES}")
    return name


def _seed_plan(key: str) -> dict[str, int]:
    """``{split: number of seeds}``, each count between 1 and the number of seeds in ``arms.seeds``."""
    plan = {str(k): int(v) for k, v in _arms()[key].items()}
    unknown = set(plan) - set(SPLIT_NAMES)
    if unknown:
        raise ValueError(f"config/training.yaml arms.{key} has unknown splits {sorted(unknown)}; known: {SPLIT_NAMES}")
    bad = {k: v for k, v in plan.items() if not 1 <= v <= len(seeds())}
    if bad:
        raise ValueError(f"config/training.yaml arms.{key}: seed counts must be between 1 and {len(seeds())}, got {bad}")
    return plan


def stage2_plan() -> dict[str, int]:
    """Stage 2 and the proposed-loss cells: how many seeds on each split."""
    return _seed_plan("stage2")


def promoted_extra_plan() -> dict[str, int]:
    """Extra splits run only for the cells promoted from stage 1: how many seeds on each."""
    return _seed_plan("promoted_extra")


def seeds_for(split: str, plan: dict[str, int]) -> list[int]:
    """The first ``plan[split]`` seeds."""
    return list(seeds()[: plan[split]])
