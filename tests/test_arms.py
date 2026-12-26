import pytest

from polarity.core import arms, config
from polarity.core.schemas import SPLIT_NAMES
from polarity.models.kge import data as kge_data
from polarity.models.kge import grid
from polarity.models.kge.trainer import TrainConfig


def test_settled_choices_are_what_the_decision_log_says():
    assert arms.train_contra_tiers() == ("contraindication_abs",)  # DEC-031
    assert arms.splits() == ("warm", "cold_drug_tanimoto") and set(arms.splits_for_promoted()) <= set(SPLIT_NAMES)  # DEC-032
    assert arms.kge_models() == ("rotate", "complex")  # DEC-033


def test_models_read_their_choices_from_config_not_from_constants():
    assert kge_data.DEFAULT_CONTRA_TIERS == arms.train_contra_tiers()
    cells = grid.head_ablation_cells(TrainConfig())
    assert {(split, cfg.model) for _, split, cfg in cells} == {(s, k) for s in arms.splits() for k in arms.kge_models()}


def test_bad_values_are_rejected(monkeypatch):
    real = config.section

    def fake(name):
        sec = {**real(name)}
        if name == "training":
            sec["arms"] = {**sec["arms"], "train_contra_tiers": ["withdrawn", "indication"], "splits": ["warm", "nope"], "kge_models": []}
        return sec

    monkeypatch.setattr(config, "section", fake)
    with pytest.raises(ValueError, match="non-harm tiers"):
        arms.train_contra_tiers()
    with pytest.raises(ValueError, match="unknown splits"):
        arms.splits()
    with pytest.raises(ValueError, match="empty"):
        arms.kge_models()
