import pytest

from polarity.core import arms, config
from polarity.core.schemas import SPLIT_NAMES
from polarity.models.kge import data as kge_data
from polarity.models.kge import grid
from polarity.models.kge.trainer import TrainConfig


def test_settled_choices_are_what_the_decision_log_says():
    assert arms.train_contra_tiers() == ("contraindication_abs",)  # DEC-031
    assert arms.splits() == ("warm", "cold_drug_tanimoto")  # DEC-032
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


def test_budget_and_split_plan_are_what_the_decision_log_says():
    assert arms.seeds() == (42, 43, 44) and arms.k_promote() == 4 and arms.patience() == 8  # DEC-037
    assert arms.selection_split() == "cold_drug_tanimoto"  # DEC-038
    assert arms.stage2_plan() == {"cold_drug_tanimoto": 3, "warm": 1}
    assert arms.promoted_extra_plan() == {"cold_drug_umap": 1, "cold_drug_target_atc": 1, "double_cold": 1}
    assert arms.seeds_for("warm", arms.stage2_plan()) == [42] and arms.seeds_for("cold_drug_tanimoto", arms.stage2_plan()) == [42, 43, 44]


def test_run_count_matches_what_the_decision_log_promises():
    """DEC-038 quotes about 82 training runs; count them from the real grids."""
    base = TrainConfig()
    stage1, proposed = len(grid.neg_sampling_grid(base)), len(grid.proposed_grid(base))
    stage2 = sum(n * (arms.k_promote() + proposed) for n in arms.stage2_plan().values())
    extras = sum(n * arms.k_promote() for n in arms.promoted_extra_plan().values())
    heads = len(arms.splits()) * len(arms.kge_models())
    assert (stage1, proposed, stage2, extras, heads) == (26, 6, 40, 12, 4) and stage1 + stage2 + extras + heads == 82


def test_full_preset_stops_after_the_settled_patience():
    assert config.section("training")["kge"]["presets"]["full"]["patience"] == arms.patience()


def test_bad_plans_are_rejected(monkeypatch):
    real = config.section

    def fake(name):
        sec = {**real(name)}
        if name == "training":
            sec["arms"] = {**sec["arms"], "stage2": {"warm": 9}, "promoted_extra": {"nope": 1}, "seeds": [1, 1]}
        return sec

    monkeypatch.setattr(config, "section", fake)
    with pytest.raises(ValueError, match="distinct seeds"):
        arms.seeds()
    monkeypatch.setattr(config, "section", lambda n: {**real(n), "arms": {**real(n)["arms"], "stage2": {"warm": 9}, "promoted_extra": {"nope": 1}}} if n == "training" else real(n))
    with pytest.raises(ValueError, match="seed counts must be between"):
        arms.stage2_plan()
    with pytest.raises(ValueError, match="unknown splits"):
        arms.promoted_extra_plan()
