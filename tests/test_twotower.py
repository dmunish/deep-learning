"""Inductive two-tower (M2.5) and the non-DL tabular check."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from polarity.data.mock import build_mock_benchmark
from polarity.models.twotower import Features, TwoTowerConfig, TwoTowerTrainer, gbdt_baseline


@pytest.fixture(scope="module")
def bench(tmp_path_factory):
    d = tmp_path_factory.mktemp("tt_mock")
    build_mock_benchmark(d)
    return d


def cfg(**kw):
    base = dict(hidden=16, out_dim=8, epochs=3, batch=64, patience=50, lr=5e-3, max_steps_per_epoch=3)
    base.update(kw)
    return TwoTowerConfig(**base)


def test_features_shapes_and_bags(bench):
    f = Features(bench)
    assert f.fp.shape == (len(f.drug_ids), 1024) and f.vocab > 0
    rows = torch.tensor([0, 1, 2])
    idx, w, off = f.gather_bag(f.drug_bag, rows)
    lens = f.drug_bag[2][1][rows]
    assert len(idx) == int(lens.sum()) == len(w) and off.tolist() == [0, int(lens[0]), int(lens[0] + lens[1])]


def test_unknown_negatives_are_never_labeled(bench):
    tr = TwoTowerTrainer(bench, "cold_drug_tanimoto", cfg())
    unk = tr._unknown(300)
    assert not any((int(a), int(b)) in tr.labeled for a, b in unk)


def test_trains_scores_cold_drugs_without_label_edges(bench, tmp_path):
    tr = TwoTowerTrainer(bench, "cold_drug_tanimoto", cfg(), tmp_path / "tt")
    res = tr.fit()
    held = set(tr.ev["test"].pool)
    train_drugs = {tr.feat.drug_ids[i] for i in tr.train_drugs}
    assert held and not held & train_drugs  # test drugs have no training labels ...
    scored = {d for s in res["scores"]["test"].values() for d in s}
    assert scored & held  # ... yet are scored from features alone (inductive)
    assert res["metrics"]["test"]["drug_coverage"] > 0.9
    assert {"loss", "L_IND", "L_CONTRA", "val_hits_at_10"} <= set(res["history"][-1])


def test_diff_head_differs_from_ind_head(bench):
    tr = TwoTowerTrainer(bench, "cold_drug_tanimoto", cfg())
    ev = tr.ev["val"]
    a, b = tr.score(ev, "ind"), tr.score(ev, "diff")
    d = ev.diseases[0]
    assert a[d].keys() == b[d].keys() and a[d] != b[d]


def test_resume_is_bit_identical(bench, tmp_path):
    c = cfg(epochs=4)
    full = TwoTowerTrainer(bench, "cold_drug_tanimoto", c, tmp_path / "f")
    full.fit()

    class Stop(Exception):
        pass

    def stop(row):
        if row["epoch"] == 2:
            raise Stop

    p = TwoTowerTrainer(bench, "cold_drug_tanimoto", c, tmp_path / "p")
    with pytest.raises(Stop):
        p.fit(on_epoch=stop)
    r = TwoTowerTrainer(bench, "cold_drug_tanimoto", c, tmp_path / "p")
    r.fit(resume=True)
    for (k, a), (_, b) in zip(full.model.state_dict().items(), r.model.state_dict().items()):
        assert torch.equal(a, b), k


def test_double_cold_split_runs(bench):
    tr = TwoTowerTrainer(bench, "double_cold", cfg(epochs=1))
    res = tr.fit()
    assert set(res["metrics"]) == {"val", "cal", "test"}


def _contra_gain(out):
    per = out["test"]["tiers"]["per_tier"]["contraindication_abs"]
    return per["auprc"] - per["n_benefit"] / (per["n_benefit"] + per["n_harm"])


def test_gbdt_is_labelled_non_dl_and_shows_the_polarity_blindness_mechanism(bench):
    """Indication-vs-unknown training never sees an opposing sign, so contraindicated drugs that share
    targets with the disease look like treatments; adding train contraindications as negatives fixes it."""
    blind = gbdt_baseline(bench, "cold_drug_tanimoto")
    aware = gbdt_baseline(bench, "cold_drug_tanimoto", contra_as_negative=True)
    assert blind["model"] == "gbdt_non_dl_sanity_check" and not blind["contra_as_negative"] and aware["contra_as_negative"]
    assert _contra_gain(blind) < 0.1  # no better than the benefit-prevalence baseline
    assert _contra_gain(aware) > 0.15
