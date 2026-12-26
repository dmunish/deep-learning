"""Phase 2 KGE: models, losses, negative sampling strategies, trainer, checkpoint resume, heads."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from polarity.eval import harness as H
from polarity.models.kge import losses, models
from polarity.models.kge.data import load_graph
from polarity.models.kge.sampling import NegConfig, NegativeSampler
from polarity.models.kge.trainer import TrainConfig, Trainer, score_partition, with_, _dominates
from polarity.data.mock import build_mock_benchmark


@pytest.fixture(scope="module")
def bench(tmp_path_factory):
    d = tmp_path_factory.mktemp("kge_mock")
    build_mock_benchmark(d)
    return d


@pytest.fixture(scope="module")
def graph(bench):
    return load_graph(bench, "cold_drug_tanimoto")


def tiny(**kw) -> TrainConfig:
    base = dict(dim=8, epochs=3, batch_bg=64, n_neg=4, eval_every=1, patience=50, max_steps_per_epoch=4,
                grad_log_every=1, lr=5e-3)
    base.update(kw)
    return TrainConfig(**base)


# ----------------------------------------------------------------------------- data


def test_graph_policy_no_ddi_no_inverse_and_train_labels_only(bench, graph):
    inv = {v: k for k, v in graph.relation2id.items()}
    rels = {inv[r] for r in np.unique(graph.bg[:, 1])}
    assert "SYNERGISTIC_INTERACTION" not in rels and "PARENT" not in rels  # drug-drug excluded
    assert len(graph.ind) > 0 and len(graph.contra) > 0
    labels = graph.labels
    held = set(labels.filter(labels["split_cold_drug_tanimoto"] != "train")["drug_id"].to_list())
    train_drugs = {graph.id2entity[i] for i in graph.ind[:, 0]} | {graph.id2entity[i] for i in graph.contra[:, 0]}
    assert not held & train_drugs  # cold-start: no label edges for held-out drugs


def test_ddi_ablation_only_on_warm(bench):
    with pytest.raises(ValueError):
        load_graph(bench, "cold_drug_umap", include_ddi_warm=True)
    g = load_graph(bench, "warm", include_ddi_warm=True)
    inv = {v: k for k, v in g.relation2id.items()}
    assert "PARENT" in {inv[r] for r in np.unique(g.bg[:, 1])}


# ----------------------------------------------------------------------------- models / losses


@pytest.mark.parametrize("kind", ["rotate", "complex"])
def test_models_score_shapes_and_batched_matches_single(kind):
    m = models.make_model(kind, 20, 3, 6)
    t = torch.tensor([[0, 1, 2], [3, 0, 4]])
    s = m.score_triples(t)
    assert s.shape == (2,)
    neg = torch.stack([t, t], dim=1)
    assert torch.allclose(m.score_triples(neg)[:, 0], s)
    ids = torch.arange(5)
    assert torch.allclose(m.score_drugs(ids, 1, 7), m.score(ids, torch.full_like(ids, 1), torch.full_like(ids, 7)))


def test_rotate_identity_relation_scores_equal_entities_highest():
    m = models.RotatE(10, 2, dim=4, gamma=5.0)
    with torch.no_grad():
        m.rel.weight.zero_()  # zero phase = identity rotation
        m.ent.weight[1] = m.ent.weight[0]
    s_same = m.score(torch.tensor([0]), torch.tensor([0]), torch.tensor([1]))
    s_other = m.score(torch.tensor([0]), torch.tensor([0]), torch.tensor([2]))
    assert float(s_same) == pytest.approx(5.0, abs=1e-3) and s_same > s_other


def test_complex_scores_asymmetric_relations():
    m = models.ComplEx(10, 2, dim=4)
    a = m.score(torch.tensor([0]), torch.tensor([0]), torch.tensor([1]))
    b = m.score(torch.tensor([1]), torch.tensor([0]), torch.tensor([0]))
    assert not torch.allclose(a, b)


def test_nssa_loss_decreases_with_better_separation():
    neg = torch.zeros(3, 4)
    low = losses.nssa_loss(torch.full((3,), -2.0), neg)
    high = losses.nssa_loss(torch.full((3,), 2.0), neg)
    assert (high < low).all()
    # self-adversarial weights are detached from the graph
    s = torch.zeros(1, 3, requires_grad=True)
    losses.nssa_loss(torch.zeros(1), s).sum().backward()
    assert s.grad is not None


def test_margin_loss_zero_when_margin_satisfied():
    assert float(losses.margin_loss(torch.tensor([5.0]), torch.tensor([[0.0, 1.0]]), margin=2.0)) == 0.0


# ----------------------------------------------------------------------------- sampling


def _sampler(graph, cfg, n_neg=6, seed=0):
    t = lambda a: torch.as_tensor(a, dtype=torch.long)  # noqa: E731
    con = t(graph.contra)
    return NegativeSampler(
        drug_ids=t(graph.drug_ids), disease_ids=t(graph.disease_ids), all_entities=torch.arange(graph.n_entities),
        degree=t(graph.degree), contra_pairs=con[:, [0, 2]], n_ind=len(graph.ind), n_neg=n_neg, cfg=cfg, seed=seed,
    )


def test_alpha_schedules():
    c = NegConfig(strategy="contra", alpha=0.5, schedule="curriculum", ramp_epochs=10)
    assert [c.alpha_at(e) for e in (0, 5, 10, 20)] == [0.0, 0.25, 0.5, 0.5]
    assert NegConfig(strategy="contra", alpha=0.5).alpha_at(0) == 0.5
    assert NegConfig(strategy="uniform", alpha=0.9).alpha_at(3) == 0.0
    with pytest.raises(ValueError):
        NegConfig(strategy="nope")


def test_contra_strategy_injects_known_contraindications(graph):
    s = _sampler(graph, NegConfig(strategy="contra", alpha=1.0))
    pos = torch.as_tensor(graph.ind[:8], dtype=torch.long)
    neg = s.indication(pos, torch.arange(8), epoch=0)
    known = {(int(a), int(b)) for a, b in graph.contra[:, [0, 2]]}
    assert all((int(h), int(t)) in known for h, t in neg[..., [0, 2]].reshape(-1, 2))
    assert (neg[..., 1] == pos[:, None, 1]).all()  # relation stays INDICATION


def test_half_alpha_mixes_hard_and_uniform(graph):
    s = _sampler(graph, NegConfig(strategy="contra", alpha=0.5), n_neg=8)
    pos = torch.as_tensor(graph.ind[:16], dtype=torch.long)
    neg = s.indication(pos, torch.arange(16), epoch=0)
    known = {(int(a), int(b)) for a, b in graph.contra[:, [0, 2]]}
    hard = torch.tensor([[(int(h), int(t)) in known for h, t in row[:, [0, 2]]] for row in neg])
    assert hard[:, :4].all()  # first alpha*n slots are hard


def test_static_is_stable_dynamic_resamples(graph):
    pos = torch.as_tensor(graph.ind[:8], dtype=torch.long)
    idx = torch.arange(8)
    st = _sampler(graph, NegConfig(strategy="contra", alpha=1.0, resample="static"))
    a, b = st.indication(pos, idx, 0), st.indication(pos, idx, 0)
    assert torch.equal(a, b)
    dy = _sampler(graph, NegConfig(strategy="contra", alpha=1.0, resample="dynamic"))
    assert not torch.equal(dy.indication(pos, idx, 0), dy.indication(pos, idx, 0))


def test_sampler_state_roundtrip_reproduces_stream(graph):
    s = _sampler(graph, NegConfig(strategy="degree", alpha=0.5))
    pos = torch.as_tensor(graph.ind[:8], dtype=torch.long)
    s.indication(pos, torch.arange(8), 0)
    state = s.state()
    expected = s.indication(pos, torch.arange(8), 0)
    s2 = _sampler(graph, NegConfig(strategy="degree", alpha=0.5), seed=123)
    s2.load_state(state)
    assert torch.equal(s2.indication(pos, torch.arange(8), 0), expected)


@pytest.mark.parametrize("strategy", ["degree", "pu"])
def test_other_strategies_return_valid_entity_ids(graph, strategy):
    s = _sampler(graph, NegConfig(strategy=strategy, alpha=0.5, pu_discard=0.25))
    model = models.RotatE(graph.n_entities, graph.n_relations, 4)
    pos = torch.as_tensor(graph.ind[:8], dtype=torch.long)
    neg = s.indication(pos, torch.arange(8), 0, model)
    assert neg.shape == (8, 6, 3) and int(neg.max()) < graph.n_entities and int(neg.min()) >= 0
    assert not (neg == pos[:, None, :]).all(dim=-1).all()  # not just the positive repeated


def test_pu_discards_most_plausible_candidates(graph):
    """With discard=0.5 the kept negatives must score lower on average than the discarded half."""
    model = models.RotatE(graph.n_entities, graph.n_relations, 8)
    s = _sampler(graph, NegConfig(strategy="pu", alpha=1.0, pu_discard=0.5), n_neg=8)
    pos = torch.as_tensor(graph.ind[:32], dtype=torch.long)
    neg = s.indication(pos, torch.arange(32), 0, model)
    uni = _sampler(graph, NegConfig(strategy="uniform"), n_neg=8).indication(pos, torch.arange(32), 0)
    with torch.no_grad():
        assert model.score_triples(neg).mean() < model.score_triples(uni).mean()


# ----------------------------------------------------------------------------- trainer


@pytest.mark.parametrize("mode", ["decoupled", "joint"])
def test_trainer_logs_per_relation_losses_and_grad_norms(graph, mode, tmp_path):
    cfg = tiny(stream_mode=mode, neg=NegConfig(strategy="contra", alpha=0.5))
    res = Trainer(graph, cfg, tmp_path / mode).fit()
    row = res["history"][-1]
    for key in ("L_BG", "L_IND", "L_CONTRA", "loss", "alpha", "lr", "val_hits_at_10", "val_polarity_auroc"):
        assert key in row and not math.isnan(row[key]) or key.startswith("gn")
    if mode == "decoupled":
        assert not math.isnan(row["gn_BG"]) and not math.isnan(row["gn_IND"]) and not math.isnan(row["gn_CONTRA"])
    assert res["history"][-1]["L_IND"] < res["history"][0]["L_IND"] or res["history"][-1]["L_BG"] < res["history"][0]["L_BG"]
    assert set(res["metrics"]) == {"val", "cal", "test"}


def test_checkpoint_resume_is_bit_identical(graph, tmp_path):
    cfg = tiny(epochs=4, neg=NegConfig(strategy="contra", alpha=0.5, schedule="curriculum", ramp_epochs=3))
    full = Trainer(graph, cfg, tmp_path / "full")
    full.fit()

    class Boom(Exception):
        pass

    def stop_after_2(row):
        if row["epoch"] == 2:
            raise Boom

    part = Trainer(graph, cfg, tmp_path / "part")
    with pytest.raises(Boom):
        part.fit(on_epoch=stop_after_2)
    assert (tmp_path / "part" / "last.pt").exists()
    resumed = Trainer(graph, cfg, tmp_path / "part")
    resumed.fit(resume=True)
    assert resumed.epoch == 4
    for (k, a), (_, b) in zip(full.model.state_dict().items(), resumed.model.state_dict().items()):
        assert torch.equal(a, b), k
    assert [r["loss"] for r in full.history] == [r["loss"] for r in resumed.history]


def test_resume_from_a_save_made_every_few_epochs_is_still_bit_identical(graph, tmp_path):
    cfg = tiny(epochs=6, checkpoint_every=2, neg=NegConfig(strategy="contra", alpha=0.5, schedule="curriculum", ramp_epochs=3))
    full = Trainer(graph, cfg, tmp_path / "full")
    full.fit()

    class Boom(Exception):
        pass

    def stop_after_3(row):
        if row["epoch"] == 3:
            raise Boom

    part = Trainer(graph, cfg, tmp_path / "part")
    with pytest.raises(Boom):
        part.fit(on_epoch=stop_after_3)
    assert torch.load(tmp_path / "part" / "last.pt", weights_only=False)["epoch"] == 2  # epoch 3 was not saved: two epochs of work are redone
    resumed = Trainer(graph, cfg, tmp_path / "part")
    resumed.fit(resume=True)
    assert resumed.epoch == 6
    for (k, a), (_, b) in zip(full.model.state_dict().items(), resumed.model.state_dict().items()):
        assert torch.equal(a, b), k
    assert [r["loss"] for r in full.history] == [r["loss"] for r in resumed.history]


def test_each_epoch_says_where_its_time_went_and_saves_only_when_due(graph, tmp_path):
    tr = Trainer(graph, tiny(epochs=5, eval_every=2, checkpoint_every=2), tmp_path / "c")
    saves = []
    real = tr.save_checkpoint
    tr.save_checkpoint = lambda: (saves.append(tr.epoch), real())[1]
    tr.fit()
    assert saves == [2, 4, 5]  # every second epoch, and the last one
    for r in tr.history:
        assert r["seconds"] > 0 and r["eval_seconds"] >= 0 and r["save_seconds"] >= 0


def test_checkpoint_holds_optimizer_scheduler_and_rng(graph, tmp_path):
    Trainer(graph, tiny(epochs=2), tmp_path / "c").fit()
    s = torch.load(tmp_path / "c" / "last.pt", weights_only=False)
    assert {"model", "opt", "sched", "rng", "sampler", "epoch", "history"} <= set(s)
    assert {"torch", "numpy", "python"} <= set(s["rng"]) and s["sched"] is not None


def test_early_stopping_uses_validation_ranking_metric_not_loss(graph, tmp_path):
    cfg = tiny(epochs=20, patience=2, eval_every=1, min_delta=10.0)  # nothing can ever beat the first eval by 10
    res = Trainer(graph, cfg, tmp_path / "es").fit()
    assert res["epochs_run"] == 1 + 2 and res["best"]["epoch"] == 1


def test_pareto_dominance():
    a, b = {"hits": 0.2, "auroc": 0.6}, {"hits": 0.1, "auroc": 0.5}
    assert _dominates(a, b) and not _dominates(b, a)
    assert not _dominates(a, {"hits": 0.3, "auroc": 0.4}) and not _dominates(a, a)


def test_pareto_front_files_pruned(graph, tmp_path):
    Trainer(graph, tiny(epochs=4), tmp_path / "p").fit()
    files = sorted((tmp_path / "p" / "pareto").glob("*.pt"))
    assert files  # at least the first evaluation is non-dominated


def test_complex_trains_and_scores(graph, tmp_path):
    res = Trainer(graph, tiny(model="complex", loss="margin", margin=1.0), tmp_path / "cx").fit()
    assert res["n_params"] > 0 and "test" in res["metrics"]


def test_with_helper_updates_nested_neg_config():
    c = with_(TrainConfig(), epochs=5, neg_strategy="contra", neg_alpha=0.15)
    assert c.epochs == 5 and c.neg.strategy == "contra" and c.neg.alpha == 0.15


# ----------------------------------------------------------------------------- heads


def test_inference_heads(graph):
    model = models.RotatE(graph.n_entities, graph.n_relations, 6)
    ev = H.make_eval_set(graph.labels, graph.matched, graph.split_name, "val")
    dis = ev.diseases[:2]
    ind = score_partition(model, graph, ev, "ind", diseases=dis)
    diff = score_partition(model, graph, ev, "diff", diseases=dis)
    dual = score_partition(model, graph, ev, "dual", diseases=dis)
    d = dis[0]
    drugs = sorted(ind[d])
    ids = torch.tensor([graph.entity2id[x] for x in drugs])
    con = model.score_drugs(ids, graph.rel_contra, graph.entity2id[d])
    assert np.allclose([diff[d][x] for x in drugs], [ind[d][x] - float(c) for x, c in zip(drugs, con)], atol=1e-5)
    # dual = difference of per-relation log-softmax, so it is invariant to a constant shift of either head
    assert set(dual[d]) == set(ind[d])
    lse = torch.logsumexp(model.score_drugs(ids, graph.rel_ind, graph.entity2id[d]), 0) - torch.logsumexp(con, 0)
    assert np.allclose([dual[d][x] for x in drugs], [diff[d][x] - float(lse) for x in drugs], atol=1e-4)


def test_unscorable_drugs_are_omitted_not_zeroed(graph):
    model = models.RotatE(graph.n_entities, graph.n_relations, 4)
    ev = H.make_eval_set(graph.labels, graph.matched, graph.split_name, "test")
    s = score_partition(model, graph, ev, "ind")
    scored = {d for v in s.values() for d in v}
    assert scored <= graph.scorable_drugs
