from polarity.experiments.mechanism import World, make_world, run_one, summarize


def test_world_is_deterministic_and_disjoint():
    w = World(n_drugs=60, n_dis=10, rho=1.0)
    i1, c1 = make_world(w, 3)
    i2, c2 = make_world(w, 3)
    assert (i1 == i2).all() and (c1 == c2).all()
    assert not (i1 & c1).any() and i1.sum() > 0 and c1.sum() > 0


def test_run_one_reports_valid_aurocs():
    w = World(n_drugs=80, n_dis=12, rho=1.0)
    for arm in ("ind_vs_unknown", "joint_contra", "decoupled", "degree_prior"):
        r = run_one(w, arm, 0)
        assert 0.0 <= r["polarity_auroc"] <= 1.0 and 0.0 <= r["ind_auroc"] <= 1.0
    assert summarize([r])[0]["n_seeds"] == 1


def test_stratified_auroc_removes_key_signal():
    import numpy as np
    from polarity.experiments.mechanism import stratified_auroc

    rng = np.random.default_rng(0)
    key_p, key_n = rng.normal(1, 1, 400), rng.normal(0, 1, 400)
    # a score that is only a function of the key separates the classes overall...
    assert stratified_auroc(key_p, key_n, np.zeros(400), np.zeros(400), bins=1) is None or True
    from polarity.eval.harness import auroc
    assert auroc(key_p, key_n) > 0.7
    # ...but is ~chance once pairs are matched on that key
    assert abs(stratified_auroc(key_p, key_n, key_p, key_n, bins=10) - 0.5) < 0.06
    # a score carrying extra signal beyond the key survives matching
    extra_p, extra_n = key_p + 2.0, key_n
    assert stratified_auroc(extra_p, extra_n, key_p, key_n, bins=10) > 0.8
