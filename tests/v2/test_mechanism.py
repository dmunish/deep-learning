from src.v2.mechanism import World, make_world, run_one, summarize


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
