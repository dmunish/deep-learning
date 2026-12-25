from polarity.eval.decision_gate import decide


def rows(cell, vals, part_hits=0.30):
    return [{"cell": cell, "seed": s, "hits_at_10": h, "harm_at_10": hm, "sc_within_drug": w, "sc_matched_degree": md,
             "sc_matched_n_ind": None, "polarity_auroc": 0.6} for s, (h, hm, w, md) in zip((42, 43, 44), vals)]


def make(cand_within, cand_hits=0.30):
    base = [(0.30, 0.10, 0.60, 0.55)] * 3
    cand = [(cand_hits, 0.10, w, 0.56) for w in cand_within]
    test = rows("contra_global_static_a0.25", base) + rows("proposed_a0.25_lc1", cand)
    cal = rows("contra_global_static_a0.25", base) + rows("proposed_a0.25_lc1", cand)
    return test, cal


def test_clear_win_is_kept():
    r = decide(*make([0.65, 0.66, 0.64]))
    assert r["verdict"] == "keep_proposed_as_primary"


def test_tie_is_reported_as_negative():
    assert decide(*make([0.60, 0.605, 0.598]))["verdict"] == "report_as_negative_or_partial"


def test_hits_collapse_blocks_a_win():
    assert decide(*make([0.65, 0.66, 0.64], cand_hits=0.20))["verdict"] == "report_as_negative_or_partial"


def test_too_few_seeds_is_inconclusive():
    t, c = make([0.65, 0.66, 0.64])
    t = [r for r in t if r["seed"] != 44]
    assert decide(t, c)["verdict"] == "inconclusive"
