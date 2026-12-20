import polars as pl

from src.v2.benchmark import label_audit as L


def test_wilson_interval_contains_estimate():
    lo, hi = L.wilson(30, 100)
    assert lo < 0.3 < hi and L.wilson(0, 0) is None


def test_agreement_conditions_on_drug_coverage():
    labels = pl.DataFrame({"drug_id": ["a", "a", "b", "c"], "disease_id": ["x", "y", "x", "x"], "tier": ["contraindication_abs"] * 4})
    ref = pl.DataFrame({"drug_id": ["a", "b"], "disease_id": ["x", "z"]})
    r = L.agreement(labels, ref, ["contraindication_abs"])
    # c is not covered by the reference, so it is excluded from the denominator
    assert (r["n_pairs"], r["n_drug_covered"], r["n_agree"]) == (4, 3, 1)


def test_review_sample_is_seeded_and_blank():
    labels = pl.DataFrame({"drug_id": [f"d{i}" for i in range(10)], "disease_id": ["x"] * 10, "tier": ["indication"] * 10, "source": ["S"] * 10})
    nodes = pl.DataFrame({"id": ["d1", "x"], "properties": ['{"name": "Aspirin"}', '{"name": "Pain"}']})
    a, b = L.review_sample(labels, nodes, 4, 1), L.review_sample(labels, nodes, 4, 1)
    assert a.equals(b) and a.height == 4 and set(a["verdict"]) == {""}


def test_provenance_and_flag_agreement():
    edges = pl.DataFrame({"relation": ["CONTRAINDICATION", "CONTRAINDICATION", "INDICATION"],
                          "properties": ['{"sources":{"direct":["DRUG_CENTRAL"]}}'] * 2 + ['{"sources":{"direct":["A","B"]}}']})
    assert L.provenance(edges) == {"INDICATION": {"A": 1, "B": 1}, "CONTRAINDICATION": {"DRUG_CENTRAL": 2}}
    nodes = pl.DataFrame({"id": ["C1", "C2", "C3"], "label": ["DRG"] * 3,
                          "properties": ['{"has_been_withdrawn": true}', '{"has_been_withdrawn": true}', "{}"]})
    ot = pl.DataFrame({"chemblIds": [["C1"], ["C3"], ["C9"]], "warningType": ["Withdrawn"] * 3})
    r = L.flag_agreement(nodes, ot)["withdrawn"]
    assert (r["optimuskg"], r["open_targets_in_optimuskg"], r["both"]) == (2, 2, 1)  # C9 is not an OptimusKG drug
