import polars as pl
import pytest

from polarity.data import source_coverage as S

NODES = pl.DataFrame({
    "id": ["CHEMBL1", "CHEMBL2", "CHEMBL3", "MONDO_1", "MONDO_2", "MONDO_3"],
    "label": ["DRG", "DRG", "DRG", "DIS", "DIS", "DIS"],
    "properties": ['{"name": "aspirin"}', '{"name": "bupropion"}', '{"name": "cisplatin", "has_been_withdrawn": true}',
                   '{"name": "headache"}', '{"name": "seizure"}', '{"name": "asthma"}'],
})
LABELS = pl.DataFrame({
    "drug_id": ["CHEMBL1", "CHEMBL2", "CHEMBL2"], "disease_id": ["MONDO_1", "MONDO_2", "MONDO_3"],
    "tier": ["indication", "contraindication_abs", "indication"], "source": ["OPTIMUSKG"] * 3})


def test_pair_overlap_counts_baseline_new_and_new_on_known_ids():
    mapped = pl.DataFrame({"drug_id": ["CHEMBL2", "CHEMBL1", "CHEMBL3"], "disease_id": ["MONDO_2", "MONDO_2", "MONDO_3"],
                           "tier": ["contraindication_rel"] * 3, "source": ["X"] * 3})
    r = S._pair_overlap(mapped, LABELS)
    assert r["unique_pairs"] == 3 and r["pairs_already_in_baseline"] == 1 and r["new_pairs"] == 2
    assert r["baseline_tier_of_those_pairs"] == {"contraindication_abs": 1}
    assert r["new_pairs_on_baseline_drugs"] == 1  # CHEMBL1/MONDO_2; CHEMBL3 has no baseline label
    assert r["new_pairs_on_baseline_drugs_and_diseases"] == 1


@pytest.mark.parametrize("r,word", [
    ({"kind": "drug-disease pairs", "shares_upstream_with_optimuskg": True}, "audit only"),
    ({"kind": "drug-disease pairs", "shares_upstream_with_optimuskg": False, "share_of_rows_that_link": 0.3}, "fewer than half"),
    ({"kind": "drug-disease pairs", "shares_upstream_with_optimuskg": False, "share_of_rows_that_link": 0.6,
      "new_pairs_on_baseline_drugs_and_diseases": 0}, "adds no pair"),
    ({"kind": "drug-disease pairs", "shares_upstream_with_optimuskg": False, "share_of_rows_that_link": 0.6,
      "new_pairs_on_baseline_drugs_and_diseases": 5}, "include as an evaluation tier"),
    ({"kind": "drug classes", "baseline_drugs_with_a_code": 3934}, "include"),
    ({"kind": "drug classes", "baseline_drugs_with_a_code": 10}, "leave out"),
])
def test_suggestion_follows_the_q2_rule(r, word):
    assert word in S.suggest("x", r)


def test_end_to_end_on_a_tiny_release(tmp_path):
    sub = tmp_path / "sub"
    sub.mkdir()
    NODES.write_parquet(sub / "nodes.parquet")
    pl.DataFrame({"source": ["CHEMBL2"], "target": ["MONDO_2"], "relation": ["CONTRAINDICATION"],
                  "properties": ['{"sources": {"direct": ["DRUG_CENTRAL"]}}']}).write_parquet(sub / "edges.parquet")
    bench = tmp_path / "pilot"
    bench.mkdir()
    LABELS.write_parquet(bench / "labels_safety.parquet")
    ext = tmp_path / "ext"
    ext.mkdir()
    pl.DataFrame({"drug_name": ["aspirin", "bupropion", "unknown"], "disease_name": ["seizure", "seizure", "asthma"]}).write_csv(ext / "sidekick.csv")
    pl.DataFrame({"drug_chembl": ["CHEMBL3", "CHEMBL9"], "warning_country": ["x", "y"]}).write_csv(ext / "withdrawn.csv")
    pl.DataFrame({"drug_chembl": ["CHEMBL1"], "atc_code": ["N02BA01"]}).write_csv(ext / "atc.csv")
    res = S.run(bench, sub, ext, tmp_path / "out")
    sk = res["sources"]["sidekick"]
    assert sk["input_rows"] == 3 and sk["mapped"] == 2 and sk["unmapped_drug"] == 1
    assert sk["pairs_already_in_baseline"] == 1 and sk["new_pairs"] == 1 and sk["agreement_preview_for_D6"]["n_agree"] == 1
    wd = res["sources"]["withdrawn"]
    assert wd["in_graph"] == 1 and wd["new_withdrawn_drugs"] == 0 and wd["share_of_optimuskg_flags_found_in_source"] == 1.0
    assert wd["shares_upstream_with_optimuskg"] is True
    assert res["sources"]["atc"]["baseline_drugs_with_a_code"] == 1
    assert (tmp_path / "out" / "source_coverage.json").exists()
