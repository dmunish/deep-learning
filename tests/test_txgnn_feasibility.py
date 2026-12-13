import json
import pickle
import polars as pl

from src.models.txgnn.check_feasibility import (
    compute_primekg_optimuskg_coverage,
    expand_primekg_disease_id,
    extract_drugbank_ids_from_props,
    extract_first_disease_scores_from_pickle_prefix,
    extract_mondo_ids_from_props,
    normalize_name,
)


def test_expand_primekg_disease_id_handles_grouped_and_float_codes():
    assert expand_primekg_disease_id("8099_12497_12498") == {
        "MONDO_0008099",
        "MONDO_0012497",
        "MONDO_0012498",
    }
    assert expand_primekg_disease_id("1.0") == {"MONDO_0000001"}
    assert expand_primekg_disease_id("MONDO:0005180") == {"MONDO_0005180"}


def test_extract_ids_from_optimuskg_properties():
    drg_props = {
        "name": "Levodopa",
        "accession_numbers": ["DB01235", "CHEMBL1009"],
        "source_ids": {"drugbank": "db01235"},
    }
    assert extract_drugbank_ids_from_props("CHEMBL1009", drg_props) == {"DB01235"}

    dis_props = {
        "name": "Parkinson disease",
        "concept_ids": ["MONDO:0005180", "DOID:14330"],
    }
    assert extract_mondo_ids_from_props("MONDO_0005180", dis_props) == {"MONDO_0005180"}


def test_extract_first_disease_scores_from_synthetic_pickle():
    payload = {
        "prediction": {
            "1.0": {"DB00001": 1.25, "DB00002": -0.75},
            "2.0": {"DB00001": 0.10, "DB00002": 0.20},
        }
    }
    raw = pickle.dumps(payload, protocol=4)
    dis_id, scores = extract_first_disease_scores_from_pickle_prefix(raw)
    assert dis_id == "1.0"
    assert scores["DB00001"] == 1.25
    assert scores["DB00002"] == -0.75


def test_compute_primekg_optimuskg_coverage_synthetic():
    name_mapping = {
        "id2name_drug": {"DB00001": "Levodopa", "DB00002": "Haloperidol"},
        "id2name_disease": {"5180_9999": "Parkinson disease", "1234": "Asthma"},
    }
    drg_df = pl.DataFrame(
        [
            {"id": "CHEMBL1", "label": "DRG", "properties": json.dumps({"name": "L-DOPA", "accession_numbers": ["DB00001"], "is_approved": True})},
            {"id": "CHEMBL2", "label": "DRG", "properties": json.dumps({"name": "Haloperidol", "is_approved": True})},
            {"id": "CHEMBL3", "label": "DRG", "properties": json.dumps({"name": "ExperimentalCompoundX", "is_approved": False})},
        ]
    )
    dis_df = pl.DataFrame(
        [
            {"id": "MONDO_0005180", "label": "DIS", "properties": json.dumps({"name": "Parkinson's disease"})},
            {"id": "OT_DIS_1", "label": "DIS", "properties": json.dumps({"name": "Asthma"})},
            {"id": "MONDO_9999999", "label": "DIS", "properties": json.dumps({"name": "Unmapped syndrome"})},
        ]
    )
    drg_dis_df = pl.DataFrame(
        [
            {"from": "CHEMBL1", "to": "MONDO_0005180", "relation": "INDICATION"},
            {"from": "CHEMBL2", "to": "MONDO_0005180", "relation": "CONTRAINDICATION"},
        ]
    )

    cov = compute_primekg_optimuskg_coverage(name_mapping, dis_df, drg_df, drg_dis_df)
    assert cov["optimuskg_drugs"]["matched_by_drugbank_id"] == 1
    assert cov["optimuskg_drugs"]["matched_by_name_or_synonym_only"] == 1
    assert cov["optimuskg_drugs"]["coverage_drg_dis_drugs_pct"] == 100.0
    assert cov["optimuskg_diseases"]["eligible_ind_and_con_total"] == 1
    assert cov["optimuskg_diseases"]["coverage_eligible_396_pct"] == 100.0
    assert normalize_name("Parkinson's disease") == "parkinson s disease"
