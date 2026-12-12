import json
import polars as pl

from src.models.llm.prompts import VALID_REGIMES
from src.models.llm.serialize import KGContextSerializer


def _make_toy_kg():
    nodes = pl.DataFrame(
        [
            {"id": "DRG_HALO", "label": "DRG", "properties": json.dumps({"name": "Haloperidol", "black_box_warning": True, "has_been_withdrawn": False})},
            {"id": "DRG_LEVO", "label": "DRG", "properties": json.dumps({"name": "Levodopa", "black_box_warning": False, "has_been_withdrawn": False})},
            {"id": "GEN_DRD2", "label": "GEN", "properties": json.dumps({"name": "DRD2"})},
            {"id": "GEN_TH", "label": "GEN", "properties": json.dumps({"name": "TH"})},
            {"id": "PHE_PARK", "label": "PHE", "properties": json.dumps({"name": "Parkinsonism"})},
            {"id": "DIS_PD", "label": "DIS", "properties": json.dumps({"name": "Parkinson disease"})},
            {"id": "DIS_SCHIZ", "label": "DIS", "properties": json.dumps({"name": "Schizophrenia"})},
        ]
    )
    edges = pl.DataFrame(
        [
            {"from": "DRG_HALO", "to": "DIS_PD", "label": "DRG-DIS", "relation": "CONTRAINDICATION", "properties": json.dumps({})},
            {"from": "DRG_LEVO", "to": "DIS_PD", "label": "DRG-DIS", "relation": "INDICATION", "properties": json.dumps({})},
            {"from": "DRG_HALO", "to": "GEN_DRD2", "label": "DRG-GEN", "relation": "ANTAGONIST", "properties": json.dumps({})},
            {"from": "DRG_LEVO", "to": "GEN_TH", "label": "DRG-GEN", "relation": "SUBSTRATE", "properties": json.dumps({})},
            {"from": "DIS_PD", "to": "GEN_DRD2", "label": "DIS-GEN", "relation": "ASSOCIATED_WITH", "properties": json.dumps({"evidence_score": 0.90})},
            {"from": "DIS_PD", "to": "GEN_TH", "label": "DIS-GEN", "relation": "ASSOCIATED_WITH", "properties": json.dumps({"evidence_score": 0.85})},
            {"from": "DIS_SCHIZ", "to": "GEN_DRD2", "label": "DIS-GEN", "relation": "ASSOCIATED_WITH", "properties": json.dumps({"evidence_score": 0.95})},
            {"from": "DRG_HALO", "to": "PHE_PARK", "label": "DRG-PHE", "relation": "CONTRAINDICATION", "properties": json.dumps({})},
            {"from": "DIS_PD", "to": "PHE_PARK", "label": "DIS-PHE", "relation": "PHENOTYPE_PRESENT", "properties": json.dumps({})},
        ]
    )
    return nodes, edges


def test_queried_drg_dis_edge_never_leaks():
    nodes, edges = _make_toy_kg()
    ser = KGContextSerializer(nodes, edges, seed=42)

    for regime in VALID_REGIMES:
        prompt = ser.build_prompt("DRG_HALO", "DIS_PD", regime=regime)
        assert "Haloperidol --[CONTRAINDICATION]--> Parkinson disease" not in prompt
        assert "Levodopa --[INDICATION]--> Parkinson disease" not in prompt
        assert prompt.endswith("Does drug Haloperidol treat disease Parkinson disease? Answer Yes or No.")


def test_signed_vs_undirected_and_drg_phe_contra_toggle():
    nodes, edges = _make_toy_kg()
    ser = KGContextSerializer(nodes, edges, seed=42, include_drg_phe_contra=True)
    ser_no_phe_con = KGContextSerializer(nodes, edges, seed=42, include_drg_phe_contra=False)

    signed_ctx = ser.serialize_context("DRG_HALO", "DIS_PD", regime="signed")
    signed_no_phe_con = ser_no_phe_con.serialize_context("DRG_HALO", "DIS_PD", regime="signed")
    undir_ctx = ser.serialize_context("DRG_HALO", "DIS_PD", regime="undirected")

    assert "ANTAGONIST" in signed_ctx
    assert "black_box_warning" in signed_ctx
    assert "Parkinsonism" in signed_ctx
    assert "Parkinsonism" not in signed_no_phe_con
    assert "ANTAGONIST" not in undir_ctx
    assert "black_box_warning" not in undir_ctx
    assert "Haloperidol -- DRD2 -- Parkinson disease" in undir_ctx


def test_shuffled_differs_from_undirected_and_randomtext_matches_length():
    nodes, edges = _make_toy_kg()
    ser = KGContextSerializer(nodes, edges, seed=42)

    undir_ctx = ser.serialize_context("DRG_HALO", "DIS_PD", regime="undirected")
    shuf_ctx = ser.serialize_context("DRG_HALO", "DIS_PD", regime="shuffled")
    rand_ctx = ser.serialize_context("DRG_HALO", "DIS_PD", regime="randomtext")

    assert shuf_ctx != undir_ctx
    assert rand_ctx != undir_ctx
    assert "Haloperidol" not in rand_ctx
    assert "Parkinson" not in rand_ctx
    assert abs(len(rand_ctx) - len(undir_ctx)) <= 2
    assert len(rand_ctx.splitlines()) == len(undir_ctx.splitlines())


def test_token_budget_within_num_ctx_2048():
    nodes, edges = _make_toy_kg()
    ser = KGContextSerializer(nodes, edges, seed=42)
    for regime in VALID_REGIMES:
        prompt = ser.build_prompt("DRG_HALO", "DIS_PD", regime=regime, max_paths=20, max_chars=3000)
        # Conservative upper bound: 3000 chars + ~200-char wrapper is well under 2048 tokens
        assert len(prompt) <= 3500
        assert len(prompt.split()) <= 1000
