from pathlib import Path
import json
import polars as pl

from src.data.check_phenotype_path_leak import normalize_name as leak_checker_normalize_name
from src.data.check_phenotype_path_leak import phenotype_path_flags
from src.models.llm.prompts import VALID_REGIMES
from src.models.llm.serialize import KGContextSerializer, _normalize_name, main as serialize_main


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


def test_dec010_drops_parent_paths_and_renders_interaction_neutrally(tmp_path: Path):
    nodes = pl.DataFrame(
        [
            {"id": "DRG_CHILD", "label": "DRG", "properties": json.dumps({"name": "ChildDrug"})},
            {"id": "DRG_PARENT", "label": "DRG", "properties": json.dumps({"name": "ParentDrug"})},
            {"id": "DRG_OTHER", "label": "DRG", "properties": json.dumps({"name": "OtherDrug"})},
            {"id": "DIS_TARGET", "label": "DIS", "properties": json.dumps({"name": "TargetDisease"})},
        ]
    )
    edges = pl.DataFrame(
        [
            {"from": "DRG_CHILD", "to": "DRG_PARENT", "label": "DRG-DRG", "relation": "PARENT", "properties": "{}"},
            {"from": "DRG_CHILD", "to": "DRG_OTHER", "label": "DRG-DRG", "relation": "SYNERGISTIC_INTERACTION", "properties": "{}"},
            {"from": "DRG_PARENT", "to": "DIS_TARGET", "label": "DRG-DIS", "relation": "INDICATION", "properties": "{}"},
            {"from": "DRG_OTHER", "to": "DIS_TARGET", "label": "DRG-DIS", "relation": "INDICATION", "properties": "{}"},
        ]
    )
    ser = KGContextSerializer(nodes, edges, seed=42)
    signed_ctx = ser.serialize_context("DRG_CHILD", "DIS_TARGET", regime="signed")
    undir_ctx = ser.serialize_context("DRG_CHILD", "DIS_TARGET", regime="undirected")

    assert "ParentDrug" not in signed_ctx
    assert "ParentDrug" not in undir_ctx
    assert "PARENT" not in signed_ctx
    assert "SYNERGISTIC_INTERACTION" not in signed_ctx
    assert "DRUG_INTERACTION" in signed_ctx and "OtherDrug" in signed_ctx

    ser_no_drg_drg = KGContextSerializer(nodes, edges, seed=42, include_drg_drg=False)
    assert ser_no_drg_drg.serialize_context("DRG_CHILD", "DIS_TARGET", regime="signed") == ""

    # Verify serialize CLI exports 5-regime Markdown examples cleanly via --data-dir
    train_dir = tmp_path / "train_subgraph"
    train_dir.mkdir()
    nodes.write_parquet(train_dir / "nodes.parquet")
    edges.write_parquet(train_dir / "edges.parquet")
    pl.DataFrame(
        [{"disease_id": "DIS_TARGET", "benefit_drug_id": "DRG_CHILD", "harm_drug_id": "DRG_OTHER", "tier": 1}]
    ).write_parquet(tmp_path / "matched_pairs_v1.parquet")
    out_md = tmp_path / "prompt_examples.md"
    rc = serialize_main(["--data-dir", str(tmp_path), "--n-examples", "2", "--out-md", str(out_md)])
    assert rc == 0
    md_text = out_md.read_text(encoding="utf-8")
    assert "DRUG_INTERACTION" in md_text and "SYNERGISTIC_INTERACTION" not in md_text and "ParentDrug" not in md_text


def _make_exact_name_kg():
    """Toy KG for DEC-015: one phenotype is the disease itself (different punctuation), two are only related."""
    nodes = pl.DataFrame(
        [
            {"id": "DRG_HALO", "label": "DRG", "properties": json.dumps({"name": "Haloperidol"})},
            {"id": "DRG_LEVO", "label": "DRG", "properties": json.dumps({"name": "Levodopa"})},
            {"id": "DIS_PD", "label": "DIS", "properties": json.dumps({"name": "Parkinson disease"})},
            {"id": "PHE_SAME", "label": "PHE", "properties": json.dumps({"name": "Parkinson-disease"})},
            {"id": "PHE_REL", "label": "PHE", "properties": json.dumps({"name": "Parkinsonism"})},
            {"id": "PHE_SUB", "label": "PHE", "properties": json.dumps({"name": "Parkinson disease type 2"})},
        ]
    )
    rows = [
        ("DRG_HALO", "DIS_PD", "DRG-DIS", "CONTRAINDICATION"),
        ("DRG_HALO", "PHE_SAME", "DRG-PHE", "CONTRAINDICATION"),
        ("DRG_HALO", "PHE_REL", "DRG-PHE", "CONTRAINDICATION"),
        ("DRG_HALO", "PHE_SUB", "DRG-PHE", "CONTRAINDICATION"),
        ("DRG_LEVO", "DIS_PD", "DRG-DIS", "INDICATION"),
        ("DRG_LEVO", "PHE_SAME", "DRG-PHE", "INDICATION"),
        ("DIS_PD", "PHE_SAME", "DIS-PHE", "PHENOTYPE_PRESENT"),
        ("DIS_PD", "PHE_REL", "DIS-PHE", "PHENOTYPE_PRESENT"),
        ("DIS_PD", "PHE_SUB", "DIS-PHE", "PHENOTYPE_PRESENT"),
    ]
    edges = pl.DataFrame(
        [{"from": a, "to": b, "label": lab, "relation": rel, "properties": json.dumps({})} for a, b, lab, rel in rows]
    )
    return nodes, edges


def _path_lines(text: str) -> list[str]:
    return [ln for ln in text.splitlines() if ln.startswith("- ")]


def test_dec015_masks_phenotype_named_like_the_disease_in_every_regime():
    nodes, edges = _make_exact_name_kg()
    masked = KGContextSerializer(nodes, edges, seed=42)
    unmasked = KGContextSerializer(nodes, edges, seed=42, mask_exact_name_phenotype=False)
    assert masked.mask_exact_name_phenotype is True  # on by default

    for regime in ("undirected", "signed"):
        m = masked.serialize_context("DRG_HALO", "DIS_PD", regime=regime)
        o = unmasked.serialize_context("DRG_HALO", "DIS_PD", regime=regime)
        # the control must really contain the exact-name path, otherwise the test proves nothing
        assert len(_path_lines(o)) == 3 and "Parkinson-disease" in o
        assert len(_path_lines(m)) == 2 and "Parkinson-disease" not in m
        # related phenotypes are kept (DEC-015 part 3)
        assert "Parkinsonism" in m and "Parkinson disease type 2" in m

    signed = masked.serialize_context("DRG_HALO", "DIS_PD", regime="signed")
    assert "--[CONTRAINDICATION]--> Parkinsonism <--[PHENOTYPE_PRESENT]-- Parkinson disease" in signed

    # RandomText follows the masked Undirected text, so the length control stays matched
    undir = masked.serialize_context("DRG_HALO", "DIS_PD", regime="undirected")
    rand = masked.serialize_context("DRG_HALO", "DIS_PD", regime="randomtext")
    assert len(rand.splitlines()) == len(undir.splitlines()) == 2

    # Shuffled never prints an exact-name path either (same structural rule as the other regimes)
    for drug in ("DRG_HALO", "DRG_LEVO"):
        assert "Parkinson-disease" not in masked.serialize_context(drug, "DIS_PD", regime="shuffled")


def test_dec015_mask_does_not_depend_on_the_label_or_relation():
    nodes, edges = _make_exact_name_kg()
    masked = KGContextSerializer(nodes, edges, seed=42)
    unmasked = KGContextSerializer(nodes, edges, seed=42, mask_exact_name_phenotype=False)

    # The benefit drug's only phenotype path is also an exact-name path (relation INDICATION): dropped too.
    assert masked.serialize_context("DRG_LEVO", "DIS_PD", regime="signed") == ""
    assert len(_path_lines(unmasked.serialize_context("DRG_LEVO", "DIS_PD", regime="signed"))) == 1

    # The masking never touches the queried DRG-DIS rule: that edge stays out of every regime.
    for ser in (masked, unmasked):
        for regime in VALID_REGIMES:
            prompt = ser.build_prompt("DRG_HALO", "DIS_PD", regime=regime)
            assert not any(ln.endswith("--[CONTRAINDICATION]--> Parkinson disease") for ln in prompt.splitlines())


def test_dec015_mask_agrees_with_the_leak_checker_flags():
    nodes, edges = _make_exact_name_kg()
    pairs = pl.DataFrame({"disease_id": ["DIS_PD", "DIS_PD"], "drug_id": ["DRG_HALO", "DRG_LEVO"]})
    flags = phenotype_path_flags(pairs, edges, nodes, relation="CONTRAINDICATION")
    by_drug = {r["drug_id"]: r["exact_name"] for r in flags.iter_rows(named=True)}
    assert by_drug == {"DRG_HALO": True, "DRG_LEVO": False}  # the checker only counts CONTRAINDICATION paths

    masked = KGContextSerializer(nodes, edges, seed=42)
    unmasked = KGContextSerializer(nodes, edges, seed=42, mask_exact_name_phenotype=False)
    # every pair the checker flags is a pair where masking changes the context
    assert masked.serialize_context("DRG_HALO", "DIS_PD", regime="signed") != unmasked.serialize_context("DRG_HALO", "DIS_PD", regime="signed")


def test_dec015_name_normalization_matches_the_checker_and_ignores_empty_names():
    samples = ["Parkinson disease", "Parkinson-disease", "  PARKINSON   DISEASE ", "type 2 diabetes mellitus", "---", "", None, "Alzheimer's disease"]
    for s in samples:
        assert _normalize_name(s or "") == leak_checker_normalize_name(s)

    nodes = pl.DataFrame(
        [
            {"id": "A", "label": "PHE", "properties": json.dumps({"name": "---"})},
            {"id": "B", "label": "DIS", "properties": json.dumps({"name": "..."})},
        ]
    )
    ser = KGContextSerializer(nodes, pl.DataFrame(schema={"from": pl.Utf8, "to": pl.Utf8, "label": pl.Utf8, "relation": pl.Utf8, "properties": pl.Utf8}))
    assert ser._same_name("A", "B") is False  # both normalize to "", which is not a match
    assert ser._same_name("A", "A") is False


def test_dec015_cli_flag_restores_exact_name_paths(tmp_path: Path):
    nodes, edges = _make_exact_name_kg()
    train_dir = tmp_path / "train_subgraph"
    train_dir.mkdir()
    nodes.write_parquet(train_dir / "nodes.parquet")
    edges.write_parquet(train_dir / "edges.parquet")
    pl.DataFrame(
        [{"disease_id": "DIS_PD", "benefit_drug_id": "DRG_LEVO", "harm_drug_id": "DRG_HALO", "tier": 1}]
    ).write_parquet(tmp_path / "matched_pairs_v1.parquet")

    out_default = tmp_path / "default.md"
    out_open = tmp_path / "open.md"
    base = ["--data-dir", str(tmp_path), "--pairs", "DRG_HALO:DIS_PD"]
    assert serialize_main(base + ["--out-md", str(out_default)]) == 0
    assert serialize_main(base + ["--no-mask-exact-name", "--out-md", str(out_open)]) == 0
    assert "Parkinson-disease" not in out_default.read_text(encoding="utf-8")
    assert "Parkinson-disease" in out_open.read_text(encoding="utf-8")
