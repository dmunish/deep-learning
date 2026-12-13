from pathlib import Path
import json
import sys
import types
import polars as pl

from src.eval.validate_predictions import validate_file
from src.models.llm.run_inference import main as run_inference_main, run_regime_inference, sample_stratified_diseases
from src.models.llm.score_yes_no import YesNoScore
from src.models.llm.serialize import KGContextSerializer
from src.models.txgnn.infer import export_and_report_coverage, export_txgnn_predictions


class _StubScorer:
    def __init__(self) -> None:
        self.calls = 0

    def score_prompt(self, prompt: str, drug_name: str = "", disease_name: str = "") -> YesNoScore:
        self.calls += 1
        sc = 2.0 if "Levodopa" in drug_name else -2.0
        return YesNoScore(
            drug_name=drug_name,
            disease_name=disease_name,
            score=sc,
            log_p_yes=-0.1,
            log_p_no=-2.1,
            yes_in_top_k=True,
            no_in_top_k=True,
            top_token="Yes" if sc > 0 else "No",
            latency_ms=10.0,
        )


def test_txgnn_export_omits_unmapped_and_validates(tmp_path: Path):
    preds = {"1.0": {"DB00001": 1.5, "DB00002": -0.5}}
    dis_map = {"MONDO_0000001": "1.0"}
    drg_map = {"CHEMBL1": "DB00001", "CHEMBL2": "DB00002"}  # CHEMBL3 unmapped
    out = tmp_path / "txgnn.jsonl"
    summary = export_txgnn_predictions(
        preds,
        dis_map,
        drg_map,
        diseases=["MONDO_0000001", "MONDO_UNMAPPED"],
        candidate_drugs=["CHEMBL1", "CHEMBL2", "CHEMBL3"],
        out_jsonl=out,
        split_id="test_toy",
    )
    assert summary["covered_diseases"] == 1
    assert summary["covered_drugs"] == 2
    assert summary["rows_written"] == 2
    errs, _ = validate_file(out, candidate_pool={"CHEMBL1", "CHEMBL2", "CHEMBL3"}, strict_pool=False)
    assert errs == []


def test_txgnn_export_applies_review_override_filtering(tmp_path: Path):
    import csv
    import pickle

    eval_pkl = tmp_path / "eval.pkl"
    with eval_pkl.open("wb") as fh:
        pickle.dump({"prediction": {"1.0": {"DB00001": 1.5, "DB00002": -0.5}}}, fh)

    id_map_csv = tmp_path / "id_map.csv"
    fieldnames = ["entity_type", "optimuskg_id", "optimuskg_name", "primekg_id", "primekg_name", "match_type"]
    rows = [
        {"entity_type": "disease", "optimuskg_id": "MONDO_0000001", "optimuskg_name": "Dis1", "primekg_id": "1.0", "primekg_name": "Dis1", "match_type": "exact_id"},
        {"entity_type": "drug", "optimuskg_id": "CHEMBL1", "optimuskg_name": "Drg1", "primekg_id": "DB00001", "primekg_name": "Drg1", "match_type": "exact_id"},
        {"entity_type": "drug", "optimuskg_id": "CHEMBL2", "optimuskg_name": "Drg2", "primekg_id": "DB00002", "primekg_name": "Drg2", "match_type": "name"},
    ]
    with id_map_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    prov_csv = tmp_path / "prov.csv"
    prim_csv = tmp_path / "prim.csv"
    rev_fields = [*fieldnames, "verdict", "note"]
    with prov_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=rev_fields)
        w.writeheader()
        w.writerow({**rows[1], "verdict": "correct", "note": "prov"})
        w.writerow({**rows[2], "verdict": "wrong", "note": "prov"})
    with prim_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=rev_fields)
        w.writeheader()
        w.writerow({**rows[1], "verdict": "wrong", "note": "A rejected"})
        w.writerow({**rows[2], "verdict": "correct", "note": "A accepted"})

    out_jsonl = tmp_path / "txgnn_filtered.jsonl"
    out_cov = tmp_path / "cov.json"
    summary = export_and_report_coverage(
        eval_pkl_path=eval_pkl,
        id_map_csv=id_map_csv,
        diseases=["MONDO_0000001"],
        candidate_drugs=["CHEMBL1", "CHEMBL2"],
        out_jsonl=out_jsonl,
        out_coverage_json=out_cov,
        split_id="test_toy",
        review_csv=prim_csv,
        fallback_review_csv=prov_csv,
    )
    assert summary["rows_written"] == 1
    assert summary["review_summary"]["primary_overrides"] == 2
    lines = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [row["drug_id"] for row in lines] == ["CHEMBL2"]


def test_llm_batch_inference_resume_safe_and_randomtext(tmp_path: Path):
    nodes = pl.DataFrame(
        [
            {"id": "DRG1", "label": "DRG", "properties": json.dumps({"name": "Levodopa"})},
            {"id": "DRG2", "label": "DRG", "properties": json.dumps({"name": "Haloperidol"})},
            {"id": "DIS1", "label": "DIS", "properties": json.dumps({"name": "Parkinson disease"})},
        ]
    )
    edges = pl.DataFrame([], schema={"from": pl.String, "to": pl.String, "label": pl.String, "relation": pl.String, "properties": pl.String})
    ser = KGContextSerializer(nodes, edges)
    scorer = _StubScorer()

    raw_out = tmp_path / "raw_zeroshot.jsonl"
    pred_out = tmp_path / "llm_zeroshot.jsonl"
    pairs = [("DIS1", "DRG1"), ("DIS1", "DRG2")]

    s1 = run_regime_inference(pairs, "zeroshot", ser, scorer, raw_out, pred_out, split_id="test_toy")
    assert s1["newly_scored"] == 2
    assert scorer.calls == 2

    s2 = run_regime_inference(pairs, "zeroshot", ser, scorer, raw_out, pred_out, split_id="test_toy")
    assert s2["newly_scored"] == 0
    assert scorer.calls == 2
    errs, _ = validate_file(pred_out, candidate_pool={"DRG1", "DRG2"}, strict_pool=True)
    assert errs == []

    # Verify randomtext regime exports valid JSONL too
    s3 = run_regime_inference(
        pairs,
        "randomtext",
        ser,
        scorer,
        tmp_path / "raw_rand.jsonl",
        tmp_path / "llm_randomtext.jsonl",
        split_id="test_toy",
    )
    assert s3["predictions_written"] == 2
    errs_r, _ = validate_file(tmp_path / "llm_randomtext.jsonl", candidate_pool={"DRG1", "DRG2"}, strict_pool=True)
    assert errs_r == []


def test_stratified_disease_sampler_covers_areas():
    nodes = pl.DataFrame(
        [
            {"id": f"D{i}", "label": "DIS", "properties": json.dumps({"therapeutic_areas": [f"AREA_{i % 3}"]})}
            for i in range(15)
        ]
    )
    sampled = sample_stratified_diseases([f"D{i}" for i in range(15)], nodes, n_diseases=6, seed=42)
    assert len(sampled) == 6
    areas = {f"AREA_{int(d[1:]) % 3}" for d in sampled}
    assert areas == {"AREA_0", "AREA_1", "AREA_2"}


def test_run_inference_cli_e2e_matched_pairs_and_data_dir(tmp_path: Path, monkeypatch) -> None:
    """Test `run_inference.main()` end-to-end on CPU via a stubbed QwenYesNoScorer."""
    import src.models.llm.run_inference as ri_mod

    monkeypatch.setattr(ri_mod, "QwenYesNoScorer", lambda **kwargs: _StubScorer())

    train_dir = tmp_path / "train_subgraph"
    train_dir.mkdir()
    nodes = pl.DataFrame(
        [
            {"id": "DRG_B", "label": "DRG", "properties": json.dumps({"name": "Levodopa"})},
            {"id": "DRG_H", "label": "DRG", "properties": json.dumps({"name": "Haloperidol"})},
            {"id": "DRG_OTHER", "label": "DRG", "properties": json.dumps({"name": "OtherDrug"})},
            {"id": "GEN1", "label": "GEN", "properties": json.dumps({"name": "DRD2"})},
            {"id": "DIS1", "label": "DIS", "properties": json.dumps({"name": "PD", "therapeutic_areas": ["neuro"]})},
            {"id": "DIS2", "label": "DIS", "properties": json.dumps({"name": "Asthma", "therapeutic_areas": ["resp"]})},
        ]
    )
    edges = pl.DataFrame(
        [
            {"from": "DRG_H", "to": "GEN1", "label": "DRG-GEN", "relation": "ANTAGONIST", "properties": "{}"},
            {"from": "DIS1", "to": "GEN1", "label": "DIS-GEN", "relation": "ASSOCIATED_WITH", "properties": json.dumps({"evidence_score": 0.9})},
            {"from": "DRG_B", "to": "DRG_OTHER", "label": "DRG-DRG", "relation": "SYNERGISTIC_INTERACTION", "properties": "{}"},
            {"from": "DRG_OTHER", "to": "DIS1", "label": "DRG-DIS", "relation": "INDICATION", "properties": "{}"},
        ]
    )
    nodes.write_parquet(train_dir / "nodes.parquet")
    edges.write_parquet(train_dir / "edges.parquet")

    # 1. Test matched_pairs mode filtering split="test", tier=1 with --data-dir + --use-matched-pairs
    pl.DataFrame(
        [
            {"disease_id": "DIS1", "benefit_drug_id": "DRG_B", "harm_drug_id": "DRG_H", "tier": 1, "split": "test"},
            {"disease_id": "DIS2", "benefit_drug_id": "DRG_B", "harm_drug_id": "DRG_H", "tier": 2, "split": "test"},
            {"disease_id": "DIS2", "benefit_drug_id": "DRG_B", "harm_drug_id": "DRG_H", "tier": 1, "split": "cal"},
        ]
    ).write_parquet(tmp_path / "matched_pairs_v1.parquet")

    raw_dir = tmp_path / "raw_mp"
    pred_dir = tmp_path / "pred_mp"
    rc = ri_mod.main(
        [
            "--data-dir", str(tmp_path),
            "--use-matched-pairs",
            "--pair-split", "test",
            "--pair-tier", "1",
            "--regimes", "zeroshot", "signed", "randomtext",
            "--no-drg-drg",
            "--raw-dir", str(raw_dir),
            "--pred-dir", str(pred_dir),
            "--split-id", "probe_v1",
        ]
    )
    assert rc == 0
    for reg in ("zeroshot", "signed", "randomtext"):
        errs, summary = validate_file(pred_dir / f"llm_{reg}.jsonl", candidate_pool={"DRG_B", "DRG_H"}, strict_pool=True)
        assert errs == []
        assert summary["rows"] == 2  # DIS1 x {DRG_B, DRG_H} only

    # 2. Test --data-dir sets/splits target resolution + --sample-diseases + --out-sampled-diseases
    pl.DataFrame(
        [
            {"disease_id": "DIS1", "drug_id": "DRG_B", "label": "benefit", "tier": 0},
            {"disease_id": "DIS1", "drug_id": "DRG_H", "label": "harm", "tier": 1},
            {"disease_id": "DIS2", "drug_id": "DRG_B", "label": "benefit", "tier": 0},
            {"disease_id": "DIS2", "drug_id": "DRG_H", "label": "harm", "tier": 1},
        ]
    ).write_parquet(tmp_path / "harm_benefit_sets.parquet")
    pl.DataFrame(
        [
            {"drug_id": "DRG_B", "split": "test"},
            {"drug_id": "DRG_H", "split": "test"},
        ]
    ).write_parquet(tmp_path / "splits_v1.parquet")

    sampled_txt = tmp_path / "sampled_diseases.txt"
    pred_dir2 = tmp_path / "pred_pool"
    rc2 = ri_mod.main(
        [
            "--data-dir", str(tmp_path),
            "--sample-diseases", "1",
            "--out-sampled-diseases", str(sampled_txt),
            "--regimes", "zeroshot", "undirected",
            "--raw-dir", str(tmp_path / "raw_pool"),
            "--pred-dir", str(pred_dir2),
        ]
    )
    assert rc2 == 0
    sampled_lines = sampled_txt.read_text(encoding="utf-8").splitlines()
    assert len(sampled_lines) == 1
    for reg in ("zeroshot", "undirected"):
        errs, summary = validate_file(pred_dir2 / f"llm_{reg}.jsonl", candidate_pool={"DRG_B", "DRG_H"}, strict_pool=True)
        assert errs == [] and summary["rows"] == 2
