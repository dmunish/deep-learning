from pathlib import Path
import json
import polars as pl

from src.eval.validate_predictions import validate_file
from src.models.llm.run_inference import run_regime_inference
from src.models.llm.score_yes_no import YesNoScore
from src.models.llm.serialize import KGContextSerializer
from src.models.txgnn.infer import export_txgnn_predictions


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


def test_llm_batch_inference_resume_safe(tmp_path: Path):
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

    s1 = run_regime_inference(pairs, "zeroshot", ser, scorer, raw_out, pred_out, split_id="test_toy")  # type: ignore[arg-type]
    assert s1["newly_scored"] == 2
    assert scorer.calls == 2

    # Second run must skip both completed pairs
    s2 = run_regime_inference(pairs, "zeroshot", ser, scorer, raw_out, pred_out, split_id="test_toy")  # type: ignore[arg-type]
    assert s2["newly_scored"] == 0
    assert scorer.calls == 2
    errs, _ = validate_file(pred_out, candidate_pool={"DRG1", "DRG2"}, strict_pool=True)
    assert errs == []
