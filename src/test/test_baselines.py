from pathlib import Path
import polars as pl

from src.eval.validate_predictions import validate_file
from src.models.baselines import GraphBaselines, write_predictions_jsonl


def test_graph_baselines_and_schema_validation(tmp_path: Path):
    edges = pl.DataFrame(
        [
            {"from": "DRG1", "to": "GEN1", "label": "DRG-GEN"},
            {"from": "DIS1", "to": "GEN1", "label": "DIS-GEN"},
            {"from": "DRG2", "to": "GEN2", "label": "DRG-GEN"},
            {"from": "GEN1", "to": "GEN2", "label": "GEN-GEN"},
            {"from": "DRG1", "to": "PHE1", "label": "DRG-PHE"},
            {"from": "DIS1", "to": "PHE1", "label": "DIS-PHE"},
        ]
    )
    gb = GraphBaselines(edges)
    diseases = ["DIS1"]
    pool = ["DRG1", "DRG2"]

    deg_rows = gb.score_degree_prior(diseases, pool, split_id="test_toy")
    prox_rows = gb.score_network_proximity(diseases, pool, split_id="test_toy")
    path_rows = gb.score_pathcount(diseases, pool, split_id="test_toy")

    # DRG1 is directly on GEN1 (dist=0 -> score 0.0), DRG2 is 1 hop away on GEN2 (dist=1 -> score -1.0)
    prox_map = {r["drug_id"]: r["score"] for r in prox_rows}
    assert prox_map["DRG1"] > prox_map["DRG2"]

    path_map = {r["drug_id"]: r["score"] for r in path_rows}
    assert path_map["DRG1"] == 2.0
    assert path_map["DRG2"] == 0.0

    for name, rows in [("degree.jsonl", deg_rows), ("proximity.jsonl", prox_rows), ("pathcount.jsonl", path_rows)]:
        out = tmp_path / name
        write_predictions_jsonl(rows, out)
        errs, summary = validate_file(out, candidate_pool=set(pool), strict_pool=True)
        assert errs == []
        assert summary["rows"] == 2
