"""The per-kind-of-harm split reports the same accuracy as the full test partition when every pair is included."""

from __future__ import annotations

import gzip
import json

import polars as pl
import pytest

from polarity.experiments import per_tier as T


def _write(run_dir, scores):
    run_dir.mkdir(parents=True)
    with gzip.open(run_dir / "preds_test.jsonl.gz", "wt", encoding="utf-8") as f:
        for (dis, drug), v in scores.items():
            f.write(json.dumps({"disease_id": dis, "drug_id": drug, "score": v}) + "\n")


def test_seen_drug_embedding_runs_have_one_seed_and_everything_else_three():
    assert T.seeds_of("warm", "neg_sampling_grid/stage2_warm") == (42,)
    assert T.seeds_of("warm", "twotower") == (42, 43, 44) and T.seeds_of("cold_drug_tanimoto", "neg_sampling_grid/stage2") == (42, 43, 44)


def test_the_models_of_a_split_are_found_by_name_and_the_cold_split_uses_the_language_model_script_list():
    from polarity.experiments import llm_vs_models as L
    assert T.families("cold_drug_tanimoto") is L.FAMILIES
    assert set(T.families("warm")) == {"uniform_joint", "contra_a050", "proposed", "tt_ind_only", "tt_joint_contra", "tt_decoupled"}


def test_accuracy_is_split_by_harm_tier_with_the_overall_row_matching_the_unsplit_one(tmp_path, monkeypatch):
    matched = pl.DataFrame({
        "pair_id": ["p1", "p2", "p3", "p4"], "split_name": ["warm"] * 4, "split_partition": ["test"] * 4,
        "disease_id": ["d1", "d1", "d2", "d3"], "benefit_drug_id": ["A", "B", "A", "C"], "harm_drug_id": ["X", "Y", "Y", "X"],
        "harm_tier": ["withdrawn", "warning_boxed", "withdrawn", "contraindication_abs"],
    })
    bench = tmp_path / "bench"
    bench.mkdir()
    matched.write_parquet(bench / "matched_pairs.parquet")
    monkeypatch.setattr(T.drug_level, "target_counts", lambda b: {"A": 0, "B": 1, "C": 2, "X": 3, "Y": 4})
    monkeypatch.setattr(T.S, "covariates_from_bench", lambda b, s: {d: {"degree": 1.0, "n_ind": 0.0} for d in "ABCXY"})
    monkeypatch.setattr(T, "families", lambda split: {"m": [("runs", "m")]})
    _write(tmp_path / "res" / "runs" / "m_s42", {("d1", "A"): 0.9, ("d1", "X"): 0.1, ("d1", "B"): 0.1, ("d1", "Y"): 0.2, ("d2", "A"): 0.2, ("d2", "Y"): 0.9, ("d3", "C"): 0.5, ("d3", "X"): 0.1})
    monkeypatch.setattr(T, "SEEDS", (42,))
    monkeypatch.setattr(T, "seeds_of", lambda split, folder: (42,))
    res = T.run(bench, tmp_path / "res", splits=("warm",))["splits"]["warm"]
    assert {t: res[t]["pairs"] for t in (*T.TIERS, "all")} == {"contraindication_abs": 1, "contraindication_rel": 0, "withdrawn": 2, "warning_boxed": 1, "all": 4}
    assert res["contraindication_rel"]["scorers"]["m"] is None  # no pairs of that kind: nothing to report
    assert res["contraindication_abs"]["scorers"]["m"]["mean"] == 1.0 and res["withdrawn"]["scorers"]["m"]["mean"] == pytest.approx(0.5)  # d1 right, d2 wrong
    assert res["warning_boxed"]["scorers"]["m"]["mean"] == 0.0  # d1's second pair is the wrong way round
    assert res["all"]["scorers"]["m"]["mean"] == pytest.approx(0.5)  # d1 one of two pairs right (0.5), d2 wrong (0), d3 right (1)
    assert res["all"]["scorers"]["rule_few_targets"]["mean"] == 1.0  # the benefit drug has fewer targets in every pair
    assert res["all"]["scorers"]["rule_no_targets"]["mean"] == pytest.approx((0.75 + 1.0 + 0.5) / 3)  # only A has no target: d1 one right and one tie (0.75); d2 right; d3 tied
