"""Track 0 diagnostics on synthetic inputs (M0.0-M0.4)."""

from __future__ import annotations

import json

import numpy as np
import polars as pl
import pytest

from polarity.experiments import phase1_audit as D


def test_check_artifacts_reports_missing_checkpoints_and_defers_m01(tmp_path):
    (tmp_path / "data" / "ckpt" / "kge" / "rotate_typed_seed42").mkdir(parents=True)
    probe = tmp_path / "results" / "preds" / "probe"
    probe.mkdir(parents=True)
    for r in D.LLM_REGIMES:
        (probe / f"llm_{r}.jsonl").write_text("{}\n")
    rep = D.check_artifacts(tmp_path)
    assert not rep["M0.1_possible_locally"] and rep["M0.3_possible_locally"]
    assert rep["kge_checkpoints"]["rotate_typed_seed42"]["has_trained_model"] is False
    (tmp_path / "data" / "ckpt" / "kge" / "rotate_typed_seed42" / "trained_model.pkl").write_bytes(b"x")
    assert D.check_artifacts(tmp_path)["M0.1_possible_locally"]


def test_degree_prior_unmatched_below_chance_but_stratified_near_chance_when_harm_drugs_are_hubs():
    rng = np.random.default_rng(0)
    degree, benefit, harm = {}, {"d1": set(), "d2": set(), "d3": set()}, {"d1": set(), "d2": set(), "d3": set()}
    for dis in benefit:
        for i in range(30):
            b, h = f"{dis}b{i}", f"{dis}h{i}"
            degree[b] = int(np.exp(rng.uniform(0, np.log(200))))
            degree[h] = int(np.exp(rng.uniform(np.log(5), np.log(1500))))  # harm drugs are better connected
            benefit[dis].add(b)
            harm[dis].add(h)
    pool = set(degree)
    scores = D.degree_prior_scores(pool, benefit, degree)
    r = D.degree_stratified_auroc(scores, benefit, harm, degree)
    assert r["unmatched_auroc"] < 0.35  # degree alone drives the AUROC below chance ...
    assert r["degree_inversion"] > 1.0
    # ... and comparing within degree strata moves it back towards 0.5
    assert abs(r["degree_stratified_auroc"] - 0.5) < abs(r["unmatched_auroc"] - 0.5) - 0.05


def test_stratified_auroc_leaves_a_real_signal_untouched():
    degree = {f"b{i}": i + 1 for i in range(30)} | {f"h{i}": i + 1 for i in range(30)}
    benefit = {"d": {f"b{i}" for i in range(30)}}
    harm = {"d": {f"h{i}" for i in range(30)}}
    scores = {"d": {**{f"b{i}": 1.0 for i in range(30)}, **{f"h{i}": 0.0 for i in range(30)}}}
    r = D.degree_stratified_auroc(scores, benefit, harm, degree)
    assert r["unmatched_auroc"] == 1.0 and r["degree_stratified_auroc"] == 1.0


def _write_probe(path, matched, regime_acc, rng):
    for regime, p_correct in regime_acc.items():
        rows = []
        for dis, b, h in matched.select("disease_id", "benefit_drug_id", "harm_drug_id").iter_rows():
            win = rng.random() < p_correct
            rows += [{"disease_id": dis, "drug_id": b, "score": 1.0 if win else -1.0, "model_name": regime, "split_id": "p"},
                     {"disease_id": dis, "drug_id": h, "score": 0.0, "model_name": regime, "split_id": "p"}]
        (path / f"llm_{regime}.jsonl").write_text("\n".join(json.dumps(r) for r in rows))


def test_paired_probe_differences_detect_planted_effect(tmp_path):
    rng = np.random.default_rng(1)
    matched = pl.DataFrame({"disease_id": [f"D{i % 40}" for i in range(400)], "benefit_drug_id": [f"B{i}" for i in range(400)],
                            "harm_drug_id": [f"H{i}" for i in range(400)]})
    _write_probe(tmp_path, matched, {"zeroshot": 0.6, "undirected": 0.6, "signed": 0.9, "shuffled": 0.6, "randomtext": 0.5}, rng)
    rows = {(r["a"], r["b"]): r for r in D.paired_probe_differences(tmp_path, matched, n_boot=500, n_perm=2000)}
    assert rows[("signed", "shuffled")]["lo"] > 0 and rows[("signed", "shuffled")]["p_bh"] < 0.01
    assert rows[("undirected", "zeroshot")]["lo"] < 0 < rows[("undirected", "zeroshot")]["hi"]


def test_audit_dual_polarity_finds_only_true_conflicts():
    def edge(drug, dis, conflict, rel_assertions, phase=4.0):
        props = {"relation_conflict": conflict, "relation_assertions": rel_assertions, "highest_clinical_trial_phase": phase,
                 "reference_ids": ["r1", "r2"]}
        return (drug, dis, "DRG-DIS", "INDICATION", json.dumps(props))

    both = [{"source": "A", "relation": "INDICATION"}, {"source": "B", "relation": "CONTRAINDICATION"}]
    nodes = pl.DataFrame({"id": ["D1", "D2", "S1", "S2"], "label": ["DRG", "DRG", "DIS", "DIS"],
                          "properties": [json.dumps({"name": "drugA"}), json.dumps({"name": "drugB"}),
                                         json.dumps({"name": "dzA"}), json.dumps({"name": "dzB"})]})
    edges = pl.DataFrame([edge("D1", "S1", True, both), edge("D2", "S2", True, [{"source": "A", "relation": "OFF_LABEL_USE"}]),
                          edge("D2", "S1", False, both)],
                         schema=["from", "to", "label", "relation", "properties"], orient="row")
    df, ex = D.audit_dual_polarity(nodes, edges)
    assert df.height == 1 and df["drug_name"][0] == "drugA" and df["contraindication_sources"][0] == "B"
    assert len(ex) == 1


def test_sign_gap_from_a_real_pykeen_checkpoint(tmp_path):
    """Round-trip through PyKEEN's own save format, the one Phase 1's ``train.py`` wrote."""
    pytest.importorskip("pykeen")
    from pykeen.pipeline import pipeline
    from pykeen.triples import TriplesFactory

    rng = np.random.default_rng(0)
    trip = []
    for i in range(20):
        trip.append((f"B{i}", "DRG-DIS:INDICATION", f"S{i % 4}"))
        trip.append((f"H{i}", "DRG-DIS:CONTRAINDICATION", f"S{i % 4}"))
        trip.append((f"B{i}", "DRG-GEN:TARGETS", f"G{int(rng.integers(5))}"))
    tf = TriplesFactory.from_labeled_triples(np.array(trip, dtype=str))
    res = pipeline(training=tf, testing=tf, model="RotatE", model_kwargs={"embedding_dim": 8},
                   training_kwargs={"num_epochs": 5, "batch_size": 32}, random_seed=0, device="cpu")
    res.save_to_directory(tmp_path / "ck")
    matched = pl.DataFrame({"disease_id": ["S0", "S1"], "benefit_drug_id": ["B0", "B1"], "harm_drug_id": ["H0", "H1"]})
    out = D.sign_gap_from_pykeen(tmp_path / "ck", matched)
    assert out["n_pairs"] == 2 and {"mean_gap_benefit", "mean_gap_harm", "gap_auroc_benefit_vs_harm"} <= set(out)
    # a missing relation is reported, not raised
    bad = D.sign_gap_from_pykeen(tmp_path / "ck", matched, ind="nope")
    assert "error" in bad
