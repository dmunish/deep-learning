import json
import numpy as np
import polars as pl

from src.safety.crc import (
    LabelIndependentSafetyScorer,
    select_crc_threshold,
)


def test_safety_scorer_ignores_contraindication_edge():
    nodes = pl.DataFrame(
        [
            {"id": "DRG1", "label": "DRG", "properties": json.dumps({"black_box_warning": True, "has_been_withdrawn": False})},
            {"id": "DRG2", "label": "DRG", "properties": json.dumps({"black_box_warning": False, "has_been_withdrawn": False})},
            {"id": "GEN1", "label": "GEN", "properties": json.dumps({"name": "DRD2"})},
            {"id": "DIS1", "label": "DIS", "properties": json.dumps({"name": "Parkinson disease"})},
        ]
    )
    base_edges = pl.DataFrame(
        [
            {"from": "DRG1", "to": "GEN1", "label": "DRG-GEN", "relation": "ANTAGONIST"},
            {"from": "DRG2", "to": "GEN1", "label": "DRG-GEN", "relation": "AGONIST"},
            {"from": "DRG2", "to": "DIS1", "label": "DRG-DIS", "relation": "INDICATION"},
        ]
    )
    edges_with_con = pl.concat(
        [
            base_edges,
            pl.DataFrame([{"from": "DRG1", "to": "DIS1", "label": "DRG-DIS", "relation": "CONTRAINDICATION"}]),
        ]
    )

    s1 = LabelIndependentSafetyScorer(nodes, base_edges)
    s2 = LabelIndependentSafetyScorer(nodes, edges_with_con)
    assert s1.score_pair("DIS1", "DRG1") == s2.score_pair("DIS1", "DRG1")
    assert s1.score_pair("DIS1", "DRG1") > s1.score_pair("DIS1", "DRG2")


def test_crc_holds_alpha_over_repeated_synthetic_splits():
    """Verify M14 Done-when criterion: CRC expected test loss <= alpha across 200 random splits."""
    rng = np.random.default_rng(42)
    lambdas = [round(x, 2) for x in np.linspace(0.0, 1.0, 21)]
    n_total = 400
    n_cal = 200
    alpha = 0.10

    # Generate monotone non-decreasing loss curves L_i(lam) in [0, 1] per synthetic disease
    base_risk = rng.uniform(0.0, 0.5, size=n_total)
    loss_matrix = np.zeros((n_total, len(lambdas)), dtype=np.float64)
    for j, lam in enumerate(lambdas):
        # Larger lam -> less filtering -> higher Harm@10
        noise = rng.uniform(-0.02, 0.02, size=n_total)
        loss_matrix[:, j] = np.clip(base_risk * (0.2 + 0.8 * lam) + noise, 0.0, 1.0)
    # Enforce monotonicity in lam
    loss_matrix = np.maximum.accumulate(loss_matrix, axis=1)

    test_losses = []
    for _ in range(200):
        perm = rng.permutation(n_total)
        cal_idx, test_idx = perm[:n_cal], perm[n_cal:]
        cal_dict = {lam: loss_matrix[cal_idx, j].tolist() for j, lam in enumerate(lambdas)}
        lam_star = select_crc_threshold(cal_dict, alpha=alpha, loss_bound=1.0)
        j_star = lambdas.index(lam_star)
        test_losses.append(float(np.mean(loss_matrix[test_idx, j_star])))

    # CRC guarantees E[test_loss] <= alpha
    assert float(np.mean(test_losses)) <= alpha
    assert float(np.mean([t <= alpha for t in test_losses])) >= 0.95
