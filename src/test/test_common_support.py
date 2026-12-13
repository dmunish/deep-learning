import numpy as np

from src.eval.common_support import disease_means, pair_wins


def test_pair_wins_counts_ties_as_half():
    scores = {("d", "b1"): 2.0, ("d", "h1"): 1.0, ("d", "b2"): 1.0, ("d", "h2"): 1.0, ("d", "b3"): 0.0, ("d", "h3"): 1.0}
    pairs = [("d", "b1", "h1"), ("d", "b2", "h2"), ("d", "b3", "h3")]
    assert list(pair_wins(scores, pairs)) == [1.0, 0.5, 0.0]


def test_disease_means_is_macro_over_diseases():
    w = np.array([1.0, 1.0, 0.0])
    idx = np.array([0, 0, 1])
    assert list(disease_means(w, idx, 2)) == [1.0, 0.0]
