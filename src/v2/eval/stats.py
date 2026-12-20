"""Statistical protocol (M3.2).

* Uncertainty from *test-set sampling*: disease-level percentile bootstrap (``bootstrap_ci``) and
  paired differences (``paired_bootstrap_diff``) over per-disease metric vectors.
* Significance of cross-model differences: paired sign-flip permutation test on per-disease
  differences, with Benjamini-Hochberg correction across the family of comparisons.
* Uncertainty from *training randomness*: across-seed mean +/- SD (``seed_summary``). It is
  reported separately and never bootstrapped over three seeds.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np


def _paired(a: Mapping[str, float], b: Mapping[str, float]) -> tuple[list[str], np.ndarray, np.ndarray]:
    keys = sorted(set(a) & set(b))
    return keys, np.array([a[k] for k in keys], dtype=float), np.array([b[k] for k in keys], dtype=float)


def bootstrap_ci(
    per_disease: Mapping[str, float], *, n_boot: int = 2000, alpha: float = 0.05, seed: int = 42
) -> tuple[float, float, float]:
    """``(mean, lo, hi)`` of the disease-macro mean; resamples diseases with replacement."""
    x = np.array(list(per_disease.values()), dtype=float)
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)
    return float(x.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_bootstrap_diff(
    a: Mapping[str, float], b: Mapping[str, float], *, n_boot: int = 2000, alpha: float = 0.05, seed: int = 42
) -> dict[str, float]:
    """Mean of ``a - b`` over shared diseases with a bootstrap interval."""
    keys, x, y = _paired(a, b)
    if len(keys) == 0:
        return {"diff": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}
    d = x - y
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    return {"diff": float(d.mean()), "lo": float(np.quantile(means, alpha / 2)),
            "hi": float(np.quantile(means, 1 - alpha / 2)), "n": len(keys)}


def paired_permutation_pvalue(
    a: Mapping[str, float], b: Mapping[str, float], *, n_perm: int = 10000, seed: int = 42
) -> float:
    """Two-sided sign-flip permutation test on per-disease differences (exact enumeration if tiny)."""
    keys, x, y = _paired(a, b)
    d = x - y
    n = len(d)
    if n == 0 or np.allclose(d, 0):
        return 1.0
    obs = abs(d.mean())
    if n <= 14:
        signs = ((np.arange(2**n)[:, None] >> np.arange(n)) & 1) * 2 - 1
        perm = np.abs((signs * d).mean(axis=1))
        return float((perm >= obs - 1e-12).mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, n))
    perm = np.abs((signs * d).mean(axis=1))
    return float((1 + (perm >= obs - 1e-12).sum()) / (n_perm + 1))


def benjamini_hochberg(pvalues: Sequence[float]) -> list[float]:
    """BH-adjusted p-values (monotone), same order as the input."""
    p = np.asarray(pvalues, dtype=float)
    m = len(p)
    if m == 0:
        return []
    order = np.argsort(p)
    ranked = p[order] * m / (np.arange(m) + 1)
    adj = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.clip(adj, 0, 1)
    return out.tolist()


def compare_models(
    metric_by_model: Mapping[str, Mapping[str, float]],
    pairs: Sequence[tuple[str, str]],
    *,
    n_boot: int = 2000,
    n_perm: int = 10000,
    seed: int = 42,
) -> list[dict[str, float | str]]:
    """Paired comparisons ``a - b`` for each ``(a, b)`` with BH correction across the family."""
    rows = []
    for a, b in pairs:
        r = paired_bootstrap_diff(metric_by_model[a], metric_by_model[b], n_boot=n_boot, seed=seed)
        r["p"] = paired_permutation_pvalue(metric_by_model[a], metric_by_model[b], n_perm=n_perm, seed=seed)
        r["a"], r["b"] = a, b
        rows.append(r)
    for r, q in zip(rows, benjamini_hochberg([float(r["p"]) for r in rows])):
        r["p_bh"] = q
    return rows


def seed_summary(values_by_seed: Mapping[int, float]) -> dict[str, float]:
    """Across-seed mean and sample SD (``ddof=1``); a single seed yields ``sd = nan``."""
    v = np.array(list(values_by_seed.values()), dtype=float)
    return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else float("nan"), "n_seeds": len(v)}
