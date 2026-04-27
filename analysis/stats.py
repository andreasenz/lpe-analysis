"""Statistical utilities for paper-quality results."""
import numpy as np
from scipy import stats


def bootstrap_ci(
    stat_fn,
    n: int,
    n_bootstrap: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple:
    """
    Non-parametric bootstrap 95% CI for any scalar statistic.

    stat_fn(indices) must accept a 1-D integer array of sample indices
    (with replacement) and return a scalar.

    Returns (ci_low, ci_high).
    """
    rng = np.random.default_rng(seed)
    samples = np.array([
        stat_fn(rng.integers(0, n, n))
        for _ in range(n_bootstrap)
    ])
    lo = float(np.percentile(samples, 100 * alpha / 2))
    hi = float(np.percentile(samples, 100 * (1 - alpha / 2)))
    return lo, hi


def cohen_d(a, b) -> float:
    """Cohen's d between two paired sample arrays (a = reference, b = treatment)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    diff = a - b
    if diff.std(ddof=1) == 0:
        return 0.0
    return float(diff.mean() / diff.std(ddof=1))


def wilcoxon_test(a, b) -> float:
    """
    Two-sided Wilcoxon signed-rank test p-value for paired samples.
    Returns 1.0 if the arrays are identical (undefined test).
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    diff = a - b
    if np.all(diff == 0):
        return 1.0
    _, p = stats.wilcoxon(diff, alternative="two-sided")
    return float(p)


def bonferroni_correction(p_values: list, alpha: float = 0.05) -> list:
    """Apply Bonferroni correction; return list of booleans (True = significant)."""
    threshold = alpha / len(p_values)
    return [p < threshold for p in p_values]


def effect_size_label(d: float) -> str:
    """Cohen's d interpretation thresholds (Cohen 1988)."""
    d = abs(d)
    if d < 0.2:
        return "negligible"
    if d < 0.5:
        return "small"
    if d < 0.8:
        return "medium"
    return "large"
