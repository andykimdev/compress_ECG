"""
Put intervals and significance tests on the final results.

Purpose:
- Redraw patients with replacement, the same draw for every model, so model comparisons are paired.
- Turn the redrawn values into a 95% interval and a two-sided p-value.
- Test whether two groups of training seeds differ, with Welch's t-test.

Special Notes:
- Inputs are plain arrays, so every function runs without files or a GPU.
- Validation and Test hold one ECG per patient, but draws still go by patient key, so the
  functions stay correct for splits with several ECGs per patient.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from scipy import stats

# Percentiles that bound the middle 95 percent of the redrawn values.
INTERVAL = (2.5, 97.5)


def patient_draws(patient_keys: np.ndarray, n_draws: int, seed: int) -> list[np.ndarray]:
    """
    Return row indices for each redraw of the patients, drawn with replacement.

    Args:
        patient_keys: One key per row. Rows with the same key are drawn together.
        n_draws: Number of redraws.
        seed: Seed of the random draws.

    Returns:
        One array of row indices per redraw.

    Raises:
        ValueError: When there are no rows or n_draws is not positive.
    """
    keys = np.asarray(patient_keys)
    if keys.size == 0 or n_draws <= 0:
        raise ValueError("expected at least one row and a positive number of draws")
    unique, inverse = np.unique(keys, return_inverse=True)
    # Rows sorted by patient, so each patient's rows are one contiguous block.
    order = np.argsort(inverse, kind="stable")
    counts = np.bincount(inverse)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_draws):
        picked = rng.integers(0, unique.size, unique.size)
        lengths = counts[picked]
        offsets = np.arange(lengths.sum()) - np.repeat(np.cumsum(lengths) - lengths, lengths)
        draws.append(order[np.repeat(starts[picked], lengths) + offsets])
    return draws


def summarize_draws(estimate: float, drawn: np.ndarray) -> dict:
    """
    Summarize one quantity from its full-sample value and its redrawn values.

    Args:
        estimate: The value on all patients.
        drawn: The value on each redraw. NaN draws, such as a draw with one class, are skipped.

    Returns:
        The estimate, the 95% interval, and a two-sided p-value for the value being zero.
    """
    values = np.asarray(drawn, dtype=float)
    values = values[np.isfinite(values)]
    low, high = np.percentile(values, INTERVAL)
    below, above = np.mean(values <= 0), np.mean(values >= 0)
    p_value = min(1.0, 2 * min(below, above))
    return {"estimate": float(estimate), "ci_low": float(low), "ci_high": float(high),
            "p_value": float(p_value), "n_draws": int(values.size)}


def bootstrap(
    statistic: Callable[[np.ndarray], float], draws: list[np.ndarray], n_rows: int,
) -> tuple[float, np.ndarray]:
    """
    Evaluate a statistic on all rows and on every redraw.

    Args:
        statistic: Takes an array of row indices and returns one number.
        draws: Row indices from patient_draws.
        n_rows: Number of rows in the full sample.

    Returns:
        The full-sample value and one value per redraw.
    """
    estimate = statistic(np.arange(n_rows))
    return estimate, np.array([statistic(rows) for rows in draws])


def welch_test(group_a: list[float], group_b: list[float]) -> dict:
    """
    Compare the means of two groups of seed scores with Welch's t-test.

    Args:
        group_a: One score per seed.
        group_b: One score per seed, from the other group.

    Returns:
        Both means and standard deviations, the difference a minus b, and the two-sided p-value.

    Raises:
        ValueError: When either group has fewer than two seeds.
    """
    a, b = np.asarray(group_a, dtype=float), np.asarray(group_b, dtype=float)
    if a.size < 2 or b.size < 2:
        raise ValueError("each group needs at least two seeds")
    result = stats.ttest_ind(a, b, equal_var=False)
    return {"mean_a": float(a.mean()), "sd_a": float(a.std(ddof=1)), "n_a": int(a.size),
            "mean_b": float(b.mean()), "sd_b": float(b.std(ddof=1)), "n_b": int(b.size),
            "difference": float(a.mean() - b.mean()), "p_value": float(result.pvalue)}


def sign_test(differences: list[float]) -> dict:
    """
    Test whether paired differences lean one way more than chance, ignoring exact ties.

    Args:
        differences: One paired difference per seed.

    Returns:
        How many are below and above zero, and the two-sided binomial p-value.
    """
    values = np.asarray(differences, dtype=float)
    below, above = int(np.sum(values < 0)), int(np.sum(values > 0))
    n = below + above
    p_value = float(stats.binomtest(below, n, 0.5).pvalue) if n else 1.0
    return {"below_zero": below, "above_zero": above, "p_value": p_value}
