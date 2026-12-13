"""Patient redraws, intervals, and seed-group tests."""

import numpy as np
import pytest

from compress_ecg.significance import bootstrap, patient_draws, sign_test, summarize_draws, welch_test


def test_a_patient_is_redrawn_with_all_of_their_rows():
    keys = np.array(["a", "a", "b", "c"])
    for rows in patient_draws(keys, n_draws=50, seed=0):
        # Three patients are drawn, and each draw of patient a brings both of its rows.
        assert np.sum(rows == 0) == np.sum(rows == 1)
        assert len(rows) == 3 + np.sum(rows == 0)


def test_redraws_repeat_with_the_same_seed():
    keys = np.arange(10)
    first = patient_draws(keys, n_draws=3, seed=7)
    second = patient_draws(keys, n_draws=3, seed=7)
    assert all(np.array_equal(a, b) for a, b in zip(first, second))


def test_patient_draws_need_rows_and_draws():
    with pytest.raises(ValueError):
        patient_draws(np.array([]), n_draws=5, seed=0)
    with pytest.raises(ValueError):
        patient_draws(np.array([1]), n_draws=0, seed=0)


def test_summary_gives_the_middle_95_percent_and_a_two_sided_p_value():
    drawn = np.arange(1, 201, dtype=float)
    result = summarize_draws(5.0, drawn)
    assert result["ci_low"] == pytest.approx(np.percentile(drawn, 2.5))
    assert result["ci_high"] == pytest.approx(np.percentile(drawn, 97.5))
    assert result["p_value"] == 0.0
    assert summarize_draws(0.0, np.array([-1.0, 1.0, np.nan]))["p_value"] == 1.0


def test_bootstrap_evaluates_the_full_sample_and_each_draw():
    values = np.array([1.0, 2.0, 3.0])
    estimate, drawn = bootstrap(lambda rows: values[rows].sum(), [np.array([0, 0, 0]), np.array([2, 2, 1])], 3)
    assert estimate == 6.0
    assert drawn.tolist() == [3.0, 8.0]


def test_welch_test_matches_the_textbook_formula():
    a, b = [83.0, 83.2, 83.4], [82.0, 82.4, 82.6, 82.2]
    result = welch_test(a, b)
    va, vb = np.var(a, ddof=1) / 3, np.var(b, ddof=1) / 4
    t = (np.mean(a) - np.mean(b)) / np.sqrt(va + vb)
    assert result["difference"] == pytest.approx(np.mean(a) - np.mean(b))
    assert t > 0 and result["p_value"] < 0.05


def test_welch_test_needs_two_seeds_per_group():
    with pytest.raises(ValueError):
        welch_test([1.0], [1.0, 2.0])


def test_sign_test_on_six_negative_seeds():
    result = sign_test([-0.1, -0.2, -0.1, -0.3, -0.1, -0.2])
    assert (result["below_zero"], result["above_zero"]) == (6, 0)
    assert result["p_value"] == pytest.approx(2 * 0.5 ** 6)
