"""Decision metrics and Validation-only recalibration."""

import numpy as np
import pandas as pd
import pytest

from scipy.special import expit

from compress_ecg.audit import (
    cutoff_for_sensitivity, flip_rate, plot_shd_calibration, recalibrate, sensitivity,
)
from compress_ecg.data import LABEL_COLUMNS, SHD_INDEX
from compress_ecg.predictions import PredictionRun


def test_sensitivity_counts_only_positives_and_includes_cutoff():
    labels = np.array([1, 1, 1, 0, 0])
    probs = np.array([0.9, 0.7, 0.6, 0.8, 0.1])
    assert sensitivity(labels, probs, 0.7) == pytest.approx(2 / 3)


def test_flip_rate_counts_both_directions_at_same_cutoff():
    original = np.array([0.7, 0.6, 0.8, 0.1, 0.5])
    compressed = np.array([0.6, 0.7, 0.9, 0.2, 0.5])
    assert flip_rate(original, compressed, 0.7) == pytest.approx(2 / 5)
    assert flip_rate(original, original, 0.7) == 0.0


def test_undefined_metrics_are_distinct_from_zero():
    assert sensitivity([0], [0.9], 0.5) is None
    assert sensitivity([], [], 0.5) is None
    assert sensitivity([1], [0.1], 0.5) == 0.0
    assert flip_rate([], [], 0.5) is None


@pytest.mark.parametrize("metric", [sensitivity, flip_rate])
def test_invalid_inputs_do_not_silently_change_decisions(metric):
    with pytest.raises(ValueError):
        metric([1], [0.3, 0.8], 0.5)
    with pytest.raises(ValueError):
        metric([1], [np.nan], 0.5)
    with pytest.raises(ValueError):
        metric([1], [0.3], 1.1)
    with pytest.raises(ValueError):
        metric([[1]], [[0.3]], 0.5)


def test_sensitivity_rejects_unmasked_missing_labels():
    with pytest.raises(ValueError):
        sensitivity([1, np.nan], [0.9, 0.1], 0.5)


def _run(split, logits, labels):
    logits = np.asarray(logits, dtype=np.float32)
    labels = np.asarray(labels, dtype=float)
    arrays = {
        "logits": logits,
        "probabilities": expit(logits),
        "labels": labels,
        "label_mask": np.isfinite(labels),
        "row_id": np.arange(len(labels)),
    }
    return PredictionRun(arrays, pd.DataFrame(), {"split": split, "model": "student"}, {})


def test_recalibrate_learns_temperature_and_prior_offset_per_label():
    # At logits 0 and 4, observed rates are 1/4 and 3/4 for the first label.
    # The second label has a constant score and 1/4 prevalence.
    val = _run("val", [[0, 0]] * 4 + [[4, 0]] * 4 + [[99, 99]],
               [[1, 1], [0, 0], [0, 0], [0, 0],
                [1, 1], [1, 0], [1, 0], [0, 0], [np.nan, np.nan]])
    test = _run("test", [[0, 0], [2, 0], [4, 0]], [[0, 0]] * 3)
    before = {key: value.copy() for key, value in test.arrays.items()}
    result = recalibrate(val, test)
    np.testing.assert_allclose(result.arrays["probabilities"],
                               [[0.25, 0.25], [0.5, 0.25], [0.75, 0.25]], atol=1e-5)
    np.testing.assert_allclose(result.arrays["probabilities"], expit(result.arrays["logits"]))
    for key, value in before.items():
        np.testing.assert_array_equal(test.arrays[key], value)
        if key not in ("logits", "probabilities"):
            np.testing.assert_array_equal(result.arrays[key], value)
    assert result.metadata is test.metadata
    assert result.manifest == test.manifest
    assert result.metrics == test.metrics

    test.arrays["labels"][:] = 1
    test.arrays["label_mask"][:] = False
    np.testing.assert_array_equal(recalibrate(val, test).arrays["logits"], result.arrays["logits"])


def test_recalibrate_leaves_missing_and_single_class_labels_uncorrected():
    val = _run("val", [[1, 2, 3]], [[np.nan, 0, 1]])
    test = _run("test", [[-1, 0, 1]], [[1, 1, 1]])
    result = recalibrate(val, test)
    np.testing.assert_array_equal(result.arrays["logits"], test.arrays["logits"])
    np.testing.assert_allclose(result.arrays["probabilities"], test.arrays["probabilities"])


def test_recalibrate_rejects_reversed_splits_and_mismatched_models():
    val = _run("val", [[1]], [[1]])
    test = _run("test", [[1]], [[0]])
    with pytest.raises(ValueError, match="val and test"):
        recalibrate(test, val)
    test.manifest["model"] = "teacher"
    with pytest.raises(ValueError, match="same model"):
        recalibrate(val, test)


def test_cutoff_reaches_the_target_sensitivity_at_the_highest_cutoff():
    labels = np.array([1, 1, 1, 1, 0, 0])
    probs = np.array([0.9, 0.8, 0.4, 0.2, 0.7, 0.1])
    cutoff = cutoff_for_sensitivity(labels, probs, 0.75)
    assert cutoff == pytest.approx(0.4)
    assert sensitivity(labels, probs, cutoff) == pytest.approx(0.75)


def test_cutoff_needs_positives_and_a_valid_target():
    with pytest.raises(ValueError):
        cutoff_for_sensitivity([0, 0], [0.2, 0.3], 0.9)
    with pytest.raises(ValueError):
        cutoff_for_sensitivity([1], [0.2], 1.5)


def test_calibration_dots_sit_at_each_bins_mean_predicted_risk():
    # Every SHD probability sits low in its bin, so the bin center and the mean differ.
    probs = np.array([0.01, 0.02, 0.51, 0.52])
    labels = np.zeros((4, len(LABEL_COLUMNS)))
    labels[:, SHD_INDEX] = [0, 0, 1, 1]
    arrays = {
        "logits": np.zeros_like(labels), "labels": labels,
        "probabilities": np.tile(probs[:, None], (1, len(LABEL_COLUMNS))),
        "label_mask": np.ones_like(labels, dtype=bool), "row_id": np.arange(4),
    }
    run = PredictionRun(arrays, pd.DataFrame(), {"split": "val", "model": "student"}, {})

    _, ax = plot_shd_calibration(run, bins=2)

    np.testing.assert_allclose(ax.collections[0].get_offsets()[:, 0], [0.015, 0.515])
