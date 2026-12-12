"""Decision metrics for one label and patient group."""

import numpy as np
import pytest

from compress_ecg.audit import flip_rate, sensitivity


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
