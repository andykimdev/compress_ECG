"""
Score every model on accuracy, calibration, and fairness.

Purpose:
- Turn saved prediction runs into one comparison across models.
- Report overall and per patient group results as single values.

Special Notes:
- Owner: Role E.
- Inputs are only saved runs, from predictions.load_run, so no model or GPU is needed.
- Only the aggregate tables and figures written here may be committed.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import roc_auc_score, roc_curve

from .data import AUDIT_COLUMNS, LABEL_COLUMNS, SHD_INDEX
from .predictions import PredictionRun, basic_metrics, load_run


def _flags(probabilities: np.ndarray, threshold: float) -> np.ndarray:
    """Flag one probability per patient at or above the cutoff."""
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")
    probabilities = np.asarray(probabilities)
    if probabilities.ndim != 1 or not np.all((probabilities >= 0) & (probabilities <= 1)):
        raise ValueError("expected a 1D array of probabilities between 0 and 1")
    return probabilities >= threshold


def sensitivity(
    labels: np.ndarray, probabilities: np.ndarray, threshold: float
) -> float | None:
    """Return the fraction of observed positives flagged, or None if there are none.

    Pass one label column with label_mask applied to both arrays. A probability
    equal to the threshold counts as flagged.
    """
    flags = _flags(probabilities, threshold)
    labels = np.asarray(labels)
    if labels.shape != flags.shape or not np.all((labels == 0) | (labels == 1)):
        raise ValueError("expected one binary label per probability")
    positive = labels == 1
    return float(flags[positive].mean()) if positive.any() else None


def flip_rate(
    original_probs: np.ndarray, compressed_probs: np.ndarray, threshold: float
) -> float | None:
    """Return the fraction changing flag in either direction, or None for an empty group.

    Align both runs by row_id before passing one label's probabilities in the
    same patient order. Both runs flag probabilities at or above the threshold.
    """
    original = _flags(original_probs, threshold)
    compressed = _flags(compressed_probs, threshold)
    if original.shape != compressed.shape:
        raise ValueError("original and compressed probabilities must have the same shape")
    return float((original != compressed).mean()) if original.size else None


def cutoff_for_sensitivity(labels: np.ndarray, probabilities: np.ndarray, target: float) -> float:
    """
    Return the highest cutoff whose sensitivity is at least the target.

    Args:
        labels: One binary label per patient, with missing labels already removed.
        probabilities: One predicted probability per patient, in the same order.
        target: The share of positives to flag, between 0 and 1.

    Returns:
        A cutoff such that flagging probabilities at or above it reaches the target.

    Raises:
        ValueError: When the target is outside 0 to 1 or there are no positives.
    """
    if not 0 < target <= 1:
        raise ValueError("target must be above 0 and at most 1")
    labels = np.asarray(labels)
    positives = np.sort(np.asarray(probabilities)[labels == 1])[::-1]
    if positives.size == 0:
        raise ValueError("expected at least one positive label")
    needed = int(np.ceil(target * positives.size))
    return float(positives[needed - 1])


def _adaptive_calibration_error(
    y: np.ndarray,
    probabilities: np.ndarray,
    bins: int = 10,
) -> float | None:
    """Calculate ECE with equal-frequency bins for one label."""
    if bins <= 0:
        raise ValueError("bins must be a positive integer")

    y = np.asarray(y, dtype=float)
    probabilities = np.asarray(probabilities, dtype=float)
    if len(y) == 0:
        return None
    if y.shape != probabilities.shape:
        raise ValueError("labels and probabilities must have the same shape")

    order = np.argsort(probabilities, kind="stable")
    adaptive_bins = np.array_split(order, min(bins, len(order)))
    ece = 0.0
    for indices in adaptive_bins:
        if len(indices) == 0:
            continue
        mean_probability = probabilities[indices].mean()
        observed_frequency = y[indices].mean()
        ece += len(indices) / len(order) * abs(observed_frequency - mean_probability)
    return float(ece)


def adaptive_calibration_error(run: PredictionRun, bins: int = 10) -> float | None:
    """Calculate adaptive-bin expected calibration error for the SHD label.

    The observations are sorted by predicted probability and divided into
    equal-frequency bins. ECE is the sample-weighted mean absolute difference
    between observed frequency and mean predicted probability in each bin.

    Args:
        run: A loaded PredictionRun.
        bins: Maximum number of adaptive probability bins.

    Returns:
        SHD ECE, or None when there are no observed SHD labels.

    Raises:
        ValueError: If bins is not positive.
    """
    mask = run.arrays["label_mask"][:, SHD_INDEX]
    y = run.arrays["labels"][mask, SHD_INDEX]
    probabilities = run.arrays["probabilities"][mask, SHD_INDEX]
    return _adaptive_calibration_error(y, probabilities, bins=bins)


# Common aliases for callers using ECE terminology.
adaptive_ece = adaptive_calibration_error
calculate_adaptive_ece = adaptive_calibration_error
expected_calibration_error = adaptive_calibration_error


def score_arrays(outputs: dict[str, np.ndarray], bins: int = 10) -> dict:
    """Score prediction arrays by label, including adaptive-bin calibration error.

    Args:
        outputs: Arrays with labels, probabilities, and label_mask.
        bins: Maximum number of equal-frequency calibration bins.

    Returns:
        One entry per label with observed and positive counts, AUROC, ECE,
        calibration_error, and Brier score.
    """
    if bins <= 0:
        raise ValueError("bins must be a positive integer")

    basic = basic_metrics(outputs)
    metrics = {}
    for column, name in enumerate(LABEL_COLUMNS):
        mask = outputs["label_mask"][:, column]
        y = outputs["labels"][mask, column]
        probabilities = outputs["probabilities"][mask, column]
        calibration_error = _adaptive_calibration_error(y, probabilities, bins=bins)
        metrics[name] = {
            **basic[name],
            "ece": calibration_error,
            "calibration_error": calibration_error,
        }
    return metrics


score_outputs = score_arrays


def score_run(run: PredictionRun) -> pd.DataFrame:
    """
    Score one run overall.

    Args:
        run: A saved run.

    Returns:
        One row per label with AUROC, calibration error, and Brier score, each as a single
        value.
    """
    label_metrics = score_arrays(run.arrays)
    rows = []
    for name, metric in label_metrics.items():
        rows.append(
            {
                "label": name,
                "n_observed": metric["n_observed"],
                "n_positive": metric["n_positive"],
                "auroc": metric["auroc"],
                "ece": metric["ece"],
                "calibration_error": metric["calibration_error"],
                "brier": metric["brier"],
            }
        )
    return pd.DataFrame(rows)


def score_groups(run: PredictionRun) -> pd.DataFrame:
    """
    Score one run inside each patient group.

    Args:
        run: A saved run, whose metadata holds race and ethnicity, sex, age, and care setting.

    Returns:
        One row per group, with the same metrics as score_run plus the group's positive count.
    """
    rows = []
    outputs = run.arrays

    for subgroup_type in AUDIT_COLUMNS:
        if subgroup_type == "age_at_ecg":
            if subgroup_type not in run.metadata:
                continue
            age_values = pd.to_numeric(run.metadata[subgroup_type], errors="coerce")
            valid = age_values.notna()
            age_width = 10
            band_names = sorted((age_values[valid] // age_width * age_width).unique())
            partitions = []
            for lower in band_names:
                lower = int(lower)
                partitions.append(
                    (
                        f"{lower}-{lower + age_width - 1}",
                        run.metadata.loc[
                            valid & (age_values // age_width * age_width == lower)
                        ],
                    )
                )
        else:
            if subgroup_type not in run.metadata:
                continue
            partitions = list(run.metadata.groupby(subgroup_type))

        for subgroup_name, partition in partitions:
            group_mask = np.isin(outputs["row_id"], partition["row_id"])
            group_outputs = {
                name: value[group_mask]
                for name, value in outputs.items()
                if name != "label_columns"
            }
            metrics = score_arrays(group_outputs)

            for label, metric in metrics.items():
                rows.append(
                    {
                        "subgroup_type": subgroup_type,
                        "subgroup": str(subgroup_name),
                        "label": label,
                        "n_observed": metric["n_observed"],
                        "n_positive": metric["n_positive"],
                        "auroc": metric["auroc"],
                        "ece": metric["ece"],
                        "calibration_error": metric["calibration_error"],
                        "brier": metric["brier"],
                        "group_size": int(group_mask.sum()),
                    }
                )

    return pd.DataFrame(rows)


def aggregate_age_group_metrics(run: PredictionRun, *, age_width: int = 10) -> dict:
    """
    Compute prediction metrics for age bands of a fixed width.

    Args:
        run: A saved run containing predictions and age metadata.
        age_width: Width of each age band in years. The default is 10 years.

    Returns:
        A dictionary keyed by labels such as "20-29", with the basic metrics for
        every label in that age band.

    Raises:
        ValueError: If age_width is not positive or age_at_ecg is unavailable.
    """
    if age_width <= 0:
        raise ValueError("age_width must be a positive integer")
    if "age_at_ecg" not in run.metadata:
        raise ValueError("Prediction run metadata does not contain age_at_ecg")

    outputs = run.arrays
    age_values = pd.to_numeric(run.metadata["age_at_ecg"], errors="coerce")
    valid = age_values.notna()
    age_bands = {}

    for lower in sorted((age_values[valid] // age_width * age_width).unique()):
        lower = int(lower)
        upper = lower + age_width - 1
        band_name = f"{lower}-{upper}"

        band_metadata = run.metadata.loc[
            valid & (age_values // age_width * age_width == lower)
        ]
        band_mask = np.isin(outputs["row_id"], band_metadata["row_id"])
        band_outputs = {
            name: value[band_mask]
            for name, value in outputs.items()
            if name != "label_columns"
        }
        age_bands[band_name] = score_arrays(band_outputs)
        for label_metrics in age_bands[band_name].values():
            label_metrics["group_size"] = int(band_mask.sum())

    return age_bands


def summarize_subgroup_gap(partition_metrics: dict) -> dict:
    """
    Summarize the best and worst SHD-AUROC subgroups.

    Args:
        partition_metrics: Subgroup name to basic_metrics(label -> metric) mapping.

    Returns:
        Best/worst subgroup names and scores, plus absolute and relative percentage gaps.
        None-valued fields are used when no subgroup has a comparable AUROC.
    """
    scored = []
    for subgroup_name, label_metrics in partition_metrics.items():
        auroc = label_metrics[LABEL_COLUMNS[SHD_INDEX]]["auroc"]
        if auroc is not None:
            scored.append((str(subgroup_name), float(auroc)))

    if not scored:
        return {
            "best_subgroup": None,
            "worst_subgroup": None,
            "best_auroc": None,
            "worst_auroc": None,
            "absolute_gap": None,
            "percentage_gap": None,
        }

    worst_name, worst_auroc = min(scored, key=lambda item: item[1])
    best_name, best_auroc = max(scored, key=lambda item: item[1])
    absolute_gap = best_auroc - worst_auroc
    percentage_gap = (absolute_gap / worst_auroc * 100.0) if worst_auroc != 0 else None
    return {
        "best_subgroup": best_name,
        "worst_subgroup": worst_name,
        "best_auroc": best_auroc,
        "worst_auroc": worst_auroc,
        "absolute_gap": absolute_gap,
        "percentage_gap": percentage_gap,
    }


def _fit_calibration(logits: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """Fit inverse temperature and a log-odds offset by binary cross-entropy."""
    if not np.isfinite(logits).all() or not np.isin(labels, [0, 1]).all():
        raise ValueError("Expected finite logits and binary observed labels")
    if np.unique(labels).size < 2:
        # No finite intercept can match an all-positive or all-negative sample.
        return 1.0, 0.0

    def objective(params):
        scale, offset = params
        z = scale * logits + offset
        loss = np.mean(np.logaddexp(0, z) - labels * z)
        residual = expit(z) - labels
        return loss, np.array([(residual * logits).mean(), residual.mean()])

    # A positive scale preserves ranking. Bound it for separable data and
    # keep it at one when constant scores only identify an intercept.
    bounds = (1.0, 1.0) if np.ptp(logits) == 0 else (0.01, 100.0)
    result = minimize(
        objective, (1.0, 0.0), jac=True, method="L-BFGS-B",
        bounds=[bounds, (None, None)], options={"gtol": 1e-9},
    )
    if not result.success:
        raise RuntimeError(f"Calibration fit failed: {result.message}")
    return tuple(result.x)


def recalibrate(
    validation_run: PredictionRun, test_run: PredictionRun
) -> PredictionRun:
    """
    Fit logit / temperature + offset per label on Validation and apply to Test.

    The fitted offset matches mean predicted risk to observed Validation
    prevalence. Labels without both classes retain their original scores.

    Args:
        validation_run: The run used to fit the correction.
        test_run: The run that receives it, unchanged in every other way.

    Returns:
        A new Test run with corrected logits and probabilities. The saved
        metrics still describe the original run. Use score_run to rescore.
    """
    if validation_run.manifest.get("split") != "val" or test_run.manifest.get("split") != "test":
        raise ValueError("Expected val and test runs, in that order")
    if validation_run.manifest.get("model") != test_run.manifest.get("model"):
        raise ValueError("Validation and Test must come from the same model")

    val = validation_run.arrays
    corrected = test_run.arrays["logits"].astype(float, copy=True)
    if corrected.shape[1] != val["logits"].shape[1]:
        raise ValueError("Validation and Test must have the same number of labels")
    for column in range(corrected.shape[1]):
        observed = val["label_mask"][:, column]
        scale, offset = _fit_calibration(
            val["logits"][observed, column].astype(float),
            val["labels"][observed, column],
        )
        corrected[:, column] = scale * corrected[:, column] + offset

    arrays = {**test_run.arrays, "logits": corrected, "probabilities": expit(corrected)}
    return replace(test_run, arrays=arrays)


def write_scorecard(runs_root: str | Path, output_dir: str | Path):
    """
    Compare every model found under a runs folder.

    Args:
        runs_root: Folder laid out by predictions.run_dir.
        output_dir: Where to write the aggregate tables and figures.

    Returns:
        A tuple of (PredictionRun, score_run DataFrame, group metrics dictionary).
    """
    prediction_run = load_run(runs_root)
    score_metrics = score_run(prediction_run)
    outputs = prediction_run.arrays
    group_metrics = {}
    subgroup_summary = {}
    for col in AUDIT_COLUMNS:
        if col == "age_at_ecg":
            partition_metrics = aggregate_age_group_metrics(prediction_run)
            group_metrics[col] = partition_metrics
            subgroup_summary[col] = summarize_subgroup_gap(partition_metrics)
            continue
        group_partition = {
            name: group for name, group in prediction_run.metadata.groupby(col)
        }
        partition_metrics = {}
        for group_name, partition in group_partition.items():
            group_mask = np.isin(outputs["row_id"], partition["row_id"])
            group_outputs = {
                output_name: output_val[group_mask]
                for output_name, output_val in outputs.items()
                if output_name != "label_columns"
            }

            metrics = score_arrays(group_outputs)
            for label_metrics in metrics.values():
                label_metrics["group_size"] = int(group_mask.sum())
            partition_metrics[group_name] = metrics
        group_metrics[col] = partition_metrics
        subgroup_summary[col] = summarize_subgroup_gap(partition_metrics)
    group_metrics["subgroup_summary"] = subgroup_summary
    (Path(output_dir) / "group_metrics.json").write_text(
        json.dumps(group_metrics, indent=2, allow_nan=False) + "\n"
    )
    plot_roc_auc(prediction_run, output_path=Path(output_dir) / "roc_auc.png")
    plot_shd_calibration(
        prediction_run, output_path=Path(output_dir) / "shd_calibration.png"
    )

    return prediction_run, score_metrics, group_metrics


def measure_model_size(model) -> int:
    """Return the size of a PyTorch model in bytes."""
    return sum(p.numel() * p.element_size() for p in model.parameters())


def plot_roc_auc(
    run: PredictionRun,
    *,
    ax=None,
    title: str | None = None,
    output_path: str | Path | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    """
    Plot the ROC curve for the SHD label only.

    Args:
        run: A loaded PredictionRun.
        ax: Optional matplotlib axis to draw on.
        title: Optional plot title. Defaults to the model name and split.
        output_path: Optional file path to save the image to.

    Returns:
        The matplotlib Figure and Axes used for the plot.
    """
    fig = None
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 7))
    else:
        fig = ax.figure

    if title is None:
        model = run.manifest.get("model", "model")
        split = run.manifest.get("split", "split")
        title = f"ROC AUC — SHD ({model}, {split})"
    ax.set_title(title)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.plot([0, 1], [0, 1], linestyle="--", color="black", linewidth=1, label="Chance")

    index = SHD_INDEX
    name = LABEL_COLUMNS[index]
    mask = run.arrays["label_mask"][:, index]
    y = run.arrays["labels"][mask, index]
    p = run.arrays["probabilities"][mask, index]
    if len(y) == 0 or np.unique(y).size < 2:
        ax.text(
            0.5,
            0.5,
            "No observed SHD labels",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
    else:
        fpr, tpr, _ = roc_curve(y, p)
        auc_value = roc_auc_score(y, p)
        ax.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC={auc_value:.3f})")
        ax.legend(loc="lower right", fontsize="small")

    ax.grid(alpha=0.2)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)

    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=200, bbox_inches="tight")

    return fig, ax


def plot_shd_calibration(
    run: PredictionRun,
    *,
    ax=None,
    title: str | None = None,
    bins: int = 10,
    output_path: str | Path | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    """
    Plot calibration for the SHD label only.

    Args:
        run: A loaded PredictionRun.
        ax: Optional matplotlib axis.
        title: Optional plot title. Defaults to the model name and split.
        bins: Number of probability bins used for the calibration curve.
        output_path: Optional file path to save the image to.

    Returns:
        The matplotlib Figure and Axes used for the plot.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 7))
    else:
        fig = ax.figure

    if title is None:
        model = run.manifest.get("model", "model")
        split = run.manifest.get("split", "split")
        title = f"Calibration — SHD ({model}, {split})"
    ax.set_title(title)
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Observed frequency")

    mask = run.arrays["label_mask"][:, SHD_INDEX]
    y = run.arrays["labels"][mask, SHD_INDEX]
    p = run.arrays["probabilities"][mask, SHD_INDEX]
    if len(y) == 0:
        ax.text(
            0.5,
            0.5,
            "No observed SHD labels",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        if output_path is not None:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(output_path, dpi=200, bbox_inches="tight")
        return fig, ax

    bin_edges = np.linspace(0, 1, bins + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    observed = []
    predicted = []

    for left, right in zip(bin_edges[:-1], bin_edges[1:]):
        in_bin = (p >= left) & (p < right)
        if right == 1.0:
            in_bin = (p >= left) & (p <= right)
        if not in_bin.any():
            observed.append(np.nan)
            predicted.append(np.nan)
            continue
        observed.append(y[in_bin].mean())
        predicted.append(p[in_bin].mean())

    observed = np.asarray(observed, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    valid = ~np.isnan(observed) & ~np.isnan(predicted)
    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="black",
        linewidth=1,
        label="Perfect calibration",
    )
    ax.plot(
        predicted[valid],
        observed[valid],
        marker="o",
        linewidth=2,
        label="SHD calibration",
    )
    # Each dot sits at its bin's mean predicted risk, so it lies on the line above.
    ax.scatter(predicted[valid], observed[valid], s=20, alpha=0.8)
    ax.legend(loc="lower right", fontsize="small")
    ax.grid(alpha=0.2)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)

    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=200, bbox_inches="tight")

    return fig, ax
