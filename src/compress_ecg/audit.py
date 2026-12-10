"""
Score every model on accuracy, calibration, and fairness.

Purpose:
- Turn saved prediction runs into one comparison across models.
- Report overall and per patient group results, with a confidence interval for AUROC.

Special Notes:
- Owner: Role E. Every function here is still to be written.
- Inputs are only saved runs, from predictions.load_run, so no model or GPU is needed.
- Only the aggregate tables and figures written here may be committed.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import numpy as np
import json
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score

from .data import AUDIT_COLUMNS, LABEL_COLUMNS, SHD_INDEX
from .predictions import PredictionRun, load_run, basic_metrics


def score_run(run: PredictionRun) -> pd.DataFrame:
    """
    Score one run overall.

    Args:
        run: A saved run.

    Returns:
        One row per label with AUROC and its 95% bootstrap interval, which resamples
        patients, plus calibration error and Brier score as single values.
    """
    raise NotImplementedError("Role E: compute overall metrics with an AUROC interval")


def score_groups(run: PredictionRun) -> pd.DataFrame:
    """
    Score one run inside each patient group.

    Args:
        run: A saved run, whose metadata holds race and ethnicity, sex, age, and care setting.

    Returns:
        One row per group, with the same metrics as score_run plus the group's positive count.
    """
    raise NotImplementedError("Role E: compute per-group metrics and the worst group")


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

        band_metadata = run.metadata.loc[valid & (age_values // age_width * age_width == lower)]
        band_mask = np.isin(outputs["row_id"], band_metadata["row_id"])
        band_outputs = {
            name: value[band_mask]
            for name, value in outputs.items()
            if name != "label_columns"
        }
        band_outputs["label_columns"] = outputs["label_columns"]
        age_bands[band_name] = basic_metrics(band_outputs)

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


def recalibrate(validation_run: PredictionRun, test_run: PredictionRun) -> PredictionRun:
    """
    Fit a calibration correction on Validation and apply it to Test.

    Args:
        validation_run: The run used to fit the correction.
        test_run: The run that receives it, unchanged in every other way.

    Returns:
        The Test run with corrected logits and probabilities.
    """
    raise NotImplementedError("Role E: fit on Validation only, then apply to Test")


def write_scorecard(runs_root: str | Path, output_dir: str | Path) -> PredictionRun:
    """
    Compare every model found under a runs folder.

    Args:
        runs_root: Folder laid out by predictions.run_dir.
        output_dir: Where to write the aggregate tables and figures.

    Returns:
        The output folder.
    """
    prediction_run = load_run(runs_root)
    outputs = prediction_run.arrays
    group_metrics = {}
    subgroup_summary = {}
    for col in AUDIT_COLUMNS:
        if col == "age_at_ecg":
            partition_metrics = aggregate_age_group_metrics(prediction_run)
            group_metrics[col] = partition_metrics
            subgroup_summary[col] = summarize_subgroup_gap(partition_metrics)
            continue
        group_partition = {name: group for name, group in prediction_run.metadata.groupby(col)}
        partition_metrics = {}
        for group_name, partition in group_partition.items():
            group_mask = np.isin(outputs["row_id"], partition["row_id"])
            group_outputs = {output_name: output_val[group_mask] for output_name, output_val in outputs.items() if output_name != "label_columns"}
            group_outputs["label_columns"] = outputs["label_columns"]

            metrics = basic_metrics(group_outputs)
            partition_metrics[group_name] = metrics
        group_metrics[col] = partition_metrics
        subgroup_summary[col] = summarize_subgroup_gap(partition_metrics)
    group_metrics["subgroup_summary"] = subgroup_summary
    (Path(output_dir) / "group_metrics.json").write_text(json.dumps(group_metrics, indent=2, allow_nan=False) + "\n")
    plot_roc_auc(prediction_run, output_path=Path(output_dir) / "roc_auc.png")
    plot_shd_calibration(prediction_run, output_path=Path(output_dir) / "shd_calibration.png")

    return prediction_run, group_metrics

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
        ax.text(0.5, 0.5, "No observed SHD labels", ha="center", va="center", transform=ax.transAxes)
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
        ax.text(0.5, 0.5, "No observed SHD labels", ha="center", va="center", transform=ax.transAxes)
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
    ax.plot([0, 1], [0, 1], linestyle="--", color="black", linewidth=1, label="Perfect calibration")
    ax.plot(predicted[valid], observed[valid], marker="o", linewidth=2, label="SHD calibration")
    ax.scatter(bin_centers[valid], observed[valid], s=20, alpha=0.8)
    ax.legend(loc="lower right", fontsize="small")
    ax.grid(alpha=0.2)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)

    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=200, bbox_inches="tight")

    return fig, ax

