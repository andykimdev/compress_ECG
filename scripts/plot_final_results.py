#!/usr/bin/env python3
"""
Draw the three tables of FINAL_RESULTS.md as figures.

Purpose:
- Plot accuracy, calibration and decisions, and cost, one PNG for each table.
- Read only the aggregate CSV files under results/, which hold no patient data.

Special Notes:
- Run from the repository root: python3 scripts/plot_final_results.py
- Cost panels use a log scale, because the models differ by up to a few thousand times.
"""

import argparse
import math
import textwrap
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, NullLocator
from matplotlib.transforms import blended_transform_factory

INK, MUTED, GRID = "#191919", "#666666", "#E5E5E5"
TEACHER, MINI, STUDENT = "#257de0", "#f47230", "#00b894"
STAR_NOTE = (
    "Stars compare a row with Student FP32 (ref.) on the same patients: "
    "*** p < 0.001,  ** p < 0.01,  * p < 0.05,  ns not significant.\n"
    "A star means a difference is unlikely to be chance, not that it is large. "
    "No correction for the number of tests."
)
MODELS = [
    ("Teacher", "Teacher", "fp32", TEACHER),
    ("EchoNext-Mini", "EchoNext-Mini", "fp32", MINI),
    ("Student FP32", "Student", "fp32", STUDENT),
    ("Student FP16", "Student", "fp16", STUDENT),
    ("Student INT8", "Student", "int8", STUDENT),
]
COST_MODELS = [
    ("Teacher", "teacher_fp32", TEACHER),
    ("EchoNext-Mini", "mini_fp32", MINI),
    ("Student FP32", "student_fp32", STUDENT),
    ("Student FP16", "student_fp16", STUDENT),
    ("Student ONNX FP32", "student_fp32_onnx", STUDENT),
    ("Student ONNX INT8", "student_int8_onnx", STUDENT),
]

plt.rcParams.update({
    "font.family": ["Arial", "DejaVu Sans"], "font.size": 14, "text.color": INK,
    "axes.edgecolor": GRID, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK,
    "axes.titlesize": 15, "axes.titlelocation": "left", "figure.facecolor": "white",
})


def _lookup(estimates: pd.DataFrame, model: str, precision: str, metric: str,
            calibration: str = "none") -> tuple[float, float, float]:
    """Return one estimate and its interval, times 100."""
    match = estimates[
        (estimates["model"] == model) & (estimates["precision"] == precision)
        & (estimates["metric"] == metric) & (estimates["calibration"] == calibration)
    ]
    if len(match) != 1:
        raise KeyError(f"Expected one row for {model} {precision} {metric} {calibration}, found {len(match)}")
    return tuple(100 * match.iloc[0][name] for name in ("estimate", "ci_low", "ci_high"))


def _two_places(value: float) -> str:
    """Format with 2 decimals, rounding a final 5 up as the result tables do."""
    return str(Decimal(str(round(value, 3))).quantize(Decimal("0.01"), ROUND_HALF_UP))


def _style(axes, labels: list[str], title: str) -> None:
    """Put one model on each row, first at the top, with a faint grid."""
    axes.set_title(title, pad=10)
    axes.set_yticks(range(len(labels)), labels)
    axes.set_ylim(len(labels) - 0.5, -0.5)
    axes.tick_params(length=0)
    axes.grid(axis="x", color=GRID, linewidth=1)
    axes.set_axisbelow(True)
    for side in ("top", "right", "left"):
        axes.spines[side].set_visible(False)


def _stars(comparisons: pd.DataFrame, metric: str, first: str, second: str) -> str:
    """Return the significance mark of the paired test between two rows, in either order."""
    match = comparisons[
        (comparisons["metric"] == metric)
        & (((comparisons["first"] == first) & (comparisons["second"] == second))
           | ((comparisons["first"] == second) & (comparisons["second"] == first)))
    ]
    if len(match) != 1:
        raise KeyError(f"Expected one {metric} test of {first} and {second}, found {len(match)}")
    p_value = match.iloc[0]["p_value"]
    return "***" if p_value < 0.001 else "**" if p_value < 0.01 else "*" if p_value < 0.05 else "ns"


def _against_reference(comparisons: pd.DataFrame, metric: str, model: str, precision: str) -> str:
    """Return a row's significance mark against the FP32 Student, or ref. for that Student."""
    if (model, precision) == ("Student", "fp32"):
        return "ref."
    return _stars(comparisons, metric, f"{model} {precision} none", "Student fp32 none")


def _value(axes, row: int, text: str, color: str = INK) -> None:
    """Write a row's value in a column just right of the plot."""
    place = blended_transform_factory(axes.transAxes, axes.transData)
    axes.text(1.02, row, text, transform=place, va="center", ha="left", color=color, fontsize=13)


def _dot(axes, row: int, value: float, low: float, high: float, color: str, filled: bool = True) -> None:
    """Draw a value as a dot with a line over its range."""
    axes.plot([low, high], [row, row], color=color, linewidth=2.5, solid_capstyle="round")
    axes.plot(value, row, "o", markersize=10, color=color, markerfacecolor=color if filled else "white",
              markeredgewidth=2)


def accuracy_figure(val: pd.DataFrame, test: pd.DataFrame,
                    val_tests: pd.DataFrame, test_tests: pd.DataFrame) -> Figure:
    """
    Draw AUROC on Validation, Test and the two oldest age groups.

    Args:
        val: Rows of results/significance/val/estimates.csv.
        test: Rows of results/significance/test/estimates.csv.
        val_tests: Rows of results/significance/val/comparisons.csv.
        test_tests: Rows of results/significance/test/comparisons.csv.

    Returns:
        A figure with one panel for each column of the accuracy table, on a shared scale.
    """
    panels = [
        (val, val_tests, "auroc", "Validation, all ages"), (test, test_tests, "auroc", "Test, all ages"),
        (test, test_tests, "auroc age 80 to 89", "Test, age 80 to 89"),
        (test, test_tests, "auroc age 90 to 99", "Test, age 90 to 99 (few patients)"),
    ]
    values = [[_lookup(table, model, precision, metric) for _, model, precision, _ in MODELS]
              for table, _, metric, _ in panels]
    lowest = min(low for panel in values for _, low, _ in panel)
    highest = max(high for panel in values for _, _, high in panel)

    figure, grid = plt.subplots(2, 2, figsize=(13, 7.6), sharex=True, sharey=True)
    for axes, panel, (_, tests, metric, title) in zip(grid.flat, values, panels):
        _style(axes, [label for label, *_ in MODELS], title)
        for row, ((value, low, high), (_, model, precision, color)) in enumerate(zip(panel, MODELS)):
            _dot(axes, row, value, low, high, color)
            mark = _against_reference(tests, metric, model, precision)
            _value(axes, row, f"{_two_places(value)}  {mark}")
    grid[0][0].set_xlim(math.floor(lowest) - 1, math.ceil(highest) + 1)
    figure.suptitle("Accuracy (AUROC, higher is better)", x=0.01, ha="left", fontsize=18, fontweight="bold")
    figure.supxlabel("Dot: score.  Line: 95% interval.\n" + STAR_NOTE, fontsize=12, color=MUTED)
    figure.tight_layout(w_pad=8, h_pad=2)
    return figure


def calibration_figure(test: pd.DataFrame, tests: pd.DataFrame) -> Figure:
    """
    Draw calibration error, recalibration, Brier score, sensitivity and flip rate on Test.

    Args:
        test: Rows of results/significance/test/estimates.csv.
        tests: Rows of results/significance/test/comparisons.csv.

    Returns:
        A figure with one panel for each measure. Calibration error has no interval.
    """
    labels = [label for label, *_ in MODELS]
    figure, grid = plt.subplots(3, 2, figsize=(13, 11.5), sharey=True)
    error, recalibration, brier, sensitivity, flips, note = grid.flat

    _style(error, labels, "Calibration error (lower is better)")
    _style(recalibration, labels, "What recalibration does to it")
    for row, (_, model, precision, color) in enumerate(MODELS):
        before = _lookup(test, model, precision, "ece")[0]
        after = _lookup(test, model, precision, "ece", "recalibrated")[0]
        error.plot(before, row, "o", markersize=10, color=color)
        _value(error, row, f"{_two_places(before)}  {_against_reference(tests, 'ece', model, precision)}")
        recalibration.plot([after, before], [row, row], color=color, linewidth=2.5, alpha=0.45)
        recalibration.plot(before, row, "o", markersize=10, color=color)
        recalibration.plot(after, row, "o", markersize=10, color=color, markerfacecolor="white",
                           markeredgewidth=2)
        name = f"{model} {precision}"
        mark = _stars(tests, "ece", f"{name} recalibrated", f"{name} none")
        _value(recalibration, row, f"{_two_places(before)} → {_two_places(after)}  {mark}")
    error.set_xlim(left=0)
    recalibration.set_xlim(left=0)
    recalibration.set_xlabel("Filled: before.  Open: after.  Stars here test before against after.",
                             fontsize=12, color=MUTED)

    for axes, metric, title in (
        (brier, "brier", "Brier score (lower is better)"),
        (sensitivity, "sensitivity", "Sick patients flagged, % (higher is better)"),
    ):
        _style(axes, labels, title)
        for row, (_, model, precision, color) in enumerate(MODELS):
            value, low, high = _lookup(test, model, precision, metric)
            _dot(axes, row, value, low, high, color)
            _value(axes, row, f"{_two_places(value)}  {_against_reference(tests, metric, model, precision)}")

    _style(flips, labels, "Answers changed by compression, % (lower is better)")
    for row, (_, model, precision, color) in enumerate(MODELS):
        if model != "Student":
            _value(flips, row, "does not apply", MUTED)
            continue
        if precision == "fp32":
            _value(flips, row, "0 (the reference)")
            continue
        value, low, high = _lookup(test, model, precision, "flip_rate")
        flips.barh(row, value, height=0.5, color=color, xerr=[[value - low], [high - value]],
                   error_kw={"ecolor": INK, "capsize": 3})
        _value(flips, row, _two_places(value))
    flips.set_xlim(left=0)

    note.set_axis_off()
    note.annotate("Dot: score.  Line: 95% interval.\n\n" + textwrap.fill(STAR_NOTE.replace("\n", " "), 48),
                  (0.02, 0.5), xycoords="axes fraction", va="center", fontsize=13, color=MUTED)

    figure.suptitle("Calibration and decisions on Test", x=0.01, ha="left", fontsize=18, fontweight="bold")
    figure.tight_layout(w_pad=8, h_pad=2)
    return figure


def cost_figure(times: pd.DataFrame, sizes: pd.DataFrame) -> Figure:
    """
    Draw weight size and time per random ECG on the EPYC 9654 CPU and the RTX PRO 6000.

    Args:
        times: Rows of results/profiling/timing_sessions.csv.
        sizes: Rows of results/profiling/weight_bytes.csv.

    Returns:
        A figure with one log scale panel for each measured column of the cost table.
    """
    labels = [label for label, *_ in COST_MODELS]
    megabytes = sizes.set_index("model")["weight_bytes"] / 1e6
    figure, grid = plt.subplots(3, 2, figsize=(13, 11), sharey=True)

    weight = [(megabytes[key], megabytes[key], megabytes[key]) for _, key, _ in COST_MODELS]
    panels = [(grid[0][0], "Weight size, MB", weight, lambda v: f"{v:.1f} MB" if v >= 100 else f"{v:.2f} MB")]
    for axes, device, batch, title in (
        (grid[1][0], "cpu", 1, "EPYC 9654 CPU, one at a time (ms per ECG)"),
        (grid[1][1], "cpu", 8, "EPYC 9654 CPU, 8 at a time (ms per ECG)"),
        (grid[2][0], "gpu", 1, "RTX PRO 6000, one at a time (ms per ECG)"),
        (grid[2][1], "gpu", 256, "RTX PRO 6000, 256 at a time (ms per ECG)"),
    ):
        chosen = times[(times["device"] == device) & (times["batch_size"] == batch) & (times["inputs"] == "random")]
        if device == "gpu":
            chosen = chosen[chosen["hardware"].str.contains("RTX PRO 6000")]
        chosen = chosen.set_index("model")[["median_ms_per_ecg", "min_ms_per_ecg", "max_ms_per_ecg"]]
        rows = [tuple(chosen.loc[key]) if key in chosen.index else None for _, key, _ in COST_MODELS]
        panels.append((axes, title, rows, lambda v: f"{v:.4f}" if v < 0.1 else f"{v:.2f}"))

    overlapping = []
    reference = [label for label, *_ in COST_MODELS].index("Student FP32")
    for axes, title, rows, label in panels:
        _style(axes, labels, title)
        axes.set_xscale("log")
        measured = [row for row in rows if row is not None]
        axes.set_xlim(min(row[1] for row in measured) / 2, max(row[2] for row in measured) * 2)
        axes.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        axes.xaxis.set_minor_locator(NullLocator())
        for row, (values, (*_, color)) in enumerate(zip(rows, COST_MODELS)):
            if values is None:
                _value(axes, row, "not measured", MUTED)
                continue
            value, low, high = values
            _dot(axes, row, value, low, high, color)
            text = label(value)
            _, other_low, other_high = rows[reference]
            # Sizes are exact counts, so only timed panels can overlap.
            if row != reference and "ms per ECG" in title and low <= other_high and other_low <= high:
                overlapping.append((title, row))
                text += "  (overlaps)"
            _value(axes, row, text)

    note = grid[0][1]
    note.set_axis_off()
    note.annotate(
        "Shorter times and smaller sizes are better.\n\n"
        "Log scale: each grid line is 10 times the one\nto its left.\n\n"
        "ONNX rows run in ONNX Runtime, the rest in PyTorch.\n\n"
        "Significance: speed has 3 repeats, too few for a\n"
        "p-value. A time counts as different from Student\n"
        "FP32 when their ranges do not overlap.\n"
        + ("All count as different." if not overlapping else "Exceptions are marked."),
        (0.05, 0.5), xycoords="axes fraction", va="center", fontsize=13, color=MUTED,
    )
    figure.suptitle("Cost", x=0.01, ha="left", fontsize=18, fontweight="bold")
    figure.tight_layout(w_pad=7, h_pad=2)
    return figure


def main(argv: list[str] | None = None) -> None:
    """
    Read the result files and write accuracy.png, calibration.png and cost.png.

    Args:
        argv: Command line arguments without the program name. None reads them from sys.argv.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/figures"))
    args = parser.parse_args(argv)

    val, test, val_tests, test_tests = (
        pd.read_csv(args.results_dir / "significance" / split / f"{name}.csv")
        for name in ("estimates", "comparisons") for split in ("val", "test")
    )
    times = pd.read_csv(args.results_dir / "profiling" / "timing_sessions.csv")
    sizes = pd.read_csv(args.results_dir / "profiling" / "weight_bytes.csv")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, figure in (
        ("accuracy", accuracy_figure(val, test, val_tests, test_tests)),
        ("calibration", calibration_figure(test, test_tests)),
        ("cost", cost_figure(times, sizes)),
    ):
        figure.savefig(args.output_dir / f"{name}.png", dpi=150)
        plt.close(figure)


if __name__ == "__main__":
    main()
