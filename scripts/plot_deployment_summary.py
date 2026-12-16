#!/usr/bin/env python3
"""Plot the cost of each model one ECG at a time, and the Student's CPU speedup experiment."""

import argparse
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import NullLocator

from compress_ecg.deployments import MODEL_LABELS


INK = "#17283a"
MUTED = "#526579"
BLUE = "#086a89"
ORANGE = "#a74c20"
BACKEND_LABELS = {
    "eager": "Regular PyTorch",
    "compile": "Compiled PyTorch",
    "fused": "Fused PyTorch",
    "onnx": "ONNX Runtime",
}


def draw_costs(costs, output):
    costs = costs.loc[costs["batch_size"].eq(1)]
    prices = costs.pivot(index="model", columns="device", values="usd_per_million_ecgs")
    prices = prices.loc[prices.min(axis=1).sort_values().index]
    fig, ax = plt.subplots(figsize=(10, 5.05))
    fig.subplots_adjust(left=.25, right=.94, top=.73, bottom=.18)
    fig.text(.05, .93, "What does it cost to process a million ECGs?", fontsize=20, weight="bold", color=INK)
    fig.text(.05, .86, "One ECG at a time  ·  4 threads of an EPYC 9654 CPU, or one RTX PRO 6000 GPU", fontsize=11, color=MUTED)

    for device, color, marker, offset in [("cpu", BLUE, "o", -.15), ("gpu", ORANGE, "D", .15)]:
        if device not in prices:
            continue
        values = prices[device]
        positions = [row + offset for row, value in enumerate(values) if pd.notna(value)]
        ax.scatter(values.dropna(), positions, color=color, marker=marker, s=47, zorder=3, label=device.upper())
        for value, y in zip(values.dropna(), positions):
            label = f"${value:.4f}" if value < .1 else f"${value:.2f}"
            ax.annotate(label, (value, y), xytext=(8, 0), textcoords="offset points", va="center", color=color)

    ax.set_yticks(range(len(prices)), [MODEL_LABELS.get(model, model) for model in prices.index])
    ax.set_ylim(len(prices) - .55, -.55)
    ax.set(xscale="log", xlim=(.01, 15))
    ax.set_xticks([.01, .10, 1, 10], ["$0.01", "$0.10", "$1", "$10"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.grid(axis="x", color="#e0e6eb")
    ax.tick_params(axis="both", length=0, pad=8, labelcolor=INK)
    ax.spines[:].set_visible(False)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(.046, .835), ncols=2, frameon=False)
    fig.text(.05, .055, "Estimated compute cost in USD  ·  each tick is 10× the previous one", color=MUTED)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def draw_speedups(timings, output):
    means = timings.pivot(index="backend", columns="batch_size", values="latency_mean_ms").loc[list(BACKEND_LABELS)]
    fig, axes = plt.subplots(1, len(means.columns), figsize=(12, 4.15), sharey=True, squeeze=False)
    fig.subplots_adjust(left=.18, right=.97, top=.72, bottom=.22, wspace=.17)
    fig.text(.05, .90, "How fast did the Student run?", fontsize=22, color=INK, weight="bold")
    fig.text(.05, .81, "Apple M2 CPU  ·  average time per batch  ·  shorter bars are faster", fontsize=11, color=MUTED)

    for ax, (batch_size, values) in zip(axes[0], means.items()):
        ax.set_title(f"{batch_size} ECG{'s' if batch_size != 1 else ''} at once", loc="left", weight="bold", color=INK)
        fastest = values.idxmin()
        colors = [BLUE if backend == fastest else "#c7d4e0" for backend in values.index]
        bars = ax.barh(list(BACKEND_LABELS.values()), values, color=colors, height=.58)
        ax.bar_label(bars, labels=[f"{value:.2f} ms" for value in values], padding=5, color=INK, fontsize=10)
        ax.set_xlim(0, values.max() * 1.39)
        ax.tick_params(axis="both", length=0, bottom=False, labelbottom=False, labelcolor=INK)
        ax.spines[:].set_visible(False)

    axes[0, 0].invert_yaxis()
    fig.text(.05, .085, "Dark blue marks the fastest run in each panel. Each panel has its own time scale.", color=MUTED)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results/deployment"))
    root = parser.parse_args(argv).results_dir
    draw_costs(pd.read_csv(root / "cost_per_million.csv"), root / "cost_summary.png")
    draw_speedups(pd.read_csv(root / "t08/comparison.csv"), root / "t08/speed_summary.png")


if __name__ == "__main__":
    main()
