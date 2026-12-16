#!/usr/bin/env python3
"""Plot Validation SHD quality against inference throughput and compute cost."""

import argparse
from itertools import cycle
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

from compress_ecg.deployments import MODEL_LABELS, deployment_model

QUALITY = {
    "auroc": ("Overall SHD AUROC ↑", True),
    "ece": ("Adaptive SHD ECE ↓", False),
    "worst_group_auroc": ("Worst-group SHD AUROC ↑", True),
}
RESOURCES = {
    "ecgs_per_second": ("Throughput (ECGs/s) ↑", True),
    "usd_per_million_ecgs": ("Compute cost (USD / million ECGs) ↓", False),
}
MARKERS = {"cpu": "o", "gpu": "^"}
TIMED_STUDENT_SEED = 42
MIN_FINAL_AUDIT_GROUP_SIZE = 100
# The ONNX file is the same model, checked against it within 0.001 when exported.
SCORED_AS = {"student_fp32_onnx": "student_fp32"}
# ONNX Runtime does not run INT8 convolutions in 8 bits on a GPU, and only the CPU version was scored.
UNSCORED = [("student_int8_post", "gpu")]


def final_audit_runs(table: pd.DataFrame) -> pd.DataFrame:
    """Select the predictions that match the timed models from run_final_audit.py."""
    if table.empty or not table["split"].eq("val").all():
        raise ValueError("The audit tables must contain only Validation rows")
    table = table.loc[table["calibration"].eq("none")].copy()
    model_names = table["model"].str.lower().replace({"echonext-mini": "mini"})
    table["run"] = (model_names + "_" + table["precision"]).map(deployment_model) + "_val"
    student = model_names.eq("student")
    matched = table.loc[(student & table["seed"].eq(TIMED_STUDENT_SEED)) | (~student & table["seed"].isna())]
    missing = sorted(set(table["run"]) - set(matched["run"]))
    if missing:
        raise ValueError(f"No audit rows for the timed checkpoint in {', '.join(missing)}")
    return matched


def validation_scores(overall: pd.DataFrame, groups: pd.DataFrame) -> pd.DataFrame:
    score_columns = ["run", "auroc", "ece"]
    if "split" in overall.columns and "split" in groups.columns:
        overall = final_audit_runs(overall)
        groups = final_audit_runs(groups)
        # The final audit reports worst groups among groups with at least 100 ECGs.
        groups = groups.loc[groups["group_size"].ge(MIN_FINAL_AUDIT_GROUP_SIZE)]
        score_columns.append("seed")
    for frame in (overall, groups):
        if frame.empty or not frame["run"].astype(str).str.endswith("_val").all():
            raise ValueError("The audit tables must contain only Validation runs ending in _val")
    scores = overall[score_columns].copy()
    scores["model"] = scores["run"].str.removesuffix("_val").map(deployment_model)
    groups = groups[["run", "subgroup_type", "subgroup", "group_size", "auroc"]].copy()
    groups["auroc"] = pd.to_numeric(groups["auroc"], errors="raise")
    # AUROC is undefined when an audited subgroup has only one observed class.
    worst = (groups.loc[np.isfinite(groups["auroc"])]
             .sort_values(["auroc", "subgroup_type", "subgroup"])
             .drop_duplicates("run").rename(columns={
                 "auroc": "worst_group_auroc", "subgroup": "worst_group",
                 "subgroup_type": "worst_group_type", "group_size": "worst_group_size",
             }))
    scores = scores.merge(worst, on="run", how="left", validate="one_to_one")
    for metric in QUALITY:
        scores[metric] = pd.to_numeric(scores[metric], errors="raise")
        if not scores[metric].between(0, 1).all():
            missing = scores.loc[~scores[metric].between(0, 1), "run"].tolist()
            raise ValueError(f"Expected finite {metric} in [0, 1] for {missing}")
    return scores


def nondominated(x: pd.Series, y: pd.Series, *, higher_x: bool, higher_y: bool) -> np.ndarray:
    """Mark points for which no alternative improves one objective without hurting the other."""
    x = x.to_numpy() * (1 if higher_x else -1)
    y = y.to_numpy() * (1 if higher_y else -1)
    return np.array([
        not ((x >= a) & (y >= b) & ((x > a) | (y > b))).any()
        for a, b in zip(x, y)
    ])


def chart_points(scores, costs, *, batch_size, cpu_threads):
    copies = [scores.loc[scores["model"].eq(source)].assign(model=model) for model, source in SCORED_AS.items()]
    scores = pd.concat([scores, *copies], ignore_index=True)
    scores = scores.loc[scores["model"].isin(costs["model"]) | ~scores["model"].isin(SCORED_AS)]
    costs = costs.loc[[pair not in UNSCORED for pair in zip(costs["model"], costs["device"])]]
    selected = costs.loc[costs["batch_size"].eq(batch_size) & (
        costs["device"].eq("gpu") | (costs["device"].eq("cpu") & costs["cpu_threads"].eq(cpu_threads))
    )]
    points = selected.merge(scores, on="model", how="inner", validate="many_to_one")
    missing = sorted(set(scores["model"]) - set(points["model"]))
    if missing:
        raise ValueError(f"No matching timing and price at batch {batch_size} for {', '.join(missing)}")
    if points.duplicated(["model", "device", "backend"]).any():
        raise ValueError("Duplicate timing points for the selected batch and thread count")
    for resource, (_, higher_x) in RESOURCES.items():
        x = pd.to_numeric(points[resource], errors="raise")
        if not (np.isfinite(x) & x.gt(0)).all():
            raise ValueError(f"Expected positive finite {resource} for each deployment")
        for metric, (_, higher_y) in QUALITY.items():
            points[f"pareto_{metric}_vs_{resource}"] = nondominated(
                x, points[metric], higher_x=higher_x, higher_y=higher_y,
            )
    omitted = sorted(set(selected["model"]) - set(scores["model"]))
    return points.sort_values(["model", "device", "backend"]), omitted


def draw(points, destination, *, batch_size, cpu_threads):
    models = points["model"].unique()
    colors = dict(zip(models, cycle(plt.get_cmap("tab10").colors)))
    fig, axes = plt.subplots(3, 2, figsize=(12, 10), layout="constrained")
    title = f"SHD Validation trade-offs | batch {batch_size} | CPU {cpu_threads} threads"
    if "seed" in points and points["seed"].notna().any():
        title += f" | Student seed {TIMED_STUDENT_SEED}"
    fig.suptitle(title, fontsize=15)
    for row, (metric, (ylabel, _)) in enumerate(QUALITY.items()):
        for col, (resource, (xlabel, _)) in enumerate(RESOURCES.items()):
            ax = axes[row, col]
            for device, measurements in points.groupby("device", sort=True):
                frontier = measurements[f"pareto_{metric}_vs_{resource}"]
                ax.scatter(measurements[resource], measurements[metric], marker=MARKERS[device],
                           c=measurements["model"].map(colors).tolist(),
                           edgecolors=["#202020" if keep else "none" for keep in frontier],
                           linewidths=1.6, s=70, zorder=3)
            ax.set(xscale="log", xlabel=xlabel, ylabel=ylabel)
            ax.grid(True, alpha=.3)
    legend = [Line2D([], [], ls="", marker="o", color=colors[model], label=MODEL_LABELS.get(model, model))
              for model in models]
    legend.extend(Line2D([], [], ls="", marker=marker, color="#444", label=device.upper())
                  for device, marker in MARKERS.items() if device in points["device"].values)
    legend.append(Line2D([], [], ls="", marker="o", markeredgecolor="#202020",
                         markerfacecolor="none", label="Pareto frontier"))
    fig.legend(handles=legend, loc="outside lower center", ncols=4, frameon=False)
    fig.savefig(destination, dpi=200)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overall", type=Path, required=True)
    parser.add_argument("--groups", type=Path, required=True)
    parser.add_argument("--cost", type=Path, required=True, help="Output from cost_per_million.py")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--output", type=Path, default=Path("results/deployment/pareto_val.png"))
    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.cpu_threads < 1:
        parser.error("--batch-size and --cpu-threads must be positive")
    scores = validation_scores(pd.read_csv(args.overall), pd.read_csv(args.groups))
    points, omitted = chart_points(scores, pd.read_csv(args.cost), batch_size=args.batch_size,
                                   cpu_threads=args.cpu_threads)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    draw(points, args.output, batch_size=args.batch_size, cpu_threads=args.cpu_threads)
    points_path = args.output.with_name(f"{args.output.stem}_points.csv")
    points.to_csv(points_path, index=False)
    if omitted:
        print(f"Timing-only configurations without matching Validation audit scores: {', '.join(omitted)}")
    print(f"Plotted {len(points)} deployment configurations to {args.output} and wrote {points_path}")


if __name__ == "__main__":
    main()
