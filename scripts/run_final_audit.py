#!/usr/bin/env python3
"""
Audit every final model on one split, the same way for each.

Purpose:
- Score EchoNext-Mini, the Teacher, and the 6 final Student seeds in FP32, FP16, and INT8.
- Report SHD AUROC, calibration error, Brier score, sensitivity, and flip rate, overall and
  inside each patient group.
- On Test, also score each run after a recalibration fit on its own Validation run.

Special Notes:
- Reads patient-level runs, so run it where the runs live. It writes aggregate tables only.
- The cutoff for sensitivity and flip rate comes from Validation: the highest cutoff that flags
  90% of SHD patients, for each model, and for each seed from its FP32 Student.
- Install first: pip install -e .
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd

from compress_ecg.audit import (
    cutoff_for_sensitivity, flip_rate, plot_shd_calibration, recalibrate, score_arrays, sensitivity,
)
from compress_ecg.data import AUDIT_COLUMNS, LABEL_COLUMNS, SHD_INDEX
from compress_ecg.predictions import PredictionRun, load_run

SHD = LABEL_COLUMNS[SHD_INDEX]
SEEDS = (42, 43, 44, 45, 46, 47)
PRECISIONS = {"fp32": "student", "fp16": "student_fp16", "int8": "student_int8_post"}
TARGET_SENSITIVITY = 0.9
# Groups smaller than this are listed but not used to pick the worst group.
MIN_GROUP_SIZE = 100
PLOT_SEED = 42


def final_models(runs_root: Path, split: str) -> list[dict]:
    """List every final model with where its run for a split lives."""
    models = [
        {"model": "EchoNext-Mini", "precision": "fp32", "seed": None, "folder": runs_root / "mini"},
        {"model": "Teacher", "precision": "fp32", "seed": None, "folder": runs_root / "teacher"},
    ]
    for seed in SEEDS:
        for precision, name in PRECISIONS.items():
            folder = runs_root / "final" / f"student_hlw0.25_s{seed}" / name
            models.append({"model": "Student", "precision": precision, "seed": seed, "folder": folder})
    return [{**entry, "path": entry["folder"] / split} for entry in models]


def sorted_by_row(run: PredictionRun) -> PredictionRun:
    """Return the run with its rows in row ID order, so two runs line up row for row."""
    order = np.argsort(run.arrays["row_id"])
    arrays = {key: value[order] for key, value in run.arrays.items() if key != "label_columns"}
    metadata = run.metadata.set_index("row_id").loc[arrays["row_id"]].reset_index()
    return PredictionRun(arrays, metadata, run.manifest, run.metrics)


def group_masks(run: PredictionRun) -> list[tuple[str, str, np.ndarray]]:
    """Return one row mask per patient group, with 10-year age bands."""
    masks = []
    for column in AUDIT_COLUMNS:
        values = run.metadata[column]
        if column == "age_at_ecg":
            ages = pd.to_numeric(values, errors="coerce")
            bands = (ages // 10 * 10).astype("Int64")
            for lower in sorted(bands.dropna().unique()):
                masks.append((column, f"{lower}-{lower + 9}", (bands == lower).to_numpy(dtype=bool)))
        else:
            for name in sorted(values.dropna().astype(str).unique()):
                masks.append((column, name, (values.astype(str) == name).to_numpy()))
    return masks


def shd_scores(run: PredictionRun, mask: np.ndarray, cutoff: float, reference: PredictionRun | None) -> dict:
    """Score the SHD output on the rows in mask, with sensitivity and flip rate at the cutoff."""
    outputs = {key: value[mask] for key, value in run.arrays.items() if key != "label_columns"}
    metrics = score_arrays(outputs)[SHD]
    observed = outputs["label_mask"][:, SHD_INDEX]
    labels = outputs["labels"][observed, SHD_INDEX]
    probabilities = outputs["probabilities"][observed, SHD_INDEX]
    row = {
        "group_size": int(mask.sum()), "n_positive": metrics["n_positive"], "auroc": metrics["auroc"],
        "ece": metrics["ece"], "brier": metrics["brier"],
        "sensitivity": sensitivity(labels, probabilities, cutoff),
        "flip_rate_vs_fp32": None,
    }
    if reference is not None:
        row["flip_rate_vs_fp32"] = flip_rate(
            reference.arrays["probabilities"][mask, SHD_INDEX], run.arrays["probabilities"][mask, SHD_INDEX], cutoff,
        )
    return row


def validation_cutoff(val_run: PredictionRun) -> float:
    """Return the Validation cutoff that flags the target share of SHD patients."""
    observed = val_run.arrays["label_mask"][:, SHD_INDEX]
    return cutoff_for_sensitivity(
        val_run.arrays["labels"][observed, SHD_INDEX], val_run.arrays["probabilities"][observed, SHD_INDEX],
        TARGET_SENSITIVITY,
    )


def audit(runs_root: Path, split: str, output_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Score every final model on a split and write the aggregate tables and plots.

    Args:
        runs_root: Folder that holds the mini, teacher, and final runs.
        split: val or test.
        output_dir: Where the tables, plots, and report go.

    Returns:
        The overall table and the per-group table.
    """
    calibrations = ("none", "recalibrated") if split == "test" else ("none",)
    overall, groups, fp32 = [], [], {}
    (output_dir / "plots").mkdir(parents=True, exist_ok=True)
    for entry in final_models(runs_root, split):
        val_run = sorted_by_row(load_run(entry["folder"] / "val"))
        run = sorted_by_row(load_run(entry["path"]))
        key = entry["seed"]
        if entry["model"] == "Student" and entry["precision"] == "fp32":
            fp32[key] = {"val": val_run, "cutoff": validation_cutoff(val_run)}
        cutoff = fp32[key]["cutoff"] if entry["model"] == "Student" else validation_cutoff(val_run)
        for calibration in calibrations:
            scored = recalibrate(val_run, run) if calibration == "recalibrated" else run
            reference = None
            if entry["model"] == "Student" and entry["precision"] != "fp32":
                reference = fp32[key][calibration]
            if entry["model"] == "Student" and entry["precision"] == "fp32":
                fp32[key][calibration] = scored
            labels = {"split": split, "model": entry["model"], "precision": entry["precision"],
                      "seed": entry["seed"], "calibration": calibration, "cutoff": cutoff}
            everyone = np.ones(len(scored.arrays["row_id"]), dtype=bool)
            overall.append({**labels, **shd_scores(scored, everyone, cutoff, reference)})
            for column, name, mask in group_masks(scored):
                groups.append({**labels, "subgroup_type": column, "subgroup": name,
                               **shd_scores(scored, mask, cutoff, reference)})
            if entry["seed"] in (None, PLOT_SEED):
                name = f"{entry['model']}_{entry['precision']}_{calibration}".lower().replace("-", "_")
                title = f"SHD calibration, {entry['model']} {entry['precision'].upper()}, {split}, {calibration}"
                plot_shd_calibration(scored, title=title, output_path=output_dir / "plots" / f"{name}.png")
    overall, groups = pd.DataFrame(overall), pd.DataFrame(groups)
    overall.round(4).to_csv(output_dir / "overall.csv", index=False)
    groups.round(4).to_csv(output_dir / "groups.csv", index=False)
    return overall, groups


def summarize(overall: pd.DataFrame, groups: pd.DataFrame, output_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Average over seeds and name each model's worst group, then write both tables."""
    keys = ["model", "precision", "calibration"]
    metrics = ["auroc", "ece", "brier", "sensitivity", "flip_rate_vs_fp32"]
    summary = overall.groupby(keys, sort=False)[metrics].mean().reset_index()
    summary.insert(3, "seeds", overall.groupby(keys, sort=False).size().to_numpy())
    big = groups[groups["group_size"] >= MIN_GROUP_SIZE]
    by_group = big.groupby(keys + ["subgroup_type", "subgroup"], sort=False)[["auroc", "group_size"]].mean().reset_index()
    worst = by_group.loc[by_group.groupby(keys + ["subgroup_type"], sort=False)["auroc"].idxmin()]
    summary.round(4).to_csv(output_dir / "summary.csv", index=False)
    worst.round(4).to_csv(output_dir / "worst_groups.csv", index=False)
    return summary, worst


def write_report(split: str, summary: pd.DataFrame, worst: pd.DataFrame, output_dir: Path) -> None:
    """Write a short Markdown report of the seed-averaged tables."""
    def table(frame: pd.DataFrame) -> str:
        shown = frame.copy()
        for column in ("auroc", "ece", "brier", "sensitivity", "flip_rate_vs_fp32"):
            if column in shown:
                shown[column] = (shown[column] * 100).round(2)
        lines = ["| " + " | ".join(shown.columns) + " |", "|" + "---|" * len(shown.columns)]
        lines += ["| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |" for row in shown.to_numpy()]
        return "\n".join(lines)

    text = f"""# Final audit, {split}

Every score is for the SHD output on the {split} ECGs, times 100. Student rows are the mean of
seeds 42 to 47. Sensitivity and flip rate use the Validation cutoff that flags
{TARGET_SENSITIVITY:.0%} of SHD patients. Flip rate is the share of patients whose flag differs
from the FP32 Student of the same seed. Calibration error (ece) uses 10 equal-count bins.

## Overall

{table(summary)}

## Worst group by type

Groups with fewer than {MIN_GROUP_SIZE} ECGs are left out of this table. `groups.csv` lists
every group.

{table(worst)}
"""
    (output_dir / "report.md").write_text(text)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=("val", "test"))
    parser.add_argument("--runs-root", type=Path, default=Path("runs"))
    parser.add_argument("--output-dir", type=Path, help="Defaults to results/audit/<split>")
    args = parser.parse_args(argv)
    output_dir = args.output_dir or Path("results/audit") / args.split
    output_dir.mkdir(parents=True, exist_ok=True)
    overall, groups = audit(args.runs_root, args.split, output_dir)
    summary, worst = summarize(overall, groups, output_dir)
    write_report(args.split, summary, worst, output_dir)
    print((summary.set_index(["model", "precision", "calibration"]) * 1).round(4).to_string())


if __name__ == "__main__":
    main()
