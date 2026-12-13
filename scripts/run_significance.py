#!/usr/bin/env python3
"""
Put 95% intervals and significance tests on every number in FINAL_RESULTS.md.

Purpose:
- On a split, redraw patients 2,000 times, the same draw for every model, and give each quality
  number an interval and each model comparison a paired interval and p-value.
- Compare groups of training seeds with Welch's t-test, from their committed Validation scores.
- Compare INT8 Students made from different draws of calibration ECGs.

Special Notes:
- The split part reads patient-level runs, so run it where the runs live. Every part writes
  aggregate tables only, under results/significance.
- Reading saved Test predictions again does not score Test again: no model runs, and no choice
  depends on the result.
- Install first: pip install -e .
"""

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from compress_ecg.audit import _adaptive_calibration_error, recalibrate
from compress_ecg.data import SHD_INDEX
from compress_ecg.significance import bootstrap, patient_draws, sign_test, summarize_draws, welch_test

AUDIT = Path(__file__).with_name("run_final_audit.py")
GROUPS = {"age 80 to 89": (80, 89), "age 90 to 99": (90, 99)}
# Comparisons are first minus second, on rows named (model, precision, calibration).
COMPARISONS = [
    ("auroc", ("Student", "fp32", "none"), ("Teacher", "fp32", "none")),
    ("auroc", ("Student", "fp32", "none"), ("EchoNext-Mini", "fp32", "none")),
    ("auroc", ("Teacher", "fp32", "none"), ("EchoNext-Mini", "fp32", "none")),
    ("auroc", ("Student", "fp16", "none"), ("Student", "fp32", "none")),
    ("auroc", ("Student", "int8", "none"), ("Student", "fp32", "none")),
    ("brier", ("Student", "fp32", "none"), ("Teacher", "fp32", "none")),
    ("ece", ("Student", "fp32", "none"), ("Teacher", "fp32", "none")),
    ("ece", ("Student", "int8", "none"), ("Student", "fp32", "none")),
    ("sensitivity", ("Student", "int8", "none"), ("Student", "fp32", "none")),
    ("auroc age 80 to 89", ("Student", "fp32", "none"), ("Teacher", "fp32", "none")),
    ("auroc age 80 to 89", ("Student", "fp32", "none"), ("EchoNext-Mini", "fp32", "none")),
    ("auroc age 90 to 99", ("Student", "fp32", "none"), ("Teacher", "fp32", "none")),
    ("auroc age 90 to 99", ("Student", "fp32", "none"), ("EchoNext-Mini", "fp32", "none")),
]
RECALIBRATION_COMPARISONS = [
    ("ece", (model, precision, "recalibrated"), (model, precision, "none"))
    for model, precision in [("Teacher", "fp32"), ("EchoNext-Mini", "fp32"), ("Student", "fp32"),
                             ("Student", "fp16"), ("Student", "int8")]
]
# Seed groups on Validation: (name, folder pattern under results/student).
SEED_GROUPS = {
    "Student 0.25, class VM": "student_hlw0.25_s*",
    "Student 0.25, lab GPU retrain": "lab_retrain/student_hlw0.25_s*",
    "Student 0.5, lab GPU": "student_distill_s*",
    "Student labels only, lab GPU": "student_labels_only_s*",
}
SEED_COMPARISONS = [
    ("Student 0.25, lab GPU retrain", "Student 0.25, class VM", "Same settings on two machines"),
    ("Student 0.25, lab GPU retrain", "Student 0.5, lab GPU", "Label weight 0.25 vs 0.5, one machine"),
    ("Student 0.25, lab GPU retrain", "Student labels only, lab GPU", "Distillation vs labels only, one machine"),
    ("Student 0.5, lab GPU", "Student labels only, lab GPU", "Distillation vs labels only, one machine"),
]


def load_audit():
    """Load the final audit script, which knows where every final run lives."""
    spec = importlib.util.spec_from_file_location("run_final_audit", AUDIT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def shd_arrays(run) -> tuple[np.ndarray, np.ndarray]:
    """Return the observed SHD labels and probabilities of a run sorted by row ID."""
    observed = run.arrays["label_mask"][:, SHD_INDEX]
    return run.arrays["labels"][observed, SHD_INDEX], run.arrays["probabilities"][observed, SHD_INDEX]


def collect_runs(runs_root: Path, split: str) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    """
    Load every final run on a split, with its cutoff and its FP32 reference.

    Returns:
        Runs keyed by (model, precision, calibration, seed), then the labels, patient keys, and
        ages of the shared rows.
    """
    audit = load_audit()
    calibrations = ("none", "recalibrated") if split == "test" else ("none",)
    runs, cutoffs, reference = {}, {}, None
    for entry in audit.final_models(runs_root, split):
        val_run = audit.sorted_by_row(audit.load_run(entry["folder"] / "val"))
        run = audit.sorted_by_row(audit.load_run(entry["path"]))
        if reference is None:
            reference = run
        if not np.array_equal(run.arrays["row_id"], reference.arrays["row_id"]):
            raise ValueError(f"{entry['path']} covers different ECGs")
        if entry["model"] != "Student" or entry["precision"] == "fp32":
            cutoffs[(entry["model"], entry["seed"])] = audit.validation_cutoff(val_run)
        for calibration in calibrations:
            scored = recalibrate(val_run, run) if calibration == "recalibrated" else run
            runs[(entry["model"], entry["precision"], calibration, entry["seed"])] = {
                "probabilities": shd_arrays(scored)[1], "cutoff": cutoffs[(entry["model"], entry["seed"])],
            }
    labels, _ = shd_arrays(reference)
    observed = reference.arrays["label_mask"][:, SHD_INDEX]
    keys = reference.arrays["patient_key"][observed]
    ages = pd.to_numeric(reference.metadata["age_at_ecg"], errors="coerce").to_numpy()[observed]
    return runs, labels, keys, ages


def run_metrics(labels: np.ndarray, runs: dict, ages: np.ndarray) -> dict:
    """Return one statistic per run and metric, each taking row indices."""
    def auroc(p, rows):
        y = labels[rows]
        return roc_auc_score(y, p[rows]) if 0 < y.sum() < y.size else np.nan

    metrics = {}
    for key, run in runs.items():
        model, precision, calibration, seed = key
        p, cutoff = run["probabilities"], run["cutoff"]
        metrics[(key, "ece")] = lambda rows, p=p: _adaptive_calibration_error(labels[rows], p[rows], bins=10)
        metrics[(key, "brier")] = lambda rows, p=p: float(np.mean((p[rows] - labels[rows]) ** 2))
        metrics[(key, "sensitivity")] = (
            lambda rows, p=p, c=cutoff: float(np.mean(p[rows][labels[rows] == 1] >= c)))
        if calibration == "none":
            metrics[(key, "auroc")] = lambda rows, p=p: auroc(p, rows)
            for name, (low, high) in GROUPS.items():
                in_group = (ages >= low) & (ages <= high)
                metrics[(key, f"auroc {name}")] = (
                    lambda rows, p=p, g=in_group: auroc(p, rows[g[rows]]))
        if model == "Student" and precision != "fp32":
            base = runs[("Student", "fp32", calibration, seed)]["probabilities"]
            metrics[(key, "flip_rate")] = (
                lambda rows, p=p, b=base, c=cutoff: float(np.mean((p[rows] >= c) != (b[rows] >= c))))
    return metrics


def significance_on_split(runs_root: Path, split: str, output_dir: Path, n_draws: int, seed: int) -> None:
    """Write estimates, paired comparisons, and per-seed sign tests for one split."""
    runs, labels, keys, ages = collect_runs(runs_root, split)
    draws = patient_draws(keys, n_draws, seed)
    values = {}
    for (key, metric), statistic in run_metrics(labels, runs, ages).items():
        values[(key, metric)] = bootstrap(statistic, draws, labels.size)
    rows = {}
    for (key, metric), (estimate, drawn) in values.items():
        rows.setdefault((key[:3], metric), []).append((estimate, drawn))
    estimates, pooled = [], {}
    for (row, metric), parts in rows.items():
        estimate = float(np.mean([part[0] for part in parts]))
        drawn = np.mean([part[1] for part in parts], axis=0)
        pooled[(row, metric)] = (estimate, drawn)
        summary = summarize_draws(estimate, drawn)
        estimates.append({"model": row[0], "precision": row[1], "calibration": row[2], "metric": metric,
                          "seeds": len(parts), "estimate": summary["estimate"],
                          "ci_low": summary["ci_low"], "ci_high": summary["ci_high"]})
    comparisons = COMPARISONS + (RECALIBRATION_COMPARISONS if split == "test" else [])
    compared = []
    for metric, first, second in comparisons:
        a, b = pooled[(first, metric)], pooled[(second, metric)]
        summary = summarize_draws(a[0] - b[0], a[1] - b[1])
        compared.append({"metric": metric, "first": " ".join(first), "second": " ".join(second), **summary})
    seed_tests = []
    for metric, first, second in comparisons:
        if first[0] != "Student":
            continue
        differences = []
        for seed_value in sorted({key[3] for key in runs if key[:3] == first}):
            # A Student is paired with the same seed. The Teacher and Mini have one model each.
            other_seed = seed_value if second[0] == "Student" else None
            first_value = values[((*first, seed_value), metric)][0]
            differences.append(first_value - values[((*second, other_seed), metric)][0])
        seed_tests.append({"metric": metric, "first": " ".join(first), "second": " ".join(second),
                           "per_seed": json.dumps([round(d, 5) for d in differences]), **sign_test(differences)})
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(estimates).round(5).to_csv(output_dir / "estimates.csv", index=False)
    pd.DataFrame(compared).round(5).to_csv(output_dir / "comparisons.csv", index=False)
    pd.DataFrame(seed_tests).round(5).to_csv(output_dir / "seed_sign_tests.csv", index=False)


def seed_scores(results_root: Path, pattern: str) -> list[float]:
    """Return the Validation SHD AUROC of every seed folder that matches a pattern."""
    scores = []
    for path in sorted(results_root.glob(f"{pattern}/val_metrics.json")):
        metrics = json.loads(path.read_text())
        scores.append(float(metrics["shd_moderate_or_greater_flag"]["auroc"]))
    return scores


def seed_group_tests(results_root: Path, output_dir: Path) -> None:
    """Write Welch's t-tests between groups of training seeds on Validation."""
    groups = {name: seed_scores(results_root, pattern) for name, pattern in SEED_GROUPS.items()}
    rows = []
    for first, second, question in SEED_COMPARISONS:
        if len(groups[first]) < 2 or len(groups[second]) < 2:
            raise ValueError(f"Missing seeds for {first} or {second}")
        rows.append({"question": question, "first": first, "second": second, **welch_test(groups[first], groups[second])})
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).round(5).to_csv(output_dir / "seed_groups.csv", index=False)


def int8_draw_table(runs_root: Path, output_dir: Path) -> None:
    """Write the Validation AUROC of INT8 Students made from different calibration draws."""
    rows = []
    for path in sorted(runs_root.glob("**/student_int8_post/val/metrics.json")):
        manifest = json.loads((path.parent / "manifest.json").read_text())
        draw = manifest.get("calibration_seed", 42)
        seed = next(int(part.split("_s")[-1]) for part in path.parts if "student_hlw0.25_s" in part)
        auroc = json.loads(path.read_text())["shd_moderate_or_greater_flag"]["auroc"]
        rows.append({"student_seed": seed, "calibration_draw": draw, "folder": str(path.parent.parent.parent), "auroc": auroc})
    table = pd.DataFrame(rows).sort_values(["student_seed", "calibration_draw"])
    output_dir.mkdir(parents=True, exist_ok=True)
    table.drop(columns="folder").round(5).to_csv(output_dir / "int8_calibration_draws.csv", index=False)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("val", "test"), help="Redraw patients on this split")
    parser.add_argument("--seed-groups", action="store_true", help="Run Welch's t-tests on seed groups")
    parser.add_argument("--int8-draws", type=Path, help="Runs root holding INT8 Students from several draws")
    parser.add_argument("--runs-root", type=Path, default=Path("runs"))
    parser.add_argument("--results-root", type=Path, default=Path("results/student"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/significance"))
    parser.add_argument("--draws", type=int, default=2000, help="Redraws of the patients")
    parser.add_argument("--seed", type=int, default=0, help="Seed of the redraws")
    args = parser.parse_args(argv)
    if not (args.split or args.seed_groups or args.int8_draws):
        parser.error("Choose --split, --seed-groups, or --int8-draws")
    if args.split:
        significance_on_split(args.runs_root, args.split, args.output_dir / args.split, args.draws, args.seed)
    if args.seed_groups:
        seed_group_tests(args.results_root, args.output_dir)
    if args.int8_draws:
        int8_draw_table(args.int8_draws, args.output_dir)


if __name__ == "__main__":
    main()
