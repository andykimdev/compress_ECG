import argparse
import json
import shutil
from pathlib import Path

import matplotlib
import pandas as pd

from compress_ecg.audit import adaptive_calibration_error, write_scorecard
from compress_ecg.data import AUDIT_COLUMNS, LABEL_COLUMNS, SHD_INDEX

"""
python scripts/run_baseline.py --model mini --split test
python scripts/run_quantize.py --student results/student/stand_in/mini_teacher_phoenix_s42/best_student.pt --with-test
time python scripts/run_teacher.py --device cpu --checkpoint $TEACHER/best.pt   --run-id soup6_lr1e-05_hlr0.0001_do0.5_tab_ema0.999_ev4_byshd --score-splits val
python scripts/run_quantize.py --student results/student/stand_in/mini_teacher_phoenix_s42/best_student.pt --with-test
"""


def compare_prediction_runs(
    prediction_runs,
    prediction_group_metrics,
    prediction_score_metrics=None,
    *,
    subgroup_layout="wide",
    profile_path: str | Path = "results/profiling/profile.csv",
):
    """
    Compare SHD ROC-AUC, adaptive-bin calibration error, and Brier score across runs.

    Args:
        prediction_runs: Mapping of run name to PredictionRun.
        prediction_group_metrics: Mapping of run name to group metrics.
        prediction_score_metrics: Optional mapping of run name to score_run DataFrames.
        subgroup_layout: "wide" gives one row per run and one column per subgroup
            metric. "long" gives one row per run/subgroup pair.
        profile_path: Profile CSV containing model, batch-size latency and parameter count.

    Returns:
        A tuple of the overall comparison and subgroup comparisons.
    """
    # Also accept (prediction_runs, prediction_score_metrics, prediction_group_metrics)
    # for callers that place overall scores second.
    if prediction_score_metrics is not None:
        first_values = (
            list(prediction_group_metrics.values()) if prediction_group_metrics else []
        )
        second_values = (
            list(prediction_score_metrics.values()) if prediction_score_metrics else []
        )
        if first_values and isinstance(first_values[0], pd.DataFrame) and second_values:
            prediction_group_metrics, prediction_score_metrics = (
                prediction_score_metrics,
                prediction_group_metrics,
            )

    if subgroup_layout not in ("wide", "long"):
        raise ValueError("subgroup_layout must be 'wide' or 'long'")
    shd_label = LABEL_COLUMNS[SHD_INDEX]

    overall_rows = []
    for run_name, run in prediction_runs.items():
        shd_metrics = run.metrics[shd_label]
        ece = None
        if prediction_score_metrics is not None:
            score_table = prediction_score_metrics.get(run_name)
            if isinstance(score_table, pd.DataFrame):
                shd_rows = score_table.loc[score_table["label"] == shd_label]
                if not shd_rows.empty:
                    if "ece" in shd_rows.columns:
                        ece = shd_rows.iloc[0]["ece"]
                    elif "calibration_error" in shd_rows.columns:
                        ece = shd_rows.iloc[0]["calibration_error"]
            elif isinstance(score_table, dict):
                label_score = score_table.get(shd_label, {})
                ece = label_score.get("ece", label_score.get("calibration_error"))
        if ece is None:
            ece = adaptive_calibration_error(run)

        overall_rows.append(
            {
                "run": run_name,
                "auroc": shd_metrics["auroc"],
                "brier": shd_metrics["brier"],
                "ece": ece,
            }
        )
    overall = pd.DataFrame(overall_rows)

    group_comparisons = []
    for subgroup_column in AUDIT_COLUMNS:
        if subgroup_layout == "wide":
            subgroup_wide = {}
            for run_name, group_metrics in prediction_group_metrics.items():
                partition_metrics = group_metrics.get(subgroup_column, {})
                row = {"run": run_name}
                for subgroup_name, label_metrics in partition_metrics.items():
                    shd_metrics = label_metrics[shd_label]
                    subgroup_key = str(subgroup_name)
                    row[f"{subgroup_key}_auroc"] = shd_metrics["auroc"]
                    row[f"{subgroup_key}_brier"] = shd_metrics["brier"]
                    row[f"{subgroup_key}_ece"] = shd_metrics.get(
                        "ece", shd_metrics.get("calibration_error")
                    )
                    row[f"{subgroup_key}_group_size"] = shd_metrics.get("group_size")
                subgroup_wide[run_name] = row
            group_comparisons.append(pd.DataFrame(subgroup_wide.values()))
        else:
            group_rows = []
            for run_name, group_metrics in prediction_group_metrics.items():
                partition_metrics = group_metrics.get(subgroup_column, {})
                for subgroup_name, label_metrics in partition_metrics.items():
                    shd_metrics = label_metrics[shd_label]
                    group_rows.append(
                        {
                            "subgroup_type": subgroup_column,
                            "subgroup": subgroup_name,
                            "run": run_name,
                            "auroc": shd_metrics["auroc"],
                            "brier": shd_metrics["brier"],
                            "ece": shd_metrics.get(
                                "ece", shd_metrics.get("calibration_error")
                            ),
                            "group_size": shd_metrics.get("group_size"),
                        }
                    )
            group_comparisons.append(
                pd.DataFrame(
                    group_rows,
                    columns=[
                        "subgroup_type",
                        "subgroup",
                        "run",
                        "auroc",
                        "brier",
                        "ece",
                        "group_size",
                    ],
                )
            )

    overall = add_profile_metrics(overall, profile_path)
    # group_comparisons = [
    #    add_profile_metrics(comparison, profile_path)
    #    for comparison in group_comparisons
    # ]

    return overall, group_comparisons


def compare_subgroup_percentage_gaps(prediction_group_metrics: dict) -> pd.DataFrame:
    """Build one row per model with the percentage gap summary for each audit group."""
    rows = []
    for run_name, group_metrics in prediction_group_metrics.items():
        row = {"run": run_name}
        summaries = group_metrics.get("subgroup_summary", {})
        for subgroup_column in AUDIT_COLUMNS:
            summary = summaries.get(subgroup_column, {})
            row[f"{subgroup_column}_percentage_gap"] = summary.get("percentage_gap")
            row[f"{subgroup_column}_best_subgroup"] = summary.get("best_subgroup")
            row[f"{subgroup_column}_worst_subgroup"] = summary.get("worst_subgroup")
        rows.append(row)
    return pd.DataFrame(rows)


def profile_model_name(run_name: str) -> str:
    """Map a run name such as mini_test or student_fp16_test to its profile model name."""
    for suffix in ("_train", "_val", "_test"):
        if run_name.endswith(suffix):
            return run_name[: -len(suffix)]
    return run_name


def load_profile_metrics(profile_path: str | Path) -> pd.DataFrame:
    """
    Load profiling metrics for batch size 1, keyed by model name.

    If multiple profile rows exist for one model, latency_mean_ms is averaged across
    them and parameter_count is taken as the first consistent value.
    """
    path = Path(profile_path)
    if not path.is_file():
        return pd.DataFrame(columns=["model", "mean_latency_ms", "parameter_count"])

    profile = pd.read_csv(path)
    required = {"model", "batch_size", "latency_mean_ms", "parameter_count"}
    missing = required.difference(profile.columns)
    if missing:
        raise ValueError(f"Profile CSV is missing columns: {sorted(missing)}")

    batch_one = profile.loc[pd.to_numeric(profile["batch_size"], errors="coerce") == 1]
    if batch_one.empty:
        return pd.DataFrame(columns=["model", "mean_latency_ms", "parameter_count"])

    rows = []
    for model_name, rows_for_model in batch_one.groupby("model", sort=True):
        rows.append(
            {
                "model": str(model_name),
                "mean_latency_ms": pd.to_numeric(
                    rows_for_model["latency_mean_ms"], errors="coerce"
                ).mean(),
                "parameter_count": pd.to_numeric(
                    rows_for_model["parameter_count"], errors="coerce"
                )
                .dropna()
                .iloc[0]
                if pd.to_numeric(rows_for_model["parameter_count"], errors="coerce")
                .notna()
                .any()
                else None,
            }
        )
    return pd.DataFrame(rows)


def add_profile_metrics(
    comparison: pd.DataFrame, profile_path: str | Path
) -> pd.DataFrame:
    """Add batch-size-1 latency and parameter count columns to a run comparison."""
    result = comparison.copy()
    result["mean_latency_ms"] = None
    result["parameter_count"] = None

    profile_metrics = load_profile_metrics(profile_path)
    if profile_metrics.empty:
        return result

    profile_by_model = profile_metrics.set_index("model")
    for index, run_name in result["run"].items():
        model_name = profile_model_name(str(run_name))
        if model_name in profile_by_model.index:
            result.at[index, "mean_latency_ms"] = profile_by_model.at[
                model_name, "mean_latency_ms"
            ]
            result.at[index, "parameter_count"] = profile_by_model.at[
                model_name, "parameter_count"
            ]
    return result


def _markdown_table(frame: pd.DataFrame) -> str:
    """Render a small DataFrame as a Markdown table without extra dependencies."""
    if frame is None or frame.empty:
        return "_No data available._"

    columns = [str(column) for column in frame.columns]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for _, row in frame.iterrows():
        values = []
        for column in frame.columns:
            value = row[column]
            if pd.isna(value):
                text = ""
            elif isinstance(value, float):
                text = f"{value:.6g}"
            else:
                text = str(value)
            text = text.replace("|", "\\|").replace("\n", " ")
            values.append(text)
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def create_markdown_report(
    overall_comparison: pd.DataFrame,
    subgroup_comparisons_by_row,
    output_dir: str | Path = "audit_results",
    *,
    output_path: str | Path | None = None,
    report_path: str | Path | None = None,
    run_output_dirs: dict[str, str | Path] | None = None,
) -> Path:
    """Create a Markdown audit report with overall, per-run subgroup, and plot sections.

    Args:
        overall_comparison: One row per run with overall metrics.
        subgroup_comparisons_by_row: A long-format DataFrame, or the list of
            long-format DataFrames returned by compare_prediction_runs.
        output_dir: Base output directory containing per-run scorecard folders.
        output_path: Optional exact report file path. Defaults to
            output_dir/report/report.md.
        report_path: Deprecated alias for output_path.
        run_output_dirs: Optional mapping of run names to their scorecard directories.

    Returns:
        The path of the written Markdown report.
    """
    base_dir = Path(output_dir)
    report_dir = base_dir / "report"
    if output_path is not None:
        report_path = Path(output_path)
        report_dir = report_path.parent
    elif report_path is not None:
        report_path = Path(report_path)
        report_dir = report_path.parent
    else:
        report_path = report_dir / "report.md"
    report_dir.mkdir(parents=True, exist_ok=True)
    for legacy_plot in report_dir.glob("*_calibration.png"):
        legacy_plot.unlink()

    overall = (
        overall_comparison.copy() if overall_comparison is not None else pd.DataFrame()
    )
    if not overall.empty:
        overall = overall.copy()

    if isinstance(subgroup_comparisons_by_row, pd.DataFrame):
        subgroup_frames = [subgroup_comparisons_by_row]
    elif subgroup_comparisons_by_row is None:
        subgroup_frames = []
    else:
        subgroup_frames = [
            frame
            for frame in subgroup_comparisons_by_row
            if isinstance(frame, pd.DataFrame)
        ]

    subgroup = (
        pd.concat(subgroup_frames, ignore_index=True)
        if subgroup_frames
        else pd.DataFrame()
    )

    lines = ["# Audit Report", "", "## Overall Comparison", ""]
    lines.append(_markdown_table(overall))
    lines.extend(["", "## Subgroup Comparisons by Run", ""])

    run_names = []
    if "run" in overall.columns:
        run_names.extend(str(run) for run in overall["run"].dropna().unique())
    if "run" in subgroup.columns:
        run_names.extend(str(run) for run in subgroup["run"].dropna().unique())
    run_names = list(dict.fromkeys(run_names))

    if not run_names:
        lines.append("_No run results available._")
    else:
        for run_name in run_names:
            lines.extend([f"### {run_name}", ""])

            if "run" in subgroup.columns:
                run_subgroup = subgroup.loc[
                    subgroup["run"].astype(str).eq(run_name)
                ].copy()
                sort_columns = [
                    column
                    for column in ("subgroup_type", "subgroup")
                    if column in run_subgroup.columns
                ]
                if sort_columns:
                    run_subgroup = run_subgroup.sort_values(
                        sort_columns, na_position="last"
                    )
                if "run" in run_subgroup.columns:
                    run_subgroup = run_subgroup.drop(columns=["run"])
                lines.extend(
                    ["#### Subgroup Metrics", "", _markdown_table(run_subgroup), ""]
                )

            lines.extend(["#### Calibration Plot", ""])
            if run_output_dirs and run_name in run_output_dirs:
                run_dir = Path(run_output_dirs[run_name])
            else:
                run_dir = base_dir / run_name
            plot_path = run_dir / "shd_calibration.png"

            if plot_path.is_file():
                safe_run_name = "".join(
                    character if character.isalnum() or character in "._-" else "_"
                    for character in run_name
                )
                report_plot_path = report_dir / f"{safe_run_name}_shd_calibration.png"
                shutil.copy2(plot_path, report_plot_path)
                try:
                    plot_text = (
                        report_plot_path.resolve()
                        .relative_to(report_path.resolve().parent)
                        .as_posix()
                    )
                except ValueError:
                    plot_text = report_plot_path.resolve().as_posix()
                lines.extend([f"![Calibration plot for {run_name}]({plot_text})", ""])
            else:
                lines.append("_Calibration plot unavailable._")

    report_path.write_text("\n".join(lines).rstrip() + "\n")
    return report_path


write_markdown_report = create_markdown_report
generate_markdown_report = create_markdown_report
write_audit_report = create_markdown_report
create_audit_report = create_markdown_report
write_final_report = create_markdown_report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Write aggregate ECG audit tables and plots.")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--runs-root", type=Path, default=Path("runs"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--profile-path", type=Path, default=Path("results/profiling/profile.csv"))
    args = parser.parse_args(argv)
    models = ("mini", "teacher", "student", "student_fp16", "student_int8_post")
    runs_dirs = {f"{model}_{args.split}": args.runs_root / model / args.split for model in models}
    output_dir = args.output_dir or Path("audit_results" if args.split == "test" else "runs/audit_val")
    for run_dir in runs_dirs.values():
        manifest_path = run_dir / "manifest.json"
        if not manifest_path.is_file():
            parser.error(f"missing saved run manifest: {manifest_path}")
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("split") != args.split:
            parser.error(f"{manifest_path} does not identify split {args.split!r}")

    matplotlib.use("Agg")
    prediction_runs = {}
    prediction_group_metrics = {}
    prediction_score_metrics = {}
    for run_name, run_dir in runs_dirs.items():
        run_output_dir = output_dir / run_name
        run_output_dir.mkdir(parents=True, exist_ok=True)
        print(f"Writing scorecard for {run_name}")
        prediction_run, score_metrics, group_metrics = write_scorecard(
            run_dir, output_dir / run_name
        )
        prediction_runs[run_name] = prediction_run
        prediction_score_metrics[run_name] = score_metrics
        prediction_group_metrics[run_name] = group_metrics

    overall_comparison, subgroup_comparisons = compare_prediction_runs(
        prediction_runs,
        prediction_group_metrics,
        prediction_score_metrics,
        subgroup_layout="long",
        profile_path=args.profile_path,
    )
    subgroup_comparisons_by_row = pd.concat(subgroup_comparisons, ignore_index=True)
    overall_comparison.to_csv(output_dir / "overall_comparison.csv", index=False)
    subgroup_comparisons_by_row.to_csv(output_dir / "subgroup_comparison.csv", index=False)

    subgroup_percentage_gaps = compare_subgroup_percentage_gaps(
        prediction_group_metrics
    )
    subgroup_percentage_gaps.to_csv(
        output_dir / "subgroup_percentage_gaps.csv", index=False
    )
    print(overall_comparison)
    print(subgroup_comparisons_by_row)

    # Generate Markdown report
    create_markdown_report(
        overall_comparison,
        subgroup_comparisons_by_row,
        output_dir=output_dir,
        run_output_dirs={
            run_name: output_dir / run_name for run_name in prediction_runs
        },
    )


if __name__ == "__main__":
    main()
