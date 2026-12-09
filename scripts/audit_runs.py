import argparse
from pathlib import Path
import pandas as pd

from compress_ecg.audit import write_scorecard
from compress_ecg.data import AUDIT_COLUMNS, LABEL_COLUMNS, SHD_INDEX

"""
python scripts/run_baseline.py --model mini --split test
python scripts/run_quantize.py --student results/student/stand_in/mini_teacher_phoenix_s42/best_student.pt --with-test
time python scripts/run_teacher.py --device cpu --checkpoint $TEACHER/best.pt   --run-id soup6_lr1e-05_hlr0.0001_do0.5_tab_ema0.999_ev4_byshd --score-splits val
python scripts/run_quantize.py --student results/student/stand_in/mini_teacher_phoenix_s42/best_student.pt --with-test
"""


def main() -> None:
    pass

def compare_prediction_runs(
    prediction_runs,
    prediction_group_metrics,
    *,
    subgroup_layout="wide",
    profile_path: str | Path = "results/profiling/profile.csv",
):
    """
    Compare SHD ROC-AUC and Brier score across saved prediction runs.

    Args:
        prediction_runs: Mapping of run name to PredictionRun.
        prediction_group_metrics: Mapping of run name to the group metrics returned
            by write_scorecard.
        subgroup_layout: "wide" gives one row per run and one column per subgroup
            metric. "long" gives one row per run/subgroup pair.
        profile_path: Profile CSV containing model, batch_size, latency_mean_ms,
            and parameter_count. Missing files/models leave profile columns empty.

    Returns:
        A tuple of:
        - one DataFrame comparing every run overall;
        - a list of DataFrames comparing every run within each AUDIT_COLUMNS subgroup.
    """
    if subgroup_layout not in ("wide", "long"):
        raise ValueError("subgroup_layout must be 'wide' or 'long'")
    shd_label = LABEL_COLUMNS[SHD_INDEX]

    overall_rows = []
    for run_name, run in prediction_runs.items():
        shd_metrics = run.metrics[shd_label]
        overall_rows.append({
            "run": run_name,
            "shd_auroc": shd_metrics["auroc"],
            "shd_brier": shd_metrics["brier"],
        })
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
                    row[f"{subgroup_key}_shd_auroc"] = shd_metrics["auroc"]
                    row[f"{subgroup_key}_shd_brier"] = shd_metrics["brier"]
                subgroup_wide[run_name] = row
            group_comparisons.append(pd.DataFrame(subgroup_wide.values()))
        else:
            group_rows = []
            for run_name, group_metrics in prediction_group_metrics.items():
                partition_metrics = group_metrics.get(subgroup_column, {})
                for subgroup_name, label_metrics in partition_metrics.items():
                    shd_metrics = label_metrics[shd_label]
                    group_rows.append({
                        "subgroup_type": subgroup_column,
                        "subgroup": subgroup_name,
                        "run": run_name,
                        "shd_auroc": shd_metrics["auroc"],
                        "shd_brier": shd_metrics["brier"],
                    })
            group_comparisons.append(pd.DataFrame(
                group_rows,
                columns=["subgroup_type", "subgroup", "run", "shd_auroc", "shd_brier"],
            ))

    overall = add_profile_metrics(overall, profile_path)
    group_comparisons = [
        add_profile_metrics(comparison, profile_path)
        for comparison in group_comparisons
    ]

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
        rows.append({
            "model": str(model_name),
            "mean_latency_ms": pd.to_numeric(rows_for_model["latency_mean_ms"], errors="coerce").mean(),
            "parameter_count": pd.to_numeric(rows_for_model["parameter_count"], errors="coerce").dropna().iloc[0]
            if pd.to_numeric(rows_for_model["parameter_count"], errors="coerce").notna().any()
            else None,
        })
    return pd.DataFrame(rows)


def add_profile_metrics(comparison: pd.DataFrame, profile_path: str | Path) -> pd.DataFrame:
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
            result.at[index, "mean_latency_ms"] = profile_by_model.at[model_name, "mean_latency_ms"]
            result.at[index, "parameter_count"] = profile_by_model.at[model_name, "parameter_count"]
    return result


if __name__ == "__main__":
    runs_dirs = [
        "runs/mini/test",
        "runs/teacher/test",
        "runs/student/test",
        "runs/student_fp16/test",
    ]
    output_dir = Path("audit_results")
    profile_path = Path("results/profiling/profile.csv")

    prediction_runs = {}
    prediction_group_metrics = {}
    for run_dir in runs_dirs:
        run_name = "_".join(run_dir.split("/")[-2:])
        run_output_dir = output_dir / run_name
        run_output_dir.mkdir(parents=True, exist_ok=True)
        print(f"Writing scorecard for {run_name}")
        prediction_run, group_metrics = write_scorecard(run_dir, output_dir / run_name)
        prediction_runs[run_name] = prediction_run
        prediction_group_metrics[run_name] = group_metrics

    overall_comparison, subgroup_comparisons = compare_prediction_runs(
        prediction_runs,
        prediction_group_metrics,
        profile_path=profile_path,
    )
    _, subgroup_comparisons_by_row = compare_prediction_runs(
        prediction_runs,
        prediction_group_metrics,
        subgroup_layout="long",
        profile_path=profile_path,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    overall_comparison.to_csv(output_dir / "overall_comparison.csv", index=False)

    subgroup_percentage_gaps = compare_subgroup_percentage_gaps(prediction_group_metrics)
    subgroup_percentage_gaps.to_csv(output_dir / "subgroup_percentage_gaps.csv", index=False)


