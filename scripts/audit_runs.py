import argparse
from pathlib import Path
import pandas as pd

from compress_ecg.audit import write_scorecard
from compress_ecg.data import AUDIT_COLUMNS, LABEL_COLUMNS, SHD_INDEX


def main() -> None:
    pass
    #parser = argparse.ArgumentParser(description=__doc__)
    #parser.add_argument("--runs-root", default="runs/dummy", help="Use runs in Phase 2")
    #parser.add_argument("--output-dir", default="results/dummy_audit", help="Use results/audit in Phase 2")
    #args = parser.parse_args()
    #print(write_scorecard(args.runs_root, args.output_dir))


def compare_prediction_runs(prediction_runs, prediction_group_metrics, *, subgroup_layout="wide"):
    """
    Compare SHD ROC-AUC and Brier score across saved prediction runs.

    Args:
        prediction_runs: Mapping of run name to PredictionRun.
        prediction_group_metrics: Mapping of run name to the group metrics returned
            by write_scorecard.
        subgroup_layout: "wide" gives one row per run and one column per subgroup
            metric. "long" gives one row per run/subgroup pair.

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

    return overall, group_comparisons


if __name__ == "__main__":
    runs_dirs = [
        "runs/mini/test",
        "runs/teacher/test",
        "runs/student/test",
        "runs/student_fp16/test",
    ]
    output_dir = Path("audit_results")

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

    overall_comparison, subgroup_comparisons = compare_prediction_runs(prediction_runs, prediction_group_metrics)
    _, subgroup_comparisons_by_row = compare_prediction_runs(
        prediction_runs,
        prediction_group_metrics,
        subgroup_layout="long",
    )


