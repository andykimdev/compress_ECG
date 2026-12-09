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


def compare_prediction_runs(prediction_runs, prediction_group_metrics):
    """
    Compare SHD ROC-AUC and Brier score across saved prediction runs.

    Args:
        prediction_runs: Mapping of run name to PredictionRun.
        prediction_group_metrics: Mapping of run name to the group metrics returned
            by write_scorecard.

    Returns:
        A tuple of:
        - one DataFrame comparing every run overall;
        - a list of DataFrames comparing every run within each AUDIT_COLUMNS subgroup.
    """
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

    return overall, group_comparisons


if __name__ == "__main__":
    runs_dirs = [
        "runs/teacher/test",
        "runs/mini/test",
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


