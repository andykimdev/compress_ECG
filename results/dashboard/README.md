# Dashboard export

Columbia's Weights & Biases organization does not allow public projects. This folder is a static copy
of the saved report so graders can see it without an invite.

- **Saved report:** [Baseline vs optimized: Teacher, EchoNext-Mini and the final Student](https://forge.coreweave.com/wandb/kk3851-columbia-university/compress-ecg/reports/--VmlldzoxODQ1ODkzMw)
  (opens only for project members)
- **Project:** [kk3851-columbia-university/compress-ecg](https://forge.coreweave.com/wandb/kk3851-columbia-university/compress-ecg)
- **Exported:** December 18, 2026

## What the report compares

The report keeps only runs tagged `baseline` or `optimized`.

| Tag | Runs |
|---|---|
| `baseline` | The final Teacher (weight average of 6 runs), its evaluation, and EchoNext-Mini's evaluation |
| `optimized` | The 6 final Student training runs (seeds 42 to 47) and the INT8 evaluation |

## Files

| File | Contents |
|---|---|
| [report_1_training_curves.jpg](report_1_training_curves.jpg) | Validation AUROC, training loss, and GPU utilization per Student run |
| [report_2_scores.jpg](report_2_scores.jpg) | GPU memory and validation SHD AUROC for both tags |
| [report_3_settings.jpg](report_3_settings.jpg) | The run comparer, showing only the settings that differ between runs |
| [report_4_run_table.jpg](report_4_run_table.jpg) | All 10 tagged runs with their users, tags, and runtimes |
| [tagged_runs.csv](tagged_runs.csv) | Each tagged run's W&B summary values |
| [int8_summary.csv](int8_summary.csv) | FP32, FP16, and INT8 scores, sizes, and CPU latency from the INT8 evaluation run |

Scores here are on the Validation split. Test scores, the profiler traces, and the full speed tables
are in [`FINAL_RESULTS.md`](../../FINAL_RESULTS.md), [`results/profiling/`](../profiling), and
[`results/deployment/`](../deployment).
