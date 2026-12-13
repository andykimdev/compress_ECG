# Final results

This page collects the final numbers for every model in one place. Each number links back to the
file that holds it, under [`results/`](results).

## Models

- **Teacher:** ECG-FM fine-tuned on EchoNext, with 90.4M parameters.
- **EchoNext-Mini:** The released small baseline, with 1.05M parameters.
- **Final Student:** EchoNext-Mini's design at width 5, trained to copy the Teacher with a label
  weight of 0.25. It has 0.10M parameters and was trained with seeds 42 to 47.
- **Final Student, FP16 and INT8:** The final Student stored in 16 bits, and in 8 bits after
  training with ONNX Runtime.

## Quality

Scores are for the overall heart disease output (SHD). Test has 5,442 ECGs and was scored once,
on Dec 13, after every choice was frozen.

| Model | Validation AUROC | Test AUROC | Calibration error | Calibration error after recalibration | Brier score | Weakest group AUROC | Sensitivity at 90% cutoff | Flip rate vs FP32 Student |
|---|---|---|---|---|---|---|---|---|
| Teacher | 85.15 | 85.78 | 2.98 | 1.14 | 15.03 | 77.22 (age 90 to 99) | 90.08 | n/a |
| EchoNext-Mini | 81.48 | 81.97 | 1.42 | 1.14 | 16.90 | 75.17 (age 90 to 99) | 88.91 | n/a |
| Final Student, FP32 | 83.17 | 84.00 | 3.37 | 1.04 | 16.00 | 77.52 (age 80 to 89) | 89.74 | 0.00 |
| Final Student, FP16 | 83.17 | 84.00 | 3.36 | 1.02 | 16.00 | 77.51 (age 80 to 89) | 89.75 | 0.04 |
| Final Student, INT8 | 83.05 | 83.89 | 4.08 | 1.28 | 16.15 | 77.47 (age 80 to 89) | 90.48 | 3.34 |

Every column except Validation AUROC is on Test.

## Cost

| Model | Parameters | File size | CPU ms per ECG, batch 1 | CPU ms per ECG, batch 8 | GPU ms per ECG, batch 1 | GPU ms per ECG, batch 256 | Cost per million ECGs |
|---|---|---|---|---|---|---|---|
| Teacher | 90,383,340 | 361.6 MB | 215.11 | 215.05 | 5.48 | 1.19 | Pending |
| EchoNext-Mini | 1,046,080 | 4.27 MB | 3.29 | 1.08 | 2.12 | 0.0083 | Pending |
| Final Student, FP32 | 104,436 | 0.49 MB | 1.60 | 0.55 | 1.83 | 0.0076 | Pending |
| Final Student, FP16 | 104,436 | 0.28 MB | 7.54 | 1.84 | 3.56 | 0.0097 | Pending |
| Final Student, INT8 | 104,436 | 0.21 MB | 0.56 | 0.33 | n/a | n/a | Pending |

## Inference speedups and Pareto chart

*Shaurya adds this section: the speedups tried with their before and after profiles, the cost per
million ECGs in the table above, and the Pareto chart of quality against speed and cost.*

## How to read the tables

- **Scale:** AUROC, calibration error, Brier score, sensitivity, and flip rate are times 100.
- **Direction:** Lower is better for calibration error, Brier score, flip rate, and every time
  column. Higher is better for AUROC and sensitivity.
- **Seeds:** Student quality rows are the mean of 6 seeds. Speed uses seed 42, since speed does
  not depend on the trained weights.
- **AUROC:** The chance that the model scores a random patient with heart disease above a random
  patient without it.
- **Calibration error:** The average gap between predicted risk and the observed rate, over 10
  bins with equal patient counts.
- **Recalibration:** A scale and an offset on each output, fit on Validation and applied to Test.
  It keeps the ranking, so AUROC does not change.
- **Weakest group:** The lowest-scoring race and ethnicity, sex, 10-year age, or care setting
  group, among groups with at least 100 ECGs.
- **Sensitivity:** The share of heart disease patients flagged, at each model's Validation cutoff
  that flags 90% of them.
- **Flip rate:** The share of patients whose flag differs from the FP32 Student's flag at the same
  cutoff. It measures what compression changes, so it is 0 for the FP32 Student by definition and
  does not apply to the Teacher or EchoNext-Mini, which are not compressed versions of it.
- **CPU times:** 4 pinned threads of the lab server's AMD EPYC 9654, on synthetic ECGs. INT8 runs
  in ONNX Runtime.
- **GPU times:** The lab server's NVIDIA RTX PRO 6000. INT8 runs only on CPU here.

## Where each number comes from

- **Validation quality:** [`results/audit/val/summary.csv`](results/audit/val/summary.csv)
- **Test quality:** [`results/audit/test/summary.csv`](results/audit/test/summary.csv)
- **Weakest groups:** [`results/audit/test/worst_groups.csv`](results/audit/test/worst_groups.csv)
- **CPU times:** [`results/profiling/cpu_benchmark_final.csv`](results/profiling/cpu_benchmark_final.csv)
  and [`results/profiling/cpu_benchmark_teacher.csv`](results/profiling/cpu_benchmark_teacher.csv)
- **GPU times:** [`results/teacher/final_speed_gpu.json`](results/teacher/final_speed_gpu.json),
  [`results/baselines/mini_speed_gpu.json`](results/baselines/mini_speed_gpu.json), and
  [`results/student/final_speed_gpu.json`](results/student/final_speed_gpu.json)

The [final audit README](results/audit/README.md) explains how the audit was run.
