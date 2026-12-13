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

| Model | Validation AUROC | Test AUROC | Calibration error | Calibration error after recalibration | Brier score | AUROC, age 80 to 89 | AUROC, age 90 to 99 | Sensitivity at 90% cutoff | Flip rate vs FP32 Student |
|---|---|---|---|---|---|---|---|---|---|
| Teacher | 85.15 | 85.78 | 2.98 | 1.14 | 15.03 | 79.79 | 77.22 | 90.08 | n/a |
| EchoNext-Mini | 81.48 | 81.97 | 1.42 | 1.14 | 16.90 | 75.78 | 75.17 | 88.91 | n/a |
| Final Student, FP32 | 83.17 | 84.00 | 3.37 | 1.04 | 16.00 | 77.52 | 78.54 | 89.74 | 0.00 |
| Final Student, FP16 | 83.17 | 84.00 | 3.36 | 1.02 | 16.00 | 77.52 | 78.53 | 89.75 | 0.04 |
| Final Student, INT8 | 83.05 | 83.89 | 4.08 | 1.28 | 16.15 | 77.47 | 78.89 | 90.48 | 3.34 |

Every column except Validation AUROC is on Test.

## Cost

| Model | Parameters | Weight size | CPU ms per ECG, batch 1 | CPU ms per ECG, batch 8 | GPU ms per ECG, batch 1 | GPU ms per ECG, batch 256 | Cost per million ECGs |
|---|---|---|---|---|---|---|---|
| Teacher | 90,383,340 | 361.5 MB | 215.11 | 215.05 | 5.48 | 1.19 | Pending |
| EchoNext-Mini | 1,046,080 | 4.20 MB | 3.29 | 1.08 | 2.12 | 0.0083 | Pending |
| Final Student, FP32 | 104,436 | 0.42 MB | 1.60 | 0.55 | 1.83 | 0.0076 | Pending |
| Final Student, FP16 | 104,436 | 0.21 MB | 7.54 | 1.84 | 3.56 | 0.0097 | Pending |
| Final Student, ONNX FP32 | 104,436 | 0.42 MB | 0.51 | 0.16 | n/a | n/a | Pending |
| Final Student, ONNX INT8 | 104,436 | 0.11 MB | 0.56 | 0.33 | n/a | n/a | Pending |

The first four rows run in PyTorch. The two ONNX rows run in ONNX Runtime, so compare INT8 with
ONNX FP32, not with the PyTorch rows. ONNX FP32 is the same model as the FP32 Student, checked
against it on sample inputs within 0.001 when exported, so it has no separate quality row.

## How to read the tables

- **Scale:** AUROC, calibration error, Brier score, sensitivity, and flip rate are times 100.
- **Direction:** Lower is better for calibration error, Brier score, flip rate, and every time
  column. Higher is better for AUROC and sensitivity.
- **Seeds:** Student quality rows are the mean of 6 seeds. The Teacher and EchoNext-Mini are one
  model each. Speed uses seed 42, since speed does not depend on the trained weights.
- **Validation AUROC:** The Teacher's settings and the Student's label weight and best epoch were
  chosen on Validation, and EchoNext-Mini's were not. Validation therefore favors the Teacher and
  the Student. Test has no such bias.
- **Weight size:** The bytes of the weights and buffers, at each model's stored precision. Saved
  files are a little larger because they also hold settings.
- **AUROC:** The chance that the model scores a random patient with heart disease above a random
  patient without it.
- **Calibration error:** The average gap between predicted risk and the observed rate, over 10
  bins with equal patient counts.
- **Recalibration:** A scale and an offset on each output, fit on Validation and applied to Test.
  It keeps the ranking, so AUROC does not change.
- **Age 80 to 89 and 90 to 99:** The two oldest age groups. Each model's lowest-scoring group
  with at least 100 ECGs is one of these two. They have 682 and 164 Test ECGs. The same two groups are shown for every model so
  the rows compare directly. `groups.csv` lists every group.
- **Sensitivity:** The share of heart disease patients flagged. The Teacher, EchoNext-Mini, and
  FP32 Student each use their own Validation cutoff that flags 90% of them. FP16 and INT8 reuse the
  FP32 Student's cutoff, so their sensitivity shows what compression alone changes.
- **Flip rate:** The share of patients whose flag differs from the FP32 Student's flag at the same
  cutoff. It measures what compression changes, so it is 0 for the FP32 Student by definition and
  does not apply to the Teacher or EchoNext-Mini, which are not compressed versions of it.
- **CPU times:** 4 pinned threads of the lab server's AMD EPYC 9654, on synthetic ECGs. Each
  number is the mean of 30 timed calls after 5 warm-up calls, except the Teacher, which used 10 and
  2 because it is slow on CPU.
- **GPU times:** The lab server's NVIDIA RTX PRO 6000, 50 timed calls after 10 warm-up calls, on
  batches of Validation ECGs. Speed does not depend on what the ECG shows, so CPU and GPU inputs
  differ without affecting the times. The ONNX rows run only on CPU here.

## How sure these numbers are

Test was scored once, and the audit reports single values with no interval. These estimates show
how large a difference must be before it means something.

| Quantity | Typical noise | What it means for the tables |
|---|---|---|
| Test AUROC of one model | About 0.6 points (one standard error) | Without a paired comparison, gaps between models under about 1.6 points are not distinguishable from noise |
| Student seed to seed spread on Test | 0.11 points (standard deviation of 6 seeds) | The Student rows are stable across training runs |
| AUROC in the age 80 to 89 group | About 1.7 points | Group differences under about 5 points are not distinguishable |
| AUROC in the age 90 to 99 group | About 3.8 points | Group differences under about 10 points are not distinguishable |
| Sensitivity | About 0.6 points | Sensitivity differences under about 1.7 points are not distinguishable |

- **Teacher vs Student and Student vs EchoNext-Mini:** The Test gaps are 1.78 and 2.03 points.
  On Validation, the paired gap for every seed excluded zero in both comparisons
  ([`results/student/final_gaps/`](results/student/final_gaps)).
- **Within 2 points of the Teacher:** The Test gap is 1.78. On Validation the paired intervals ran
  from 1.21 to 2.84 points, so whether the true gap is under 2 is not settled.
- **FP16 and INT8:** FP16 matches FP32 to two decimals. INT8 is lower than FP32 in 11 of 12
  seed and split pairs, by 0.11 points on average on Test, which is small but consistent.
- **Calibration error:** It has no interval here, so differences of a few tenths of a point, such
  as 1.04 and 1.14, should not be ranked.

The AUROC standard errors use the Hanley and McNeil formula with the Test group sizes. The
sensitivity standard error uses the binomial formula with 2,318 SHD patients.

## Where each number comes from

- **Validation quality:** [`results/audit/val/summary.csv`](results/audit/val/summary.csv)
- **Test quality:** [`results/audit/test/summary.csv`](results/audit/test/summary.csv)
- **Age groups:** [`results/audit/test/groups.csv`](results/audit/test/groups.csv)
- **Weight sizes:** [`results/profiling/weight_bytes.csv`](results/profiling/weight_bytes.csv)
- **CPU times:** [`results/profiling/cpu_benchmark_final.csv`](results/profiling/cpu_benchmark_final.csv)
  and [`results/profiling/cpu_benchmark_teacher.csv`](results/profiling/cpu_benchmark_teacher.csv)
- **GPU times:** [`results/teacher/final_speed_gpu.json`](results/teacher/final_speed_gpu.json),
  [`results/baselines/mini_speed_gpu.json`](results/baselines/mini_speed_gpu.json), and
  [`results/student/final_speed_gpu.json`](results/student/final_speed_gpu.json)

The [final audit README](results/audit/README.md) explains how the audit was run.
