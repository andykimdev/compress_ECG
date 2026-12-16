# Final results

This page collects the final numbers for every model, with a 95% interval on each quality number,
a test behind each claim, and the repeats behind each speed number. Every number links back to
the file that holds it, under [`results/`](results).

## Models and runs

| Model | What it is | Runs behind each number |
|---|---|---|
| Teacher | ECG-FM fine-tuned on EchoNext, 90.4M parameters | 1 model, the average of 6 fine-tuning runs |
| EchoNext-Mini | The released small baseline, 1.05M parameters | 1 released model |
| Final Student, FP32 | EchoNext-Mini's design at width 5, trained to copy the Teacher with a label weight of 0.25, 0.10M parameters | 6 seeds (42 to 47), trained on an NVIDIA L4 |
| Final Student, FP16 | The final Student stored in 16 bits | 6 seeds |
| Final Student, INT8 | The final Student in 8 bits after training, with ONNX Runtime | 6 seeds, each from one draw of 512 training ECGs |

Student quality numbers are the mean over the 6 seeds. Scores are for the overall heart disease
output (SHD). Validation has 4,626 ECGs with 1,990 SHD cases. Test has 5,442 ECGs with 2,318 SHD
cases and was scored once, on Dec 13, after every choice was frozen.

The final Student was trained twice with the same settings and seeds, so two Validation means appear
on this page:

| Trained copy | Validation AUROC | Where it is used |
|---|---|---|
| Final copy, trained on an NVIDIA L4 | 83.17 | Every table and figure, the Test claims, and the speed and size numbers |
| Retrained copy, trained on RTX PRO 6000 GPUs | 83.31 | Only the training choice claims and the reproducibility check. Never scored on Test |

## Accuracy

![AUROC of each model on Validation, Test, and the two oldest age groups](results/figures/accuracy.png)

| Model | Validation AUROC | Test AUROC | Test AUROC, age 80 to 89 | Test AUROC, age 90 to 99 |
|---|---|---|---|---|
| Teacher | 85.15 (84.04 to 86.23) | 85.78 (84.74 to 86.75) | 79.79 (76.41 to 83.03) | 77.22 (69.01 to 84.66) |
| EchoNext-Mini | 81.48 (80.24 to 82.66) | 81.97 (80.87 to 83.09) | 75.78 (72.10 to 79.30) | 75.17 (67.16 to 82.54) |
| Final Student, FP32 | 83.17 (82.05 to 84.27) | 84.00 (82.95 to 84.99) | 77.52 (74.02 to 80.81) | 78.54 (70.63 to 85.58) |
| Final Student, FP16 | 83.17 (82.05 to 84.27) | 84.00 (82.95 to 84.99) | 77.52 (74.01 to 80.81) | 78.53 (70.62 to 85.58) |
| Final Student, INT8 | 83.05 (81.94 to 84.16) | 83.89 (82.85 to 84.88) | 77.47 (73.99 to 80.74) | 78.89 (71.33 to 85.75) |

## Calibration and decisions on Test

![Calibration error, recalibration, Brier score, sensitivity, and flip rate on Test](results/figures/calibration.png)

| Model | Calibration error | Calibration error after recalibration | Brier score | Sensitivity at 90% cutoff | Flip rate vs FP32 Student |
|---|---|---|---|---|---|
| Teacher | 2.98 | 1.14 | 15.03 (14.41 to 15.65) | 90.08 (88.84 to 91.22) | n/a |
| EchoNext-Mini | 1.42 | 1.14 | 16.90 (16.36 to 17.44) | 88.91 (87.57 to 90.16) | n/a |
| Final Student, FP32 | 3.37 | 1.04 | 16.00 (15.42 to 16.59) | 89.74 (88.61 to 90.80) | 0.00 |
| Final Student, FP16 | 3.36 | 1.02 | 16.00 (15.42 to 16.59) | 89.75 (88.60 to 90.80) | 0.04 (0.02 to 0.06) |
| Final Student, INT8 | 4.08 | 1.28 | 16.15 (15.56 to 16.75) | 90.48 (89.35 to 91.49) | 3.34 (3.09 to 3.60) |

Calibration error has no interval because its bootstrap interval is biased upward. The error
cannot go below zero, so resampling noise only adds to it. Differences in calibration error are
tested in the claims table instead, where the same bias makes the test more cautious.

## Cost

![Weight size and time per ECG of each model](results/figures/cost.png)

| Model | Parameters | Weight size | CPU ms per ECG, batch 1 | CPU ms per ECG, batch 8 | GPU ms per ECG, batch 1 | GPU ms per ECG, batch 256 | CPU cost per million ECGs | GPU cost per million ECGs |
|---|---|---|---|---|---|---|---|---|
| Teacher | 90,383,340 | 361.5 MB | 217.88 (217.42 to 220.79) | 214.52 (210.44 to 214.96) | 5.49 (5.47 to 5.49) | 1.20 (1.19 to 1.21) | $7.57 | $2.74 |
| EchoNext-Mini | 1,046,080 | 4.20 MB | 3.46 (3.35 to 3.52) | 1.08 (1.08 to 1.11) | 2.16 (2.09 to 2.20) | 0.0085 (0.0084 to 0.0087) | $0.12 | $1.08 |
| Final Student, FP32 | 104,436 | 0.42 MB | 1.61 (1.61 to 1.90) | 0.61 (0.56 to 0.63) | 1.81 (1.80 to 1.87) | 0.0075 (0.0075 to 0.0077) | $0.0560 | $0.90 |
| Final Student, FP16 | 104,436 | 0.21 MB | 7.53 (7.52 to 7.54) | 1.85 (1.85 to 2.01) | 3.53 (3.52 to 3.62) | 0.0096 (0.0094 to 0.0098) | $0.26 | $1.76 |
| Final Student, ONNX FP32 | 104,436 | 0.42 MB | 0.32 (0.32 to 0.36) | 0.16 (0.16 to 0.19) | 0.65 (0.63 to 0.72) | 0.0042 (0.0041 to 0.0043) | $0.0113 | $0.32 |
| Final Student, ONNX INT8 | 104,436 | 0.11 MB | 0.53 (0.52 to 0.68) | 0.32 (0.32 to 0.33) | 1.22 (1.22 to 1.34) | 0.0069 (0.0068 to 0.0069) | $0.0183 | $0.61 |

CPU and GPU times are measured the same way. Each session times random ECGs and keeps its median
call, and the table shows the median of 3 sessions with the lowest and highest in brackets. The
first four rows run in PyTorch, and the two ONNX rows run in ONNX Runtime, so compare INT8 with ONNX
FP32. ONNX FP32 is the same model as the FP32 Student, checked against it on sample inputs within
0.001 when exported, so it has no separate quality row.

On the GPU, ONNX Runtime runs none of the INT8 model's 36 convolutions in 8 bits. It converts the
numbers back to 32 bits, uses its ordinary convolutions, and runs 37 of the conversions on the CPU.
The INT8 GPU times therefore show what this runtime does, not what 8-bit math could do on this GPU.
The INT8 quality rows come from the CPU, and no GPU scores were measured.

The cost columns are for one ECG at a time, using the batch 1 times in the same row and published
cloud prices of $0.125 per hour for a 4 vCPU machine and $1.80 per hour for the GPU. They cover compute
only and assume the rented machine runs as fast as ours. At batch 1 the GPU is cheaper only for the Teacher. Full batches change that: the ONNX FP32
Student costs $0.0021 per million ECGs on the GPU at batch 256, against $0.0057 on the CPU at batch 8.
[Costs at every batch size](results/deployment/cost_per_million.csv) ·
[Accuracy against speed and cost](results/deployment/README.md)

## Claims and their tests

Model comparisons on Test are paired: each of 2,000 redraws of the patients scores every model on
the same patients. A Student difference is the mean over its 6 seeds. The seed column counts the
seeds where the difference has the stated sign, with a sign test.

| Claim | Difference (95% interval) | p-value | Seeds | Supported |
|---|---|---|---|---|
| The Student scores below the Teacher | -1.78 (-2.22 to -1.33) | below 0.001 | 6 of 6, p = 0.03 | Yes |
| The Student is within 2 points of the Teacher | -1.78 (-2.22 to -1.33) | n/a | n/a | Not shown. The interval reaches past -2 |
| The Student scores above EchoNext-Mini | +2.03 (+1.50 to +2.55) | below 0.001 | 6 of 6, p = 0.03 | Yes |
| The Teacher scores above EchoNext-Mini | +3.81 (+3.08 to +4.51) | below 0.001 | n/a | Yes |
| FP16 keeps the Student's AUROC | 0.00 (-0.001 to +0.001) | 0.59 | 3 of 6 each way | Yes |
| INT8 lowers the Student's AUROC slightly | -0.11 (-0.19 to -0.03) | 0.002 | 5 of 6, p = 0.22 | Yes, by about 0.1 point |
| INT8 worsens calibration error | +0.70 (+0.24 to +1.03) | 0.006 | 6 of 6, p = 0.03 | Yes |
| INT8 flags more SHD patients at the same cutoff | +0.74 (+0.52 to +0.97) | below 0.001 | 6 of 6, p = 0.03 | Yes |
| The Student is less calibrated than the Teacher | +0.39 (-0.25 to +1.07) | 0.18 | 5 of 6, p = 0.22 | No |
| The Student has a higher Brier score than the Teacher | +0.97 (+0.70 to +1.24) | below 0.001 | 6 of 6, p = 0.03 | Yes |
| Recalibration lowers the Student's calibration error | -2.34 (-2.60 to -0.90) | below 0.001 | 6 of 6, p = 0.03 | Yes |
| Recalibration lowers the Teacher's calibration error | -1.84 (-2.17 to -0.42) | 0.009 | n/a | Yes |
| Recalibration lowers EchoNext-Mini's calibration error | -0.28 (-0.70 to +0.33) | 0.41 | n/a | No |
| Age 80 to 89, the Student scores below the Teacher | -2.28 (-3.99 to -0.66) | 0.003 | 6 of 6, p = 0.03 | Yes |
| Age 80 to 89, the Student scores above EchoNext-Mini | +1.73 (+0.02 to +3.43) | 0.044 | 6 of 6, p = 0.03 | Yes, barely |
| Age 90 to 99, the Student differs from the Teacher | +1.32 (-2.53 to +5.35) | 0.47 | 6 of 6 above | No |
| Age 90 to 99, the Student differs from EchoNext-Mini | +3.36 (-0.99 to +7.64) | 0.12 | 6 of 6 above | No |

Training choices were compared on Validation, between groups of 6 seeds, with Welch's t-test.
The label weight 0.25 group here is the retrained copy, from RTX PRO 6000 GPUs. The 0.5 and labels
only groups trained on A100 and RTX PRO 6000 GPUs.

| Claim | Mean and spread of each group | Difference | p-value | Supported |
|---|---|---|---|---|
| The final Student reproduces on a second GPU model | RTX PRO 6000 83.31 (SD 0.34), L4 83.17 (SD 0.17) | +0.14 | 0.41 | Yes, no difference found |
| Label weight 0.25 beats 0.5 | 83.31 (SD 0.34) vs 83.04 (SD 0.20) | +0.26 | 0.14 | No |
| Distillation beats labels only, label weight 0.25 | 83.31 (SD 0.34) vs 82.62 (SD 0.23) | +0.69 | 0.003 | Yes |
| Distillation beats labels only, label weight 0.5 | 83.04 (SD 0.20) vs 82.62 (SD 0.23) | +0.43 | 0.007 | Yes |

Speed claims use the 3 sessions on each device. A claim holds when the two models' session ranges do not
overlap, so every session agrees on the order. The ratio is median over median, with the lowest
and highest ratio across sessions.

| Claim | Batch 1 | Batch 8 | Supported |
|---|---|---|---|
| The Student runs faster than the Teacher on CPU | 135 times (114 to 137) | 349 times (336 to 383) | Yes |
| The Student runs faster than EchoNext-Mini on CPU | 2.1 times (1.8 to 2.2) | 1.8 times (1.7 to 2.0) | Yes |
| ONNX FP32 runs faster than the same Student in PyTorch on CPU | 5.0 times (4.5 to 5.9) | 3.8 times (2.9 to 3.8) | Yes |
| ONNX INT8 runs slower than ONNX FP32 on CPU | 1.6 times (1.5 to 2.1) | 2.0 times (1.7 to 2.0) | Yes |
| FP16 runs slower than FP32 on CPU | 4.7 times (4.0 to 4.7) | 3.0 times (2.9 to 3.6) | Yes, on this CPU |
| The Student runs faster than the Teacher on the RTX PRO 6000 | 3.0 times (2.9 to 3.1) | 160 times (154 to 162) at batch 256 | Yes |
| The Student runs faster than EchoNext-Mini on the RTX PRO 6000 | 1.19 times (1.12 to 1.22) | 1.13 times (1.08 to 1.16) at batch 256 | Yes, by about 10% to 20% |
| ONNX FP32 runs faster than the same Student in PyTorch on the RTX PRO 6000 | 2.8 times (2.5 to 3.0) | 1.8 times (1.7 to 1.9) at batch 256 | Yes |
| ONNX INT8 runs slower than ONNX FP32 on the RTX PRO 6000 | 1.9 times (1.7 to 2.1) | 1.6 times (1.6 to 1.7) at batch 256 | Yes |

The FP16 result on CPU is about this processor. The EPYC 9654 has no instructions for 16-bit (FP16)
arithmetic, so a CPU that has them could rank FP16 differently.

## Reproducibility

| What was repeated | Repeats | Result |
|---|---|---|
| Final Student training | 6 seeds on an NVIDIA L4, then the same 6 seeds retrained on an RTX PRO 6000 | Validation means 83.17 and 83.31, not distinguishable (p = 0.41) |
| INT8 calibration draw | 3 draws of 512 training ECGs for each of the 6 seeds | Validation AUROC moved by 0.08 to 0.20 points within a seed. The draw means were 83.03, 83.03, and 83.05 |
| CPU timing | 3 sessions on the same 4 pinned cores | Highest to lowest within 12% for every row except three, where the second session was slow: ONNX INT8 at batch 1 (30%), the FP32 Student at batch 1 (18%), and ONNX FP32 at batch 8 (18%). The medians shown are not moved by one slow session |
| CPU timing with a longer warm-up, every row except the Teacher | 3 sessions on the same cores, with 300 warm-up calls in place of 5 | Medians within 3.2% of the table, except the FP32 Student at batch 8, which is 9.4% faster (0.56 ms). ONNX FP32 at batch 1 can run near 0.5 ms for its first 30 calls or so, then settles at 0.32 ms |
| GPU timing on the RTX PRO 6000, PyTorch rows | 3 sessions on one card on Dec 15 | Highest to lowest within 5.1% for every row |
| GPU timing on the RTX PRO 6000, ONNX rows | 3 sessions on a second card on Dec 15 | Highest to lowest within 14% at batch 1 and 3.4% at batch 256 |
| The PyTorch Student on that second card | 3 sessions, alternating with the ONNX ones | Medians 3.1% (batch 1) and 4.1% (batch 256) slower than the table. One batch 256 session was slow, at 0.0101 ms. These check the card and are not in the table |
| GPU timing on Validation ECGs instead of random ones | 3 sessions of each on that card, alternating | Medians within 3.8%, some higher and some lower, and the ranges overlap in every row. Speed does not measurably depend on what the ECG shows |
| GPU timing on other RTX PRO 6000 cards | 3 sessions on each of two cards on Dec 13 and 1 on Dec 10, on Validation ECGs | Medians within 3.0% of the table in every row |
| GPU timing on an A100 | 3 sessions on Validation ECGs | Within 6% for every row except the FP32 Student at batch 256 (21%, one slow session). This is a different GPU model, so it is a cross-check only, not a table value |

## How to read the tables

- **Stars on the figures:** Each row against the FP32 Student on the same patients. *** is p below
  0.001, ** below 0.01, * below 0.05, and ns is not significant. A star does not say the
  difference is large, and the p-values are not corrected for the number of tests.
- **Scale:** AUROC, calibration error, Brier score, sensitivity, and flip rate are times 100.
- **Intervals:** 95% intervals from 2,000 redraws of the patients, in brackets after each value.
- **Direction:** Lower is better for calibration error, Brier score, flip rate, and every time
  column. Higher is better for AUROC and sensitivity.
- **Validation AUROC:** The Teacher's settings and the Student's label weight and best epoch were
  chosen on Validation, and EchoNext-Mini's were not. Validation therefore favors the Teacher and
  the Student. Test has no such bias.
- **Age groups:** The two oldest groups, with 682 and 164 Test ECGs. Each model's lowest-scoring
  group with at least 100 ECGs is one of these two. `groups.csv` lists every group.
- **Calibration error:** The average gap between predicted risk and the observed rate, over 10
  bins with equal patient counts.
- **Recalibration:** A scale and an offset on each output, fit on Validation and applied to Test.
  It keeps the ranking, so AUROC does not change.
- **Sensitivity:** The share of SHD patients flagged. The Teacher, EchoNext-Mini, and FP32
  Student each use their own Validation cutoff that flags 90% of them. FP16 and INT8 reuse the
  FP32 Student's cutoff, so their sensitivity shows what compression alone changes.
- **Flip rate:** The share of patients whose flag differs from the FP32 Student's flag at the
  same cutoff. It is 0 for the FP32 Student by definition and does not apply to the Teacher or
  EchoNext-Mini, which are not compressed versions of it.
- **Weight size:** The bytes of the weights and buffers, at each model's stored precision.
- **CPU times:** 4 pinned threads of an AMD EPYC 9654, 30 timed calls per session after 5 warm-up
  calls, except the Teacher, with 10 and 2 because it is slow on CPU.
- **GPU times:** An NVIDIA RTX PRO 6000, 50 timed calls per session after 10 warm-up calls.
  PyTorch's FP32 rows keep its default, which lets the GPU run convolutions in TF32, a faster format with
  fewer digits.
- **Scoring device:** The FP32 and FP16 Students were scored on a GPU, and INT8 on a CPU.
- **Random ECGs:** Both devices time the same made-up input, random numbers in the shape of an ECG,
  so anyone can repeat the timing without patient data.

## Where each number comes from

- **Accuracy, calibration, and decisions:** [`results/significance/test/estimates.csv`](results/significance/test/estimates.csv)
  and [`results/significance/val/estimates.csv`](results/significance/val/estimates.csv)
- **Calibration error values:** [`results/audit/test/summary.csv`](results/audit/test/summary.csv)
- **Paired claims:** [`results/significance/test/comparisons.csv`](results/significance/test/comparisons.csv)
  and [`results/significance/test/seed_sign_tests.csv`](results/significance/test/seed_sign_tests.csv)
- **Seed group claims:** [`results/significance/seed_groups.csv`](results/significance/seed_groups.csv),
  from the seed folders in [`results/student/`](results/student)
- **INT8 calibration draws:** [`results/significance/int8_calibration_draws.csv`](results/significance/int8_calibration_draws.csv)
- **CPU and GPU times:** [`results/profiling/timing_sessions.csv`](results/profiling/timing_sessions.csv),
  in the rows with `random` inputs, from the `cpu_*`, `gpu_rtx_g5_random_*`, and
  `gpu_rtx_g4_random_onnx_*` session files in [`results/profiling/sessions/`](results/profiling/sessions)
- **Costs:** [`results/deployment/cost_per_million.csv`](results/deployment/cost_per_million.csv), from the
  times above and the prices in [`configs/inference_prices.json`](configs/inference_prices.json)
- **Long warm-up check:** [`results/profiling/sessions/long_warmup/`](results/profiling/sessions/long_warmup)
- **Second card check:** [`results/profiling/sessions/card_check/`](results/profiling/sessions/card_check)
- **Profiler traces:** [`results/profiling/traces/`](results/profiling/traces), one forward pass per file
- **GPU cross-checks:** The rows with `val` inputs in the same file, from the other `gpu_*` session
  files. The Dec 10 session is in [`results/student/final_speed_gpu.json`](results/student/final_speed_gpu.json),
  [`results/teacher/final_speed_gpu.json`](results/teacher/final_speed_gpu.json), and
  [`results/baselines/mini_speed_gpu.json`](results/baselines/mini_speed_gpu.json)
- **Weight sizes:** [`results/profiling/weight_bytes.csv`](results/profiling/weight_bytes.csv)

## How to reproduce

Run each command from the repository root, after the final models are scored
into `runs/` by `scripts/run_student.py`, `scripts/run_quantize.py`, `scripts/run_teacher.py`, and
`scripts/run_baseline.py`.

```bash
python scripts/run_final_audit.py --split test
python scripts/run_significance.py --split test
python scripts/run_significance.py --seed-groups
python scripts/run_significance.py --int8-draws runs
python scripts/summarize_timing_sessions.py --cpu results/profiling/sessions/cpu_*.csv --gpu results/profiling/sessions/gpu_*.json
python scripts/cost_per_million.py --sessions results/profiling/timing_sessions.csv
python scripts/weight_bytes.py \
  --teacher-checkpoint checkpoints/teacher/runs/soup6_lr1e-05_hlr0.0001_do0.5_tab_ema0.999_ev4_byshd/best.pt \
  --student-checkpoint checkpoints/student/final/student_hlw0.25_s42/best_student.pt \
  --quantized-dir checkpoints/quantized/student_hlw0.25_s42
python scripts/plot_final_results.py
```

The final Student is retrained with `python scripts/run_student.py --config configs/student_final.json --seed 42`,
for seeds 42 to 47.
