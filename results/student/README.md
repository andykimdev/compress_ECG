# Student results

The Student is the EchoNext-Mini design at width 5, with 104,436 parameters. This folder holds
two kinds of runs.

- **Real runs:** The Student copies our fine-tuned Teacher, or learns from labels alone as a control.
- **Stand-in runs:** The Student copies EchoNext-Mini, from before the Teacher's predictions were
  ready. They show that the code works and are not Student results for the report.

Every score below is SHD AUROC on the 4,626 Validation ECGs, times 100. Each run's best epoch was
picked on Validation, so these scores run slightly high. Test is scored once, at the end.

## Real runs

All three groups use seeds 42 to 47 with the same settings, except the share of the loss that
comes from the true labels. **The label weight 0.25 group is the final Student** that every later
step uses. Its 0.13 point lead over label weight 0.5 is within the seed spread, and the two groups
were trained on different machines, so it is not evidence that 0.25 is better. Every run is also on the W&B project `kk3851-columbia-university/compress-ecg`.

| Group | Folders | Label weight | SHD AUROC, mean and spread | Mean AUROC of 12 outputs |
|---|---|---|---|---|
| Final, copies the Teacher | `student_hlw0.25_s42` to `_s47` | 0.25 | 83.17, 0.17 | 80.82, 0.25 |
| Copies the Teacher | `student_distill_s42` to `_s47` | 0.5 | 83.04, 0.20 | 80.53, 0.27 |
| Labels only | `student_labels_only_s42` to `_s47` | 1.0 | 82.62, 0.23 | 79.94, 0.28 |

The other settings are temperature 2, learning rate 0.001, batch size 32, and 4 loader workers.
`configs/student_distill.json` and `configs/student_labels_only.json` hold them. The spread is the
standard deviation over the 6 seeds.

Each folder holds three files.

- **`history.json`:** Every epoch's losses, Validation scores, time, speed, and peak GPU memory.
- **`training_config.json`:** The settings and the manifest of the Teacher run that was copied.
- **`val_metrics.json`:** AUROC and Brier score of the saved epoch for all 12 outputs.

The weights and the per-patient predictions stay on the lab server, under
`cnn_profiling_2/student-distill/checkpoints/student` and `cnn_profiling_2/student-distill/runs`.

## FP16 and INT8 Students

For the final Student, `int8_ptq/fp32_fp16_int8_tuned_six_seed_summary.json` gives a mean SHD
AUROC of 83.17 in FP32, 83.17 in FP16, and 83.05 in INT8 post-training over the 6 seeds. The
files in `int8_ptq/` also hold the per-label scores and a CPU timing for seed 42.

The older comparison below is for the label weight 0.5 Students.

`fp16_vs_fp32_val.json` compares each Teacher-copying Student with its FP16 version, made by
`scripts/run_quantize.py`. The mean SHD AUROC is 83.04 in both, the largest change for any seed is
0.0008 points, and the largest change in any predicted probability is 0.0028. Weights and buffers
shrink from 423,352 to 211,820 bytes.

## Final Student gaps

`final_gaps/` compares each final Student seed with the Teacher and with EchoNext-Mini on the same
4,626 Validation ECGs, made by `scripts/compare_runs.py`. Each file gives the SHD AUROC gap and a
95% interval from 2,000 redraws of the patients, with the same patients for both models.

| Comparison | Mean gap over 6 seeds | Lowest and highest interval bound over the seeds |
|---|---|---|
| Final Student minus Teacher | -1.98 | -2.84 to -1.21 |
| Final Student minus EchoNext-Mini | +1.69 | +0.82 to +2.57 |

Every seed's interval excludes zero in both comparisons. The Teacher gap intervals also include
-2, so the data cannot say whether the Student is reliably within 2 points of the Teacher.

## Training speed

`profiling/` holds the step timings made by `scripts/profile_student_training.py`. The `before` and
`after` files compare the original loader with the current one. The `_r1` to `_r3` files are three
rounds that alternate the two. Each `steps_*.json` file records the hardware, software, batch size,
warm-up, and repeat count, and each `profiler_*.txt` file holds the PyTorch Profiler table.

## Inference speed

`student_speed_gpu2.json` times the Teacher-copying Student, seed 42, made by
`scripts/time_student.py`. The matching Teacher file is
[`../teacher/teacher_speed_gpu2.json`](../teacher/teacher_speed_gpu2.json). Both were timed on the
same GPU model on the lab server, an NVIDIA RTX PRO 6000, with 10 warm-up and 50 timed calls per batch size, and both time only the
forward pass on a batch already on the GPU.

The repeated sessions behind the final speed table, on random ECGs, are in
[`FINAL_RESULTS.md`](../../FINAL_RESULTS.md). The two sections below each describe one earlier session.

### One GPU session on Validation ECGs

On Dec 10 every model was timed in one session on the same lab GPU, an NVIDIA RTX PRO 6000, with
`scripts/time_student.py` and `scripts/time_teacher.py`. The files are `final_speed_gpu.json`
for the final Student (seed 42),
[`../teacher/final_speed_gpu.json`](../teacher/final_speed_gpu.json), and
[`../baselines/mini_speed_gpu.json`](../baselines/mini_speed_gpu.json).

| Model | Parameters | ms per ECG, batch 1 | ms per ECG, batch 256 |
|---|---|---|---|
| Teacher, FP32 | 90,383,340 | 5.48 | 1.19 |
| Teacher, BF16 | 90,383,340 | 4.98 | 0.51 |
| EchoNext-Mini, FP32 | 1,046,080 | 2.12 | 0.0083 |
| Final Student, FP32 | 104,436 | 1.83 | 0.0076 |
| Final Student, FP16 | 104,436 | 3.56 | 0.0097 |

INT8 runs in ONNX Runtime on the CPU, so it is timed in the CPU benchmark instead.

### One CPU session on synthetic ECGs

On Dec 13 every model was timed on 4 pinned cores of the lab server's AMD EPYC 9654 CPU, with no
GPU visible, by `scripts/benchmark_cpu.py`. The files are
[`../profiling/cpu_benchmark_final.csv`](../profiling/cpu_benchmark_final.csv) for EchoNext-Mini
and the final Student (seed 42), and
[`../profiling/cpu_benchmark_teacher.csv`](../profiling/cpu_benchmark_teacher.csv) for the
Teacher. The Teacher was timed only at batch sizes 1 and 8, with 10 repeats, because it takes
about 0.2 to 0.65 seconds per ECG on CPU. Inputs are synthetic ECGs.

| Model | File size | ms per ECG, batch 1, 1 thread | ms per ECG, batch 256, 4 threads |
|---|---|---|---|
| Teacher, FP32 | 361.6 MB | 649.98 | 215.05 (batch 8) |
| EchoNext-Mini, FP32 | 4.27 MB | 5.26 | 0.70 |
| Final Student, FP32 | 0.49 MB | 1.65 | 0.17 |
| Final Student, FP16 | 0.28 MB | 7.62 | 1.80 |
| Final Student, ONNX FP32 | 0.44 MB | 0.58 | 0.14 |
| Final Student, ONNX INT8 | 0.21 MB | 0.53 | 0.29 |

- **Against the Teacher:** At batch 8 on 4 threads, the Student takes 0.55 ms per ECG in PyTorch
  and the Teacher takes 215 ms, about 390 times longer.
- **Against EchoNext-Mini:** At batch 256 on 4 threads, the Student is about 4 times faster than
  Mini on CPU, while on the GPU the two were within 10%.
- **INT8:** INT8 halves the file size but is slower than ONNX FP32 at 4 threads (0.29 vs 0.14 ms
  per ECG). It is faster only with 1 thread at batch 8 or more.
- **FP16:** FP16 is the slowest Student on this CPU, so it saves memory, not time.

The memory column in these files is the whole process's peak, which grows across models in one
run, so it does not compare models.

## Stand-in runs

Every stand-in run is in `stand_in/`. Each one's `training_config.json` records `"model": "mini"`
under `teacher_manifest`. The `mini_teacher_phoenix` seeds are still used as a comparison group by
`scripts/log_results_wandb.py`.

- **`echo_mini_fulldataset_colab_v1`:** One full run on all 72,475 Training ECGs, seed 42. Its best
  Validation SHD AUROC was 82.26, picked as the best of 28 epochs on Validation.
- **`mini_small_train512_val256`:** A short run on 512 Training and 256 Validation ECGs, to check
  that training runs.
- **`sweep_20261119_221212_397212`:** Six settings of learning rate and temperature, one seed each,
  on 512 Training and 256 Validation ECGs. With only 256 Validation ECGs, the gaps between settings
  are within noise.
- **`mini_teacher_phoenix_s42` to `_s47`:** The full run repeated for seeds 42 to 47 on the lab
  server. Their mean SHD AUROC is 82.16, with a spread of 0.15. Each folder also holds
  `best_student.pt` with the saved weights.
- **`mini_teacher_phoenix_s42/val_gap_vs_mini.json`:** Seed 42 compared with EchoNext-Mini on the
  same Validation ECGs.

## Using the Student files

Load a saved file with `student.load_student`. For quantization, convert all six seeds for the
accuracy checks, so results can be reported as an average and spread. Speed, memory, and file
size are the same for every seed, so measure them once.

The `.pt` files are ignored by git by default, so add a new one with `git add -f`.
