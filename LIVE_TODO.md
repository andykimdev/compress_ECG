# Live to-do

This is the team's working list for finishing the project. It covers every task left to deliver
the revised proposal. **All computation is due Sunday, Dec 13.** The final report is due the
week of Dec 20.

## How to use this list

- Find your name below and work through your tasks in date order.
- Tick your box in a commit or PR when the work is merged into main.
- If you are blocked, write the blocker under your task and tell the team.

## How we work

- **Start now:** Write and test code against the Validation runs that already exist. Rerun on the
  final models when they land.
- **Machines:** Teammates have different computers. All final speed timing, and anything that reads
  the final models' patient-level predictions, runs on Andy's lab server or lab GPU. Write and test
  on your own machine, then send Andy one command to run.
- **Accuracy is portable:** Accuracy does not depend on the machine, so code, tests, and training
  can run anywhere.
- **Validation only:** Tune and choose on Validation. Test is scored once, in T19, after every
  choice is frozen.
- **Data:** Commit aggregate numbers only. Patient-level predictions and checkpoints stay off
  GitHub.

## Timeline

Red bars are the critical path for the computation. A delay on any of them moves the Dec 13
finish.

```mermaid
gantt
    dateFormat YYYY-MM-DD
    axisFormat %a %d
    title Computation due Sun Dec 13, report due the week of Dec 20
    section Andy
    T01 Pick the final Student :done, crit, t01, 2026-12-10, 2026-12-11
    T02 Choose the devices :t02, 2026-12-10, 2026-12-11
    T07 Add intervals to the Student gaps :t07, 2026-12-10, 2026-12-12
    T12 Run the GPU speed benchmark :t12, 2026-12-10, 2026-12-13
    T15 Make the Validation runs :crit, t15, 2026-12-12, 2026-12-13
    T19 Score Test once :crit, t19, 2026-12-13, 2026-12-14
    section Jason
    T03 Write overall scoring :t03, 2026-12-10, 2026-12-12
    T04 Write per-group scoring :t04, 2026-12-10, 2026-12-12
    T10 Fix the calibration plot :t10, 2026-12-10, 2026-12-12
    T16 Run the audit :crit, t16, 2026-12-12, 2026-12-13
    T18 Make the calibration plots :crit, t18, 2026-12-12, 2026-12-14
    section Robert
    T08 Write quant-aware INT8 :crit, t08, 2026-12-10, 2026-12-13
    T13 Build the side by side demo :t13, 2026-12-10, 2026-12-13
    section Sanjay
    T05 Write sensitivity and flip rate :t05, 2026-12-10, 2026-12-12
    T06 Write recalibration :t06, 2026-12-10, 2026-12-12
    section Shaurya
    T09 Try inference speedups :t09, 2026-12-10, 2026-12-13
    T11 Run the CPU speed benchmark :t11, 2026-12-10, 2026-12-13
    T14 Build the Pareto chart :t14, 2026-12-10, 2026-12-14
    T17 Compute cost per million ECGs :t17, 2026-12-12, 2026-12-13
    section Everyone
    T20 Write the final report :t20, 2026-12-14, 2026-12-21
```

The critical path in order:
T01 final Student, T08 quant-aware INT8, T15 Validation runs, T16 audit, T18 calibration plots,
T19 Test once. The report follows in the week of Dec 20.

## Tasks by person

### Andy

- [x] **T01 Pick the final Student**, due Thu Dec 10. Label weight 0.25 (83.17 over 6 seeds) is the final Student for every later ticket.
  - **Done when:** The README names the final Student and its 6 checkpoints.
  - **Waits for:** Nothing, start now
  - **Start from:** `results/student/README.md`
- [ ] **T02 Choose the devices**, due Thu Dec 10. Pick the one CPU machine and the GPU that every speed number will come from.
  - **Done when:** The README names both machines.
  - **Waits for:** Nothing, start now
  - **Start from:** `README.md`
- [ ] **T07 Add intervals to the Student gaps**, due Fri Dec 11. Compute the Student vs Teacher and Student vs EchoNext-Mini gaps with paired 95% intervals.
  - **Done when:** Gap files are committed for the final Student.
  - **Waits for:** T01
  - **Runs on:** Lab server (needs the Teacher's patient-level runs)
  - **Start from:** `scripts/compare_runs.py`
- [ ] **T12 Run the GPU speed benchmark**, due Sat Dec 12. Time every GPU-capable model in one run on the lab GPU.
  - **Done when:** One results file covers every model from one GPU.
  - **Waits for:** T01, T02
  - **Runs on:** Lab GPU
  - **Start from:** `scripts/time_student.py`
- [ ] **T15 Make the Validation runs**, due Sat Dec 12. Save Validation predictions for EchoNext-Mini, the Teacher, and the final Student in FP32, FP16, and both INT8 versions.
  - **Done when:** Runs are on the lab server and shared with the team.
  - **Waits for:** T01. The quant-aware run is added after T08.
  - **Runs on:** Lab GPU
  - **Start from:** `scripts/run_teacher.py`, `scripts/run_quantize.py`
- [ ] **T19 Score Test once**, due Sun Dec 13. Score every final model on Test one time, with recalibration applied, after every choice is frozen.
  - **Done when:** Test tables are committed.
  - **Waits for:** T14, T16, T18
  - **Runs on:** Lab server
  - **Start from:** `scripts/audit_runs.py`

### Jason

- [ ] **T03 Write overall scoring**, due Fri Dec 11. Fill in score_run: AUROC, calibration error, and Brier score for every output, each with a 95% interval from redrawing patients.
  - **Done when:** Tests pass and it runs on an existing Validation run.
  - **Waits for:** Nothing, start now
  - **Runs on:** Your machine
  - **Start from:** `src/compress_ecg/audit.py`
- [ ] **T04 Write per-group scoring**, due Fri Dec 11. Fill in score_groups: the same scores for each race and ethnicity, sex, age, and care setting group, naming the worst group.
  - **Done when:** Tests pass and it runs on an existing Validation run.
  - **Waits for:** T03 (same person, same day)
  - **Runs on:** Your machine
  - **Start from:** `src/compress_ecg/audit.py`, `scripts/audit_runs.py`
- [ ] **T10 Fix the calibration plot**, due Fri Dec 11. Draw the plot's dots at each bin's mean predicted risk so they sit on the line.
  - **Done when:** A test checks the dot positions.
  - **Waits for:** Nothing, start now
  - **Runs on:** Your machine
  - **Start from:** `src/compress_ecg/audit.py`
- [ ] **T16 Run the audit**, due Sat Dec 12. Run overall and per-group scoring on every T15 run.
  - **Done when:** Aggregate tables are committed for every model.
  - **Waits for:** T03, T04, T05, T06, T15
  - **Runs on:** Andy runs Jason's script on the lab server and Jason checks the tables
  - **Start from:** `scripts/audit_runs.py`
- [ ] **T18 Make the calibration plots**, due Sun Dec 13. Plot every model's calibration before and after recalibration.
  - **Done when:** A script makes all the plots.
  - **Waits for:** T06, T10, T16
  - **Runs on:** Andy runs Jason's script on the lab server and Jason checks the plots
  - **Start from:** `src/compress_ecg/audit.py`

### Robert

- [ ] **T08 Write quant-aware INT8**, due Sat Dec 12. Fill in train_int8_quant_aware, train it on the 6 final Student seeds, and score them on Validation.
  - **Done when:** 6 seeds scored next to INT8 post-training.
  - **Waits for:** T01. Training runs on Andy's GPU overnight Dec 11.
  - **Runs on:** Any GPU (Robert's Colab or the lab GPU)
  - **Start from:** `src/compress_ecg/quantize.py`
- [ ] **T13 Build the side by side demo**, due Sat Dec 12. Show the Teacher and the Student on synthetic ECGs with prediction, model size, and time per ECG.
  - **Done when:** The demo runs from one command.
  - **Waits for:** Build now. Swap in the final Student after T01.
  - **Runs on:** Your machine
  - **Start from:** `src/compress_ecg/quantize.py`, `profiling.synthetic_inputs`

### Sanjay

- [ ] **T05 Write sensitivity and flip rate**, due Fri Dec 11. Write two small functions: the share of sick patients flagged at one cutoff, and the share of patients whose flag changes after compression.
  - **Done when:** Tests pass and Jason can call them from score_groups.
  - **Waits for:** Nothing, start now
  - **Runs on:** Your machine
  - **Start from:** `src/compress_ecg/audit.py`
- [ ] **T06 Write recalibration**, due Fri Dec 11. Fill in recalibrate with temperature scaling and a prior-shift correction, fit on Validation only.
  - **Done when:** Tests pass.
  - **Waits for:** Nothing, start now
  - **Runs on:** Your machine
  - **Start from:** `src/compress_ecg/audit.py`

### Shaurya

- [ ] **T09 Try inference speedups**, due Sat Dec 12. Try torch.compile, operator fusion, and ONNX Runtime FP32 on the Student, with a profiler table before and after each.
  - **Done when:** Before and after tables are committed, all from the T02 CPU.
  - **Waits for:** T02
  - **Runs on:** Your machine, with before and after on the same one
  - **Start from:** `src/compress_ecg/profiling.py`, `scripts/run_profile.py`
- [ ] **T11 Run the CPU speed benchmark**, due Sat Dec 12. Write one script that times every model on synthetic ECGs at batch sizes 1, 8, 64, 256 and 1, 2, 4 threads, recording speed, memory, and file size. Run it on the final models.
  - **Done when:** One results file covers every model from one CPU.
  - **Waits for:** Script now. Final run after T01 and T08.
  - **Runs on:** Write it on your machine. Andy runs the final timing on the chosen CPU
  - **Start from:** `src/compress_ecg/profiling.py`
- [ ] **T17 Compute cost per million ECGs**, due Sat Dec 12. Turn measured throughput and a cited hourly price into a cost per million ECGs for each model and device.
  - **Done when:** One table is committed.
  - **Waits for:** T11, T12
  - **Runs on:** Your machine
  - **Start from:** `results/`
- [ ] **T14 Build the Pareto chart**, due Sun Dec 13. Plot accuracy, calibration, and worst-group score against speed and cost for every model.
  - **Done when:** A script draws it from the audit and speed files.
  - **Waits for:** Build now with current numbers. Final run after T16 and T17.
  - **Runs on:** Your machine
  - **Start from:** `scripts/audit_runs.py`

### Everyone

- [ ] **T20 Write the final report**, due the week of Dec 20. Each person writes the section for their tickets, and Andy merges the sections.
  - **Done when:** The report draft is complete.
  - **Waits for:** T19 for the final numbers. Writing can start any time.
  - **Start from:** `docs/`
