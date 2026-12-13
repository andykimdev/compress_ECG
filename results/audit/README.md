# Final audit

This folder holds the audit of every final model, made by `scripts/run_final_audit.py` on the
lab server. `val/` was run first. `test/` is the one Test scoring, run on Dec 13 after every
choice was frozen. Only aggregate scores are here.

## What each file holds

- **`summary.csv`:** One row per model and precision, with Student rows averaged over seeds 42
  to 47.
- **`overall.csv`:** One row per run, before averaging.
- **`groups.csv`:** The same scores inside each race and ethnicity, sex, 10-year age band, and
  care setting group.
- **`worst_groups.csv`:** The lowest-AUROC group of each type, among groups with at least 100 ECGs.
- **`plots/`:** SHD calibration plots for EchoNext-Mini, the Teacher, and Student seed 42.
- **`report.md`:** The summary and worst-group tables as text.

## Results on Test

Scores are for the SHD output on the 5,442 Test ECGs, times 100. Student rows are the mean of 6
seeds. Calibration error uses 10 equal-count bins.

| Model | AUROC | Calibration error | Calibration error after recalibration | Brier score |
|---|---|---|---|---|
| Teacher | 85.78 | 2.98 | 1.14 | 15.03 |
| Final Student, FP32 | 84.00 | 3.37 | 1.04 | 16.00 |
| Final Student, FP16 | 84.00 | 3.36 | 1.02 | 16.00 |
| Final Student, INT8 | 83.89 | 4.08 | 1.28 | 16.15 |
| EchoNext-Mini | 81.97 | 1.42 | 1.14 | 16.90 |

- **Accuracy:** The final Student is 1.78 points below the Teacher on Test and 2.03 above
  EchoNext-Mini.
- **Calibration:** Recalibration fit on Validation cuts the Student's calibration error from
  3.37 to 1.04 without changing its AUROC.
- **Decisions:** At the Validation cutoff that flags 90% of SHD patients, FP16 changes 0.04% of
  patients' flags and INT8 changes 3.34%, compared with the FP32 Student.
- **Worst groups:** The Student's lowest group is age 80 to 89 at 77.52, next to the Teacher's
  lowest, age 90 to 99, at 77.22.

## How the cutoff and recalibration work

- **Cutoff:** Sensitivity and flip rate use the highest cutoff that flags 90% of SHD patients
  on Validation, set per model, and for each seed from its FP32 Student.
- **Recalibration:** A scale and an offset on each output's log-odds, fit on Validation and
  applied to Test. It keeps the ranking, so AUROC does not change.
- **Recalibrated sensitivity:** The recalibrated rows reuse the cutoff from before
  recalibration, so their sensitivity and flip rate are not at a matched operating point. Use
  the rows without recalibration for decisions.
