# Final audit, test

Every score is for the SHD output on the test ECGs, times 100. Student rows are the mean of
seeds 42 to 47. Sensitivity and flip rate use the Validation cutoff that flags
90% of SHD patients. Flip rate is the share of patients whose flag differs
from the FP32 Student of the same seed. Calibration error (ece) uses 10 equal-count bins.

## Overall

| model | precision | calibration | seeds | auroc | ece | brier | sensitivity | flip_rate_vs_fp32 |
|---|---|---|---|---|---|---|---|---|
| EchoNext-Mini | fp32 | none | 1 | 81.97 | 1.42 | 16.9 | 88.91 |  |
| EchoNext-Mini | fp32 | recalibrated | 1 | 81.97 | 1.14 | 16.89 | 89.39 |  |
| Teacher | fp32 | none | 1 | 85.78 | 2.98 | 15.03 | 90.08 |  |
| Teacher | fp32 | recalibrated | 1 | 85.78 | 1.14 | 14.92 | 91.59 |  |
| Student | fp32 | none | 6 | 84.0 | 3.37 | 16.0 | 89.74 |  |
| Student | fp32 | recalibrated | 6 | 84.0 | 1.04 | 15.85 | 92.72 |  |
| Student | fp16 | none | 6 | 84.0 | 3.36 | 16.0 | 89.75 | 0.04 |
| Student | fp16 | recalibrated | 6 | 84.0 | 1.02 | 15.85 | 92.72 | 0.02 |
| Student | int8 | none | 6 | 83.89 | 4.08 | 16.15 | 90.48 | 3.34 |
| Student | int8 | recalibrated | 6 | 83.89 | 1.28 | 15.91 | 92.91 | 3.23 |

## Worst group by type

Groups with fewer than 100 ECGs are left out of this table. `groups.csv` lists
every group.

| model | precision | calibration | subgroup_type | subgroup | auroc | group_size |
|---|---|---|---|---|---|---|
| EchoNext-Mini | fp32 | none | race_ethnicity | white | 80.41 | 1569.0 |
| EchoNext-Mini | fp32 | none | sex | male | 81.29 | 2711.0 |
| EchoNext-Mini | fp32 | none | age_at_ecg | 90-99 | 75.17 | 164.0 |
| EchoNext-Mini | fp32 | none | location_setting | procedural | 79.46 | 209.0 |
| EchoNext-Mini | fp32 | recalibrated | race_ethnicity | white | 80.41 | 1569.0 |
| EchoNext-Mini | fp32 | recalibrated | sex | male | 81.29 | 2711.0 |
| EchoNext-Mini | fp32 | recalibrated | age_at_ecg | 90-99 | 75.17 | 164.0 |
| EchoNext-Mini | fp32 | recalibrated | location_setting | procedural | 79.46 | 209.0 |
| Teacher | fp32 | none | race_ethnicity | other | 84.88 | 457.0 |
| Teacher | fp32 | none | sex | male | 85.4 | 2711.0 |
| Teacher | fp32 | none | age_at_ecg | 90-99 | 77.22 | 164.0 |
| Teacher | fp32 | none | location_setting | outpatient | 83.48 | 1059.0 |
| Teacher | fp32 | recalibrated | race_ethnicity | other | 84.88 | 457.0 |
| Teacher | fp32 | recalibrated | sex | male | 85.4 | 2711.0 |
| Teacher | fp32 | recalibrated | age_at_ecg | 90-99 | 77.22 | 164.0 |
| Teacher | fp32 | recalibrated | location_setting | outpatient | 83.48 | 1059.0 |
| Student | fp32 | none | race_ethnicity | white | 82.86 | 1569.0 |
| Student | fp32 | none | sex | female | 83.49 | 2731.0 |
| Student | fp32 | none | age_at_ecg | 80-89 | 77.52 | 682.0 |
| Student | fp32 | none | location_setting | inpatient | 81.71 | 2203.0 |
| Student | fp32 | recalibrated | race_ethnicity | white | 82.86 | 1569.0 |
| Student | fp32 | recalibrated | sex | female | 83.49 | 2731.0 |
| Student | fp32 | recalibrated | age_at_ecg | 80-89 | 77.52 | 682.0 |
| Student | fp32 | recalibrated | location_setting | inpatient | 81.71 | 2203.0 |
| Student | fp16 | none | race_ethnicity | white | 82.86 | 1569.0 |
| Student | fp16 | none | sex | female | 83.49 | 2731.0 |
| Student | fp16 | none | age_at_ecg | 80-89 | 77.51 | 682.0 |
| Student | fp16 | none | location_setting | inpatient | 81.71 | 2203.0 |
| Student | fp16 | recalibrated | race_ethnicity | white | 82.86 | 1569.0 |
| Student | fp16 | recalibrated | sex | female | 83.49 | 2731.0 |
| Student | fp16 | recalibrated | age_at_ecg | 80-89 | 77.51 | 682.0 |
| Student | fp16 | recalibrated | location_setting | inpatient | 81.71 | 2203.0 |
| Student | int8 | none | race_ethnicity | white | 82.68 | 1569.0 |
| Student | int8 | none | sex | female | 83.33 | 2731.0 |
| Student | int8 | none | age_at_ecg | 80-89 | 77.47 | 682.0 |
| Student | int8 | none | location_setting | inpatient | 81.65 | 2203.0 |
| Student | int8 | recalibrated | race_ethnicity | white | 82.68 | 1569.0 |
| Student | int8 | recalibrated | sex | female | 83.33 | 2731.0 |
| Student | int8 | recalibrated | age_at_ecg | 80-89 | 77.47 | 682.0 |
| Student | int8 | recalibrated | location_setting | inpatient | 81.65 | 2203.0 |
