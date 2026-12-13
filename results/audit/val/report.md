# Final audit, val

Every score is for the SHD output on the val ECGs, times 100. Student rows are the mean of
seeds 42 to 47. Sensitivity and flip rate use the Validation cutoff that flags
90% of SHD patients. Flip rate is the share of patients whose flag differs
from the FP32 Student of the same seed. Calibration error (ece) uses 10 equal-count bins.

## Overall

| model | precision | calibration | seeds | auroc | ece | brier | sensitivity | flip_rate_vs_fp32 |
|---|---|---|---|---|---|---|---|---|
| EchoNext-Mini | fp32 | none | 1 | 81.48 | 1.65 | 17.17 | 90.0 |  |
| Teacher | fp32 | none | 1 | 85.15 | 3.66 | 15.44 | 90.0 |  |
| Student | fp32 | none | 6 | 83.17 | 4.41 | 16.55 | 90.0 |  |
| Student | fp16 | none | 6 | 83.17 | 4.41 | 16.55 | 89.98 | 0.06 |
| Student | int8 | none | 6 | 83.05 | 5.12 | 16.77 | 90.84 | 3.34 |

## Worst group by type

Groups with fewer than 100 ECGs are left out of this table. `groups.csv` lists
every group.

| model | precision | calibration | subgroup_type | subgroup | auroc | group_size |
|---|---|---|---|---|---|---|
| EchoNext-Mini | fp32 | none | race_ethnicity | asian | 78.7 | 134.0 |
| EchoNext-Mini | fp32 | none | sex | female | 80.62 | 2356.0 |
| EchoNext-Mini | fp32 | none | age_at_ecg | 90-99 | 75.17 | 144.0 |
| EchoNext-Mini | fp32 | none | location_setting | procedural | 75.45 | 177.0 |
| Teacher | fp32 | none | race_ethnicity | asian | 81.09 | 134.0 |
| Teacher | fp32 | none | sex | female | 84.49 | 2356.0 |
| Teacher | fp32 | none | age_at_ecg | 20-29 | 78.24 | 212.0 |
| Teacher | fp32 | none | location_setting | procedural | 79.46 | 177.0 |
| Student | fp32 | none | race_ethnicity | asian | 80.81 | 134.0 |
| Student | fp32 | none | sex | female | 82.37 | 2356.0 |
| Student | fp32 | none | age_at_ecg | 90-99 | 77.0 | 144.0 |
| Student | fp32 | none | location_setting | procedural | 77.18 | 177.0 |
| Student | fp16 | none | race_ethnicity | asian | 80.8 | 134.0 |
| Student | fp16 | none | sex | female | 82.37 | 2356.0 |
| Student | fp16 | none | age_at_ecg | 90-99 | 76.99 | 144.0 |
| Student | fp16 | none | location_setting | procedural | 77.18 | 177.0 |
| Student | int8 | none | race_ethnicity | asian | 80.6 | 134.0 |
| Student | int8 | none | sex | female | 82.34 | 2356.0 |
| Student | int8 | none | age_at_ecg | 90-99 | 76.41 | 144.0 |
| Student | int8 | none | location_setting | procedural | 76.76 | 177.0 |
