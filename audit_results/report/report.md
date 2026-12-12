# Audit Report

## Overall Comparison

| run | auroc | brier | ece | mean_latency_ms | parameter_count |
| --- | --- | --- | --- | --- | --- |
| mini_test | 0.819711 | 0.169011 | 0.014236 | 6.7628 | 1046080 |
| teacher_test | 0.85779 | 0.150286 | 0.0297873 |  |  |
| student_test | 0.826123 | 0.165923 | 0.0134186 | 2.52528 | 104436 |
| student_fp16_test | 0.826123 | 0.165923 | 0.013418 | 10.4574 | 104436 |
| student_int8_post_test | 0.82546 | 0.16617 | 0.0143723 |  |  |

## Subgroup Comparisons by Run

### mini_test

#### Subgroup Metrics

| subgroup_type | subgroup | auroc | brier | ece | group_size |
| --- | --- | --- | --- | --- | --- |
| age_at_ecg | 10-19 | 0.916667 | 0.182868 | 0.318072 | 7 |
| age_at_ecg | 20-29 | 0.770395 | 0.121736 | 0.0690395 | 230 |
| age_at_ecg | 30-39 | 0.78843 | 0.149228 | 0.0569571 | 360 |
| age_at_ecg | 40-49 | 0.835993 | 0.13803 | 0.0575059 | 529 |
| age_at_ecg | 50-59 | 0.840896 | 0.153141 | 0.0408932 | 998 |
| age_at_ecg | 60-69 | 0.805634 | 0.172245 | 0.0183551 | 1318 |
| age_at_ecg | 70-79 | 0.779012 | 0.192006 | 0.0489129 | 1154 |
| age_at_ecg | 80-89 | 0.757838 | 0.195011 | 0.0592306 | 682 |
| age_at_ecg | 90-99 | 0.751735 | 0.178741 | 0.122818 | 164 |
| location_setting | emergency | 0.822122 | 0.164838 | 0.0278832 | 1971 |
| location_setting | inpatient | 0.796976 | 0.18442 | 0.0327159 | 2203 |
| location_setting | outpatient | 0.79487 | 0.14063 | 0.0362607 | 1059 |
| location_setting | procedural | 0.794559 | 0.189745 | 0.10598 | 209 |
| race_ethnicity | asian | 0.813425 | 0.171455 | 0.0983654 | 153 |
| race_ethnicity | black | 0.817441 | 0.175824 | 0.0499081 | 846 |
| race_ethnicity | hispanic | 0.826868 | 0.159224 | 0.0221365 | 1649 |
| race_ethnicity | other | 0.814903 | 0.173076 | 0.050914 | 457 |
| race_ethnicity | unknown | 0.833115 | 0.16587 | 0.0520349 | 768 |
| race_ethnicity | white | 0.804082 | 0.175739 | 0.0202277 | 1569 |
| sex | female | 0.819149 | 0.161436 | 0.016888 | 2731 |
| sex | male | 0.812858 | 0.176642 | 0.0315405 | 2711 |

#### Calibration Plot

![Calibration plot for mini_test](mini_test_shd_calibration.png)

### teacher_test

#### Subgroup Metrics

| subgroup_type | subgroup | auroc | brier | ece | group_size |
| --- | --- | --- | --- | --- | --- |
| age_at_ecg | 10-19 | 0.916667 | 0.131681 | 0.204201 | 7 |
| age_at_ecg | 20-29 | 0.784211 | 0.114325 | 0.0599884 | 230 |
| age_at_ecg | 30-39 | 0.845228 | 0.126561 | 0.0542056 | 360 |
| age_at_ecg | 40-49 | 0.866751 | 0.12758 | 0.0456759 | 529 |
| age_at_ecg | 50-59 | 0.873774 | 0.132505 | 0.0232039 | 998 |
| age_at_ecg | 60-69 | 0.852094 | 0.149235 | 0.0285486 | 1318 |
| age_at_ecg | 70-79 | 0.82729 | 0.17069 | 0.0529885 | 1154 |
| age_at_ecg | 80-89 | 0.79794 | 0.181937 | 0.0707245 | 682 |
| age_at_ecg | 90-99 | 0.772159 | 0.168271 | 0.109725 | 164 |
| location_setting | emergency | 0.861021 | 0.146781 | 0.0308603 | 1971 |
| location_setting | inpatient | 0.838443 | 0.16524 | 0.0402007 | 2203 |
| location_setting | outpatient | 0.834782 | 0.124309 | 0.0318718 | 1059 |
| location_setting | procedural | 0.854552 | 0.157338 | 0.0454828 | 209 |
| race_ethnicity | asian | 0.883133 | 0.136529 | 0.0731683 | 153 |
| race_ethnicity | black | 0.858173 | 0.154304 | 0.047381 | 846 |
| race_ethnicity | hispanic | 0.857745 | 0.144656 | 0.0389753 | 1649 |
| race_ethnicity | other | 0.848774 | 0.159536 | 0.0531295 | 457 |
| race_ethnicity | unknown | 0.863597 | 0.148549 | 0.0393023 | 768 |
| race_ethnicity | white | 0.850072 | 0.153533 | 0.0334176 | 1569 |
| sex | female | 0.856401 | 0.145827 | 0.037963 | 2731 |
| sex | male | 0.854009 | 0.154777 | 0.0335686 | 2711 |

#### Calibration Plot

![Calibration plot for teacher_test](teacher_test_shd_calibration.png)

### student_test

#### Subgroup Metrics

| subgroup_type | subgroup | auroc | brier | ece | group_size |
| --- | --- | --- | --- | --- | --- |
| age_at_ecg | 10-19 | 0.916667 | 0.180199 | 0.315986 | 7 |
| age_at_ecg | 20-29 | 0.788026 | 0.111099 | 0.0577888 | 230 |
| age_at_ecg | 30-39 | 0.791251 | 0.143938 | 0.0652745 | 360 |
| age_at_ecg | 40-49 | 0.837263 | 0.137327 | 0.04776 | 529 |
| age_at_ecg | 50-59 | 0.843506 | 0.152236 | 0.0356789 | 998 |
| age_at_ecg | 60-69 | 0.812244 | 0.16916 | 0.0270318 | 1318 |
| age_at_ecg | 70-79 | 0.785834 | 0.188481 | 0.0588143 | 1154 |
| age_at_ecg | 80-89 | 0.763699 | 0.191252 | 0.0668328 | 682 |
| age_at_ecg | 90-99 | 0.751735 | 0.175914 | 0.109589 | 164 |
| location_setting | emergency | 0.829175 | 0.161628 | 0.0233587 | 1971 |
| location_setting | inpatient | 0.804751 | 0.180592 | 0.0267183 | 2203 |
| location_setting | outpatient | 0.799595 | 0.139082 | 0.0484115 | 1059 |
| location_setting | procedural | 0.795017 | 0.187803 | 0.0779197 | 209 |
| race_ethnicity | asian | 0.807917 | 0.176804 | 0.0875219 | 153 |
| race_ethnicity | black | 0.824697 | 0.171653 | 0.0424504 | 846 |
| race_ethnicity | hispanic | 0.834978 | 0.155629 | 0.0137923 | 1649 |
| race_ethnicity | other | 0.819416 | 0.170861 | 0.0489994 | 457 |
| race_ethnicity | unknown | 0.840209 | 0.162205 | 0.0334863 | 768 |
| race_ethnicity | white | 0.810213 | 0.172973 | 0.0316632 | 1569 |
| sex | female | 0.821172 | 0.161058 | 0.0124943 | 2731 |
| sex | male | 0.823565 | 0.170824 | 0.0277232 | 2711 |

#### Calibration Plot

![Calibration plot for student_test](student_test_shd_calibration.png)

### student_fp16_test

#### Subgroup Metrics

| subgroup_type | subgroup | auroc | brier | ece | group_size |
| --- | --- | --- | --- | --- | --- |
| age_at_ecg | 10-19 | 0.916667 | 0.180291 | 0.316026 | 7 |
| age_at_ecg | 20-29 | 0.788026 | 0.111075 | 0.0576572 | 230 |
| age_at_ecg | 30-39 | 0.791293 | 0.143926 | 0.0652661 | 360 |
| age_at_ecg | 40-49 | 0.837322 | 0.137315 | 0.0476745 | 529 |
| age_at_ecg | 50-59 | 0.843498 | 0.152243 | 0.0374439 | 998 |
| age_at_ecg | 60-69 | 0.812249 | 0.169149 | 0.0269558 | 1318 |
| age_at_ecg | 70-79 | 0.785837 | 0.188488 | 0.0588771 | 1154 |
| age_at_ecg | 80-89 | 0.76368 | 0.191269 | 0.0668876 | 682 |
| age_at_ecg | 90-99 | 0.751933 | 0.175943 | 0.109647 | 164 |
| location_setting | emergency | 0.82918 | 0.161627 | 0.0233393 | 1971 |
| location_setting | inpatient | 0.804744 | 0.180599 | 0.0267882 | 2203 |
| location_setting | outpatient | 0.799616 | 0.139067 | 0.0483081 | 1059 |
| location_setting | procedural | 0.794926 | 0.187824 | 0.0780145 | 209 |
| race_ethnicity | asian | 0.807917 | 0.176811 | 0.0875125 | 153 |
| race_ethnicity | black | 0.824719 | 0.171663 | 0.0425816 | 846 |
| race_ethnicity | hispanic | 0.834961 | 0.155626 | 0.0137332 | 1649 |
| race_ethnicity | other | 0.819397 | 0.170856 | 0.0489839 | 457 |
| race_ethnicity | unknown | 0.840212 | 0.16221 | 0.0309551 | 768 |
| race_ethnicity | white | 0.810211 | 0.172969 | 0.0316797 | 1569 |
| sex | female | 0.821176 | 0.161057 | 0.0125491 | 2731 |
| sex | male | 0.823563 | 0.170825 | 0.0277027 | 2711 |

#### Calibration Plot

![Calibration plot for student_fp16_test](student_fp16_test_shd_calibration.png)

### student_int8_post_test

#### Subgroup Metrics

| subgroup_type | subgroup | auroc | brier | ece | group_size |
| --- | --- | --- | --- | --- | --- |
| age_at_ecg | 10-19 | 0.916667 | 0.17645 | 0.314508 | 7 |
| age_at_ecg | 20-29 | 0.788224 | 0.112176 | 0.0610966 | 230 |
| age_at_ecg | 30-39 | 0.791693 | 0.144159 | 0.0607727 | 360 |
| age_at_ecg | 40-49 | 0.835578 | 0.138129 | 0.0538762 | 529 |
| age_at_ecg | 50-59 | 0.841471 | 0.152676 | 0.0371703 | 998 |
| age_at_ecg | 60-69 | 0.811855 | 0.169634 | 0.026365 | 1318 |
| age_at_ecg | 70-79 | 0.785053 | 0.188525 | 0.0509566 | 1154 |
| age_at_ecg | 80-89 | 0.764282 | 0.190724 | 0.0545819 | 682 |
| age_at_ecg | 90-99 | 0.751636 | 0.17507 | 0.0978778 | 164 |
| location_setting | emergency | 0.829168 | 0.161455 | 0.022269 | 1971 |
| location_setting | inpatient | 0.804153 | 0.180685 | 0.0244873 | 2203 |
| location_setting | outpatient | 0.79787 | 0.140475 | 0.0467852 | 1059 |
| location_setting | procedural | 0.794422 | 0.187824 | 0.0676733 | 209 |
| race_ethnicity | asian | 0.80654 | 0.178533 | 0.0721614 | 153 |
| race_ethnicity | black | 0.825618 | 0.171028 | 0.0426883 | 846 |
| race_ethnicity | hispanic | 0.834395 | 0.155793 | 0.0210032 | 1649 |
| race_ethnicity | other | 0.817198 | 0.171707 | 0.0704461 | 457 |
| race_ethnicity | unknown | 0.839393 | 0.162424 | 0.0227382 | 768 |
| race_ethnicity | white | 0.809322 | 0.17347 | 0.0309088 | 1569 |
| sex | female | 0.820706 | 0.161179 | 0.0145905 | 2731 |
| sex | male | 0.822563 | 0.171197 | 0.0214902 | 2711 |

#### Calibration Plot

![Calibration plot for student_int8_post_test](student_int8_post_test_shd_calibration.png)
