# HPML Final Project: Shrinking an FDA-Cleared Heart Disease ECG Model Without Breaking Its Calibration or Fairness

> **Course:** COMS 6998 High Performance Machine Learning, Columbia University
> **Semester:** Fall 2026
> **Instructor:** Dr. Kaoutar El Maghraoui

An ECG is a cheap 10 second recording of the heart's electrical signal. A model can read one and
flag patients who likely have structural heart disease (SHD), a physical problem with the heart
that normally takes an ultrasound to find. We shrink such a model so it runs quickly on an
ordinary CPU, and check that it stays accurate, calibrated, and fair.

[All final results](FINAL_RESULTS.md) · [Project guide](docs/project_guide.md) ·
[Teacher guide](docs/teacher.md) · [Proposal](docs/proposal.pdf)

---

## Team Information

- **Team ID:** 42
- **Members:**
  - Andy Kim (kk3851, GitHub: [@andykimdev](https://github.com/andykimdev)): Teacher model, final scoring, and significance tests
  - Jason P'ng (jp4361, GitHub: [@jpngfile](https://github.com/jpngfile)): audit of accuracy, calibration, and patient groups
  - Robert Stott (rs4639, GitHub: [@2D-Cone](https://github.com/2D-Cone)): FP16 and INT8 quantization, and the CPU benchmark
  - Sanjay Kumar (svk2121, GitHub: [@sanjito31](https://github.com/sanjito31)): Student training, distillation, and recalibration
  - Shaurya Dugar (sd4127, GitHub: [@shauryaDugar](https://github.com/shauryaDugar)): data loading, baselines, and inference profiling

### Contribution Statements

- **Andy Kim:** [2 to 4 sentences, written by Andy]
- **Jason P'ng:** [2 to 4 sentences, written by Jason]
- **Robert Stott:** [2 to 4 sentences, written by Robert]
- **Sanjay Kumar:** [2 to 4 sentences, written by Sanjay]
- **Shaurya Dugar:** [2 to 4 sentences, written by Shaurya]

## Submission Links

| Item | Link |
| --- | --- |
| GitHub repository | https://github.com/andykimdev/compress_ECG |
| Experiment-tracking dashboard | [W&B report](https://forge.coreweave.com/wandb/kk3851-columbia-university/compress-ecg/reports/--VmlldzoxODQ1ODkzMw) (members only), static export in [`results/dashboard/`](results/dashboard) |
| Final report | [`deliverables/Team42_HPML_Final_Report.pdf`](deliverables/) |
| Final presentation | [`deliverables/Team42_HPML_Final_Presentation.pptx`](deliverables/) |

The report and presentation in `deliverables/` are the same files uploaded to CourseWorks.

---

## 1. Problem Statement

We target **inference**: scoring one ECG at a time on a CPU, as a clinic would, and large batches on
a GPU. Our most accurate model, the Teacher, has 90.4 million parameters and takes 215 ms per ECG on
4 CPU threads. The bottleneck we set out to remove is **compute**, the matrix multiplications that
fill most of that time. Accuracy alone is not enough for a medical model, so every smaller version is
also checked for calibration (whether a predicted 30% risk means 30%) and for its weakest patient
groups.

---

## 2. Model and Setup

- **Models:**
  - **Teacher:** [ECG-FM](https://github.com/bowang-lab/ECG-FM), a pretrained transformer, fine-tuned on our data. 90,383,340 parameters.
  - **EchoNext-Mini:** The released small [baseline](https://github.com/PierreElias/IntroECG), a 1D ResNet. 1,046,080 parameters.
  - **Student:** The EchoNext-Mini design made narrower, from 16 base channels to 5, and trained to copy the Teacher. 104,436 parameters.
- **Input and output:** 12 leads by 2,500 readings plus 7 routine numbers, giving 12 probabilities with overall SHD last.
- **Framework:** PyTorch 2.14.1 and ONNX Runtime 1.23.2.
- **Dataset:** [EchoNext](https://physionet.org/content/echonext/) on PhysioNet, 100,000 ECGs from 36,286 patients, under a signed data use agreement.
- **Changes from the upstream implementation:** A new output layer on ECG-FM that also reads the 7 routine numbers, the narrower Student, the distillation training, and the FP16, INT8, and ONNX versions.
- **Hardware:** 4 pinned threads of an AMD EPYC 9654 CPU, and one NVIDIA RTX PRO 6000 Blackwell GPU with 96 GB, CUDA 13.0, Ubuntu 22.04. The final Student was trained on an NVIDIA L4.

---

## 3. Baseline, Bottleneck and Optimizations

- **Baseline:** The Teacher in PyTorch FP32. It takes 215.23 ms per ECG on the CPU and 5.48 ms on
  the GPU at batch 1, and scores 85.78 AUROC on Test. EchoNext-Mini is the second reference, as the
  existing small model.
- **Bottleneck:** Compute. In the profiler trace of one ECG on the CPU, **matrix multiplication is
  78.9%** of the Teacher's operator time (`aten::addmm`, 184.8 ms in 72 calls). The Student has no
  transformer layers. Its largest cost is convolution, at 41.8% of only 1.7 ms. The rest is spread
  over hundreds of small calls that each do little work. Both come from
  [`operators.csv`](results/profiling/traces/cpu/operators.csv).
- **Bottleneck after the Student, on the GPU:** Launching work, not computing. For one ECG, the GPU is
  busy for 4.92 ms of the Teacher's 5.57 ms (88%) but only **0.34 ms of the Student's 2.33 ms (14%)**.
  The rest is the CPU launching 148 small kernels one by one. Busy times come from
  [`summary.csv`](results/profiling/traces/gpu/summary.csv), and the whole times from the same run
  [without the profiler](results/profiling/traces/gpu/untraced_times.csv).

Predicted effects are the targets in our plan, or follow from the sizes. Where we set none in
advance, the table says so. We chose these optimizations in the plan and took the CPU traces at the
end, so the first column explains each one with the profile in hand.

| Hypothesis | Optimization | Predicted effect | Measured effect |
| --- | --- | --- | --- |
| Most Teacher time is matrix multiplication, so a small convolutional model avoids it | Distill the Teacher into a 0.10M parameter Student | AUROC within about 2 points | CPU 135 times faster, GPU 3.0 times faster at batch 1. AUROC 1.78 points lower (2.22 to 1.33) |
| Small calls cost more than the math at batch 1, so a runtime with less work per call should help | Run the Student in ONNX Runtime | Faster, no target set | Against PyTorch at batch 1, 4.9 times faster on CPU and 2.9 times on GPU |
| Half the bits hold the same ranking | Store the Student in FP16 | Half the size, same AUROC | Half the size, same AUROC. 4.7 times slower on this CPU |
| 8-bit weights and math shrink the model further | Quantize the Student to INT8 after training | About 0.1 MB | 0.11 MB, AUROC 0.11 points lower. 1.6 times slower than ONNX FP32 on CPU, and 1.9 times on GPU |
| Training waits on looking up each batch's row and Teacher output | Index them once per run, and keep the loader workers alive in pinned memory | Less waiting, no target set | Wait falls from 15% to 1.2% of step time. 918 to 1,425 ECGs per second |

The last row is a training change, timed in 3 alternating rounds with 4 loader workers. The files are
in [`results/student/profiling/`](results/student/profiling). We also compared `torch.compile`,
operator fusion, and ONNX Runtime [on the same CPU and GPU](results/deployment/README.md#speedup-experiment)
and on an Apple M2 laptop, with a [profile of each](results/deployment/t08/analysis.md).

---

## 4. Results Summary

The baseline is the Teacher. The optimized model is the final Student in ONNX Runtime FP32, the
fastest version we measured for one ECG at a time on both devices. Speed is the median of 3 sessions, and accuracy is the mean of 6 seeds.

| Metric | Baseline | Optimized | Change | Source (run or file) |
| --- | --- | --- | --- | --- |
| Test AUROC | 85.78 | 84.00 | -1.78 (-2.22 to -1.33) | [comparisons.csv](results/significance/test/comparisons.csv) |
| Test calibration error, recalibrated | 1.14 | 1.04 | -0.10, not tested | [summary.csv](results/audit/test/summary.csv) |
| CPU latency, batch 1 (p50) | 215.23 ms | 0.32 ms | 665 times faster | [timing_sessions.csv](results/profiling/timing_sessions.csv) |
| CPU throughput, batch 8 | 4.7 ECGs/s | 6,114 ECGs/s | 1,313 times higher | [timing_sessions.csv](results/profiling/timing_sessions.csv) |
| GPU latency, batch 1 (p50) | 5.48 ms | 0.64 ms | 8.5 times faster | [timing_sessions.csv](results/profiling/timing_sessions.csv) |
| GPU throughput, batch 256 | 755 ECGs/s | 237,361 ECGs/s | 314 times higher | [timing_sessions.csv](results/profiling/timing_sessions.csv) |
| Peak GPU memory, batch 256, PyTorch | 6,459 MB | 85 MB | 76 times smaller | [Teacher](results/teacher/final_speed_gpu.json), [Student](results/student/final_speed_gpu.json) |
| CPU cost per million ECGs, batch 1 | $7.47 | $0.0112 | 665 times cheaper | [cost_per_million.csv](results/deployment/cost_per_million.csv) |
| Weight size | 361.5 MB | 0.42 MB | 871 times smaller | [weight_bytes.csv](results/profiling/weight_bytes.csv) |

**Measurement method:** Each session times random ECGs already in memory and keeps its median call.
The table gives the median of 3 sessions, each with 100 timed calls after 300 warm-up calls. The
Teacher on the CPU uses 20 and 20, because it is slow there. On the GPU, the clock is read only after
the GPU has finished. [FINAL_RESULTS.md](FINAL_RESULTS.md) gives every range, interval, and test.

**Headline result:** A 104,436 parameter Student scores ECGs 135 times faster than its 90.4 million
parameter Teacher on 4 CPU threads, 665 times faster in ONNX Runtime, for 1.78 points of AUROC
(85.78 to 84.00 on 5,442 Test ECGs).

---

## 5. Repository Structure

```
.
├── README.md
├── FINAL_RESULTS.md            # every final number, its interval, and its source
├── LICENSE
├── requirements.txt            # pinned versions used for the reported results
├── requirements-teacher.txt    # adds the Teacher's packages, Python 3.10 only
├── requirements-onnx-gpu.txt   # separate environment for ONNX Runtime on a GPU
├── configs/                    # one config per training experiment
├── scripts/                    # commands that train, compress, time, and score
├── src/compress_ecg/           # data loading, models, distillation, quantization, audit
├── notebooks/                  # exploration and figures
├── demo/                       # web page of the live demo
├── tests/                      # unit tests on synthetic ECGs
├── results/                    # aggregate tables, figures, traces, and Student weights
├── docs/                       # proposal and guides
└── deliverables/               # final report and presentation
```

The [project guide](docs/project_guide.md#code-map) says which module does what and who owns it.

---

## 6. How to Reproduce

### 6.1 Environment

```bash
git clone https://github.com/andykimdev/compress_ECG.git
cd compress_ECG
python3.10 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-deps
```

**Requirements:** Python 3.10 or later, and Python 3.10 exactly for the Teacher. The reported GPU
numbers use CUDA 13.0. The Teacher needs 6.5 GB of GPU memory at batch 256, and the Student needs
0.1 GB.

#### Teacher setup

Only commands that build the Teacher need this. It adds fairseq-signals, the library ECG-FM is
written in.

```bash
pip install -r requirements-teacher.txt
```

### 6.2 Data

Graders can skip this step, because the quickstart in Section 6.6 uses random ECGs.

The dataset is not committed, and no script can download it, because each person has to sign the
[EchoNext](https://physionet.org/content/echonext/) data use agreement first. The
[project guide](docs/project_guide.md#how-to-get-the-data) gives the steps. The public model weights
do have a script, which checks each file against its hash.

```bash
bash scripts/download_weights.sh
```

### 6.3 Baseline and Optimized Runs

These need the dataset. Run them from the repository root, in this order.

```bash
TEACHER=soup6_lr1e-05_hlr0.0001_do0.5_tab_ema0.999_ev4_byshd
# Baselines: EchoNext-Mini, then the Teacher, which the Teacher guide explains how to get
python scripts/run_baseline.py --model mini --split val --limit 0
python scripts/run_teacher.py --device cuda --checkpoint checkpoints/teacher/runs/$TEACHER/best.pt \
  --run-id $TEACHER --score-splits train val
# Optimized: distill the Student, then make its FP16, ONNX, and INT8 versions
python scripts/run_student.py --config configs/student_final.json --seed 42 --device cuda \
  --output-dir checkpoints/student/student_hlw0.25_s42
python scripts/run_quantize.py --student checkpoints/student/student_hlw0.25_s42/best_student.pt \
  --output-dir checkpoints/quantized/student_hlw0.25_s42
```

### 6.4 Evaluation

Score the saved final Student on Validation without training.

```bash
python scripts/run_student.py --checkpoint results/student/student_hlw0.25_s42/best_student.pt --device cuda
```

The scores go to `runs/student/val/metrics.json`. SHD AUROC should be 83.39 for this seed.

[FINAL_RESULTS.md](FINAL_RESULTS.md#how-to-reproduce) lists the commands behind each final table.

### 6.5 Profiling

```bash
python scripts/run_profile.py --student results/student/student_hlw0.25_s42/best_student.pt \
  --device cpu --threads 4 --batch-sizes 1 8 --trace-dir runs/traces --output runs/profile.csv
python scripts/summarize_traces.py --traces runs/traces/*.json --output-dir runs/traces
```

Open a trace at https://ui.perfetto.dev. The traces behind Section 3 are in
[`results/profiling/traces/`](results/profiling/traces). Each covers one forward pass on random ECGs.

The timeline below is the Student's GPU trace at batch 1 in Perfetto. The top track is the CPU thread
launching operators, and `stream 7` holds the GPU kernels, which run as short slivers with gaps between
them.

![Perfetto timeline of one Student forward pass on GPU at batch 1](results/profiling/student_gpu_batch1_perfetto.jpg)

### 6.6 Quickstart: Headline Result

This reproduces the speedup in Section 4 with public files only. The last command takes about 2
minutes on 4 CPU threads, after a 1.5 GB download.

```bash
pip install -r requirements-teacher.txt
bash scripts/download_weights.sh
python scripts/benchmark_cpu.py --student results/student/student_hlw0.25_s42/best_student.pt \
  --include-mini --public-teacher --batch-sizes 1 8 --threads 4 --warmup 20 --repeats 20 \
  --output runs/quickstart.csv
```

Divide `latency_p50_ms` of `teacher_public_weights` by that of `student_fp32`. In a fresh clone on our
server this gave 209.1 ms and 1.60 ms at batch 1, which is **130 times**. The ratio will differ on
another CPU.

- **The Teacher here:** It has the same design as ours, with the public ECG-FM weights in place of our
  fine-tuned ones. Speed does not depend on the weight values.
- **The AUROC numbers:** They need the restricted dataset, so they cannot be reproduced from public
  files.

### 6.7 Live Demo

This introduces the Teacher, EchoNext-Mini, and the Student by size, times them on your own CPU, and
shows ECGs flowing into each model and answers flowing out, in a browser tab. It uses the same setup
as Section 6.6, and the timed ECGs are random numbers, not patient data.

```bash
python scripts/run_demo.py --public-teacher
```

- **Move through it:** Press Space, the right arrow, or a clicker's next button. The left arrow goes back.
- **Watch it speed up:** The flow starts 100 times slower than real and reaches real speed in 5 seconds.
  The measured speeds then appear.
- **Read the picture:** Every lane shares one scale, so the streams compare the models' speeds, and the
  area of each box matches the model's parameter count.
- **Read the numbers:** Each model is timed for 2 seconds while the opening is on screen, one ECG at a
  time. The flow is an animation drawn from those measured speeds. They change with the computer and
  from run to run, so plug the laptop in and close other programs first.
- **Use the fine-tuned Teacher:** Leave out `--public-teacher` if you have our checkpoint in
  `checkpoints/`. The speed is the same.
- **Runtimes:** EchoNext-Mini and the Student both run in ONNX Runtime, so the gap between them comes
  from the models. The Teacher runs in PyTorch, which was the faster of the two for it on an Apple M4 Pro.
- **Read the summary:** Each press brings in one more score, which are AUROC, AUROC for ages 80 to 89, and
  calibration error after recalibration.
- **Parameters and scores:** The page reads them from [`results/`](results). They are not measured live.
- **Names on screen:** Each model shows a description under its name. EchoNext-Mini is labeled FDA
  Cleared Research Model because it is the small research version of EchoNext, and only the full
  EchoNext is FDA-cleared.

**Checkpoints:** The six final Students are in [`results/student/`](results/student), as
`student_hlw0.25_s42` to `_s47`. The Teacher is in a private Hugging Face repository, for team members
who signed the data use agreement.

---

## 7. Experiment Tracking

- **Dashboard:** [Baseline vs optimized report](https://forge.coreweave.com/wandb/kk3851-columbia-university/compress-ecg/reports/--VmlldzoxODQ1ODkzMw)
- **Platform:** Weights & Biases. Columbia's organization does not allow public projects, so the
  project `kk3851-columbia-university/compress-ecg` opens only for invited members.
- **Run tags:** Baseline runs are tagged `baseline`: the final Teacher (the 6-run weight average), its
  evaluation, and EchoNext-Mini's evaluation. Optimized runs are tagged `optimized`: the 6 final Student
  training runs (`student_hlw0.25_s42` to `_s47`) and the INT8 evaluation.
- **Report or saved view:** The report above filters to the two tags and shows the Student's
  validation AUROC and loss per epoch, GPU utilization and memory, validation SHD AUROC for both tags,
  and a side by side comparison of every run's settings.

Because the project cannot be made public, a static export of the report is in
[`results/dashboard/`](results/dashboard): screenshots of every chart and the tagged runs' summary
values. Each Student run's settings, curves, speed, and GPU memory are also in
[`results/student/`](results/student), and every Teacher run is in
[`results/teacher/runs.csv`](results/teacher/runs.csv).

---

## 8. Correctness, Trade-offs and Observations

**Correctness or quality check:** Every version was scored on the same 5,442 Test ECGs, once, after
every choice was frozen. Our target was an AUROC within about 2 points of the Teacher.

- **Student against the Teacher:** The gap is 1.78 points. Its 95% interval is 1.33 to 2.22, so the
  data **do not show** that the true gap is below 2.
- **ONNX export against PyTorch:** The scores on sample inputs match within 0.001.
- **FP16 and INT8 against the Student:** FP16 changes the flag of 0.04% of patients, and INT8 changes
  3.34%.

**Observations:**

- **Distillation:** The Student is 135 times faster on the CPU because it does not have the matrix
  multiplications that take 78.9% of the Teacher's time. It also scores 2.03 points above
  EchoNext-Mini, which has 10 times its parameters. Copying the Teacher added 0.69 points over
  training the same Student on labels alone (p = 0.003, on Validation). On the GPU the gain is only
  3.0 times at batch 1, because the GPU sits idle for most of the Student's time. At batch 256 each
  launch does 256 times the work, and the gain is 170 times.
- **ONNX Runtime:** This gives the same predictions 4.9 times faster on the CPU at batch 1 and 3.4 times
  at batch 8. On the GPU it is 2.9 times faster at batch 1 and 1.8 times at batch 256. Both gains are
  larger at batch 1, where the profiles show the least time in the math itself.
- **torch.compile:** On the CPU it is 1.6 times faster than regular PyTorch at batch 1, and ONNX Runtime
  beats it at every batch size we tried. On the GPU it is 2.2 times faster at batch 1, behind ONNX
  Runtime at 2.8 times. At batch 256 it is the fastest, at 2.1 times against 1.8 for ONNX Runtime.
- **What did not work, FP16 on CPU:** It is 4.7 times slower than FP32 at batch 1. The EPYC 9654 has no
  instructions for 16-bit arithmetic in this format.
- **What did not work, INT8 for speed:** It is 1.6 times slower than ONNX FP32 on the CPU. The INT8
  graph runs 162 [steps](results/profiling/traces/cpu/onnx_operators.json) that convert between 8-bit
  and 32-bit numbers, which the FP32 graph does not have. On the GPU, ONNX Runtime runs none of its
  convolutions in 8 bits. INT8 also raises calibration error by 0.70 points, and ONNX FP32 beats it on
  accuracy, speed, and [cost](results/deployment/README.md), so it is worth using only where 0.11 MB
  matters.
- **Trade-offs:** The Student costs 1.78 points of AUROC overall and 2.28 at ages 80 to 89. Recalibration
  on Validation lowers its calibration error from 3.37 to 1.04, at no cost to AUROC.

![Weight size and time per ECG of each model](results/figures/cost.png)

![AUROC of each model on Validation, Test, and the two oldest age groups](results/figures/accuracy.png)

---

## 9. AI Use Disclosure

**Did your team use any AI tool in this project?**

- [ ] No, we did not use any AI tool.
- [x] Yes, as described below.

We used Claude and ChatGPT to help us code and debug, figure out how to connect the results with
Perfetto, and write the HTML structure for the Demo. We tracked the experiments with W&B and
interpreted the results ourselves.

| Tool | What we used it for | Files or sections affected | How we checked the result |
| --- | --- | --- | --- |
| Claude, ChatGPT | Coding and debugging | `src/`, `scripts/` | We tracked the experiments with W&B and interpreted the results ourselves |
| Claude, ChatGPT | Connecting the results with Perfetto traces | `results/profiling/traces/` | We tracked the experiments with W&B and interpreted the results ourselves |
| Claude, ChatGPT | HTML structure for the Demo | `demo/index.html` | We tracked the experiments with W&B and interpreted the results ourselves |

By submitting, the team confirms that the analysis, interpretations, and conclusions are our own and
that all AI assistance is disclosed above.

---

## 10. License and Citation

Released under the MIT License. See [`LICENSE`](LICENSE). EchoNext data is not part of this repository
and stays under its own agreement.

```bibtex
@misc{compressecg2026hpml,
  title  = {Shrinking an FDA-Cleared Heart Disease ECG Model Without Breaking Its Calibration or Fairness},
  author = {Kim, Andy and P'ng, Jason and Stott, Robert and Kumar, Sanjay and Dugar, Shaurya},
  year   = {2026},
  note   = {HPML Fall 2026 Final Project, Columbia University},
  url    = {https://github.com/andykimdev/compress_ECG}
}
```

**Contact:** Open a GitHub Issue.
