# ECG inference costs

Estimated USD to process one million ECGs, **one ECG at a time**. The times are the medians of 3
sessions behind [FINAL_RESULTS.md](../../FINAL_RESULTS.md#cost), on 4 threads of an AMD EPYC 9654 CPU and
on one NVIDIA RTX PRO 6000 GPU. [Cost CSV, with larger batches](cost_per_million.csv) ·
[Price inputs](../../configs/inference_prices.json)

| Model | CPU | GPU |
|---|---:|---:|
| Student FP32 (ONNX Runtime) | $0.0112 | $0.32 |
| Student INT8 (ONNX Runtime) | $0.0181 | $0.61 |
| Student FP32 (PyTorch) | $0.0554 | $0.93 |
| EchoNext-Mini FP32 | $0.12 | $1.08 |
| Student FP16 | $0.26 | $1.80 |
| Teacher FP32 | $7.47 | $2.74 |

![Estimated cost per million ECGs for six models, with CPU and GPU estimates shown separately.](cost_summary.png)

The estimates apply hourly cloud prices to these times, so they assume the rented machine runs as
fast as ours. The Student in ONNX Runtime FP32 is the
cheapest on both devices. At batch 1 the GPU is cheaper only for the Teacher. With full batches the
GPU is cheapest overall, at $0.0021 for the ONNX FP32 Student at batch 256.

## Accuracy against speed and cost

![Validation accuracy, calibration, and worst group accuracy against throughput and cost.](pareto_val.png)

A circled point is one that no other point beats on both axes. [Points CSV](pareto_val_points.csv)

- **ONNX FP32 on the CPU** is circled in all six panels. It replaces INT8, which is slower, costs more,
  and scores lower.
- **ONNX FP32 scores** are those of the PyTorch FP32 Student, because it is the same model, checked
  within 0.001 when exported.
- **INT8 on the GPU** is left out, because INT8 was scored only on the CPU.

## Speedup experiment

We ran the final Student four ways. Each gives the same scores, so only the speed changes.

- **Regular PyTorch:** The starting point.
- **Fused PyTorch:** Folds each normalization step into the convolution before it.
- **`torch.compile`:** Lets PyTorch turn the whole model into one optimized program.
- **ONNX Runtime:** Exports the model to a different engine.

### NVIDIA RTX PRO 6000 GPU

Median ms per batch over 3 sessions of 50 timed calls after 10 warm-up calls, with the lowest and highest in brackets, and the speedup over
regular PyTorch.

| Way of running | 1 ECG | 8 ECGs | 256 ECGs |
|---|---|---|---|
| Regular PyTorch | 1.81 (1.81 to 1.87) | 1.82 (1.81 to 1.88) | 1.94 (1.93 to 1.99) |
| Fused PyTorch | 1.36 (1.35 to 1.38), 1.3 times | 1.34 (1.34 to 1.38), 1.4 times | 1.44 (1.44 to 1.47), 1.3 times |
| `torch.compile` | 0.81 (0.81 to 0.84), 2.2 times | 0.80 (0.80 to 0.83), 2.3 times | **0.94 (0.93 to 0.95), 2.1 times** |
| ONNX Runtime | **0.64 (0.64 to 0.74), 2.8 times** | **0.65 (0.64 to 0.75), 2.8 times** | 1.08 (1.07 to 1.09), 1.8 times |

- **Fastest way:** ONNX Runtime for 1 or 8 ECGs, and `torch.compile` for 256. The session ranges do not
  overlap in any column.
- **Batch size:** Regular PyTorch takes almost the same time for 1 ECG as for 256, so most of its time
  is not the math.
- **Same scores:** The three PyTorch versions agree within 0.000003 in their raw scores when the GPU
  uses full 32-bit math. The timings use PyTorch's default, TF32, which keeps fewer digits.

The table comes from [`speedups/summary.csv`](speedups/summary.csv), and the sessions from
[`speedups/gpu/`](speedups/gpu).

### AMD EPYC 9654 CPU

Median ms per batch over 12 sessions on 4 threads.

| Way of running | 1 ECG | 8 ECGs | 64 ECGs |
|---|---|---|---|
| Regular PyTorch | 1.61 (1.59 to 1.84) | 4.42 (4.37 to 4.47) | 12.94 (12.74 to 13.62) |
| Fused PyTorch | 1.27 (1.26 to 1.50), 1.3 times | 3.95 (3.92 to 4.45), 1.1 times | 12.07 (11.95 to 12.15), 1.1 times |
| `torch.compile` | 1.02 (1.01 to 1.04), 1.6 times | 3.39 (3.35 to 3.82), 1.3 times | 11.74 (11.67 to 12.00), 1.1 times |
| ONNX Runtime | **0.33 (0.32 to 0.39), 4.9 times** | **1.30 (1.30 to 1.31), 3.4 times** | **9.18 (9.13 to 10.84), 1.4 times** |

- **Fastest way:** ONNX Runtime at every batch size. Its slowest session beats the fastest session of
  every other way.
- **Batch size:** The gaps shrink as batches grow, from 4.9 times for 1 ECG to 1.4 times for 64.
- **Warm-up:** Each timing follows 300 warm-up calls. With only 5, ONNX Runtime can run near 0.5 ms for
  its first 30 calls or so before it settles at 0.33 ms.

The sessions are in [`speedups/cpu/`](speedups/cpu).

### Apple M2 laptop CPU

The same four ways on a laptop with 1 thread, with a profile of each, are in the
[chart and write-up](t08/analysis.md). Compare its times only with each other, not with the tables above.

## Reproduce the summaries

```bash
python scripts/cost_per_million.py --sessions results/profiling/timing_sessions.csv
python scripts/plot_pareto.py --overall results/audit/val/overall.csv \
  --groups results/audit/val/groups.csv --cost results/deployment/cost_per_million.csv
python scripts/plot_deployment_summary.py
python scripts/summarize_speedups.py --folders results/deployment/speedups/cpu results/deployment/speedups/gpu
```
