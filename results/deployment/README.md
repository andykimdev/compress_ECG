# ECG inference costs

Estimated USD to process one million ECGs, **one ECG at a time**. The times are the medians of 3
sessions behind [FINAL_RESULTS.md](../../FINAL_RESULTS.md#cost), on 4 threads of an AMD EPYC 9654 CPU and
on one NVIDIA RTX PRO 6000 GPU. [Cost CSV, with larger batches](cost_per_million.csv) ·
[Price inputs](../../configs/inference_prices.json)

| Model | CPU | GPU |
|---|---:|---:|
| Student FP32 (ONNX Runtime) | $0.0113 | $0.32 |
| Student INT8 (ONNX Runtime) | $0.0183 | $0.61 |
| Student FP32 (PyTorch) | $0.0560 | $0.90 |
| EchoNext-Mini FP32 | $0.12 | $1.08 |
| Student FP16 | $0.26 | $1.76 |
| Teacher FP32 | $7.57 | $2.74 |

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

The separate Student speedup experiment ran on an Apple M2 **CPU**. Its chart compares how long four ways of running the model took on the same machine. [Student speedup chart and write-up](t08/analysis.md)

## Reproduce the summaries

```bash
python scripts/cost_per_million.py --sessions results/profiling/timing_sessions.csv
python scripts/plot_pareto.py --overall results/audit/val/overall.csv \
  --groups results/audit/val/groups.csv --cost results/deployment/cost_per_million.csv
python scripts/plot_deployment_summary.py
```
