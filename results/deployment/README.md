# ECG inference costs

Estimated USD to process one million ECGs, **one ECG at a time**. CPU timings use four threads on the lab server. GPU timings use one RTX PRO 6000. A dash marks an unavailable device measurement. [Cost CSV](cost_per_million.csv) · [Lab timing notes](../student/README.md#one-cpu-session-on-synthetic-ecgs)

| Model | CPU | GPU |
|---|---:|---:|
| Student FP32 (ONNX Runtime) | **$0.0177** | — |
| Student INT8 | $0.0195 | — |
| Student FP32 (PyTorch) | $0.0554 | $0.92 |
| EchoNext-Mini FP32 | $0.11 | $1.06 |
| Student FP16 | $0.26 | $1.78 |
| Teacher FP32 | $7.47 | $2.74 |

![Estimated cost per million ECGs for six models, with CPU and GPU estimates shown separately.](cost_summary.png)

The estimates apply hourly cloud prices to the lab's model-processing speeds. Student FP32 in ONNX Runtime was the cheapest in this comparison. Student INT8 was the cheapest among the models with matching Validation audit scores, which are the ones used in the Pareto chart. [Price inputs](../../configs/inference_prices.json) · [Validation trade-offs](pareto_val.png)

The separate Student speedup experiment ran on an Apple M2 **CPU**. Its chart compares how long four ways of running the model took on the same machine. [Student speedup chart and write-up](t08/analysis.md)

## Reproduce the summaries

```bash
python scripts/cost_per_million.py --summary \
  --cpu results/profiling/cpu_benchmark_final.csv results/profiling/cpu_benchmark_teacher.csv \
  --gpu results/baselines/mini_speed_gpu.json results/teacher/final_speed_gpu.json \
        results/student/final_speed_gpu.json \
  --output results/deployment/cost_per_million.csv
python scripts/plot_deployment_summary.py
```

For the full benchmark sweep, run the cost command without `--summary` and set `--output runs/cost_per_million_full.csv`.
