# T08 · Student inference speedups

ONNX Runtime FP32 was fastest at batch 1 and batch 64. TorchInductor was fastest at batch 8. The large batch-64 gap came mainly from how PyTorch ran convolutions on this Mac. When we disabled that convolution implementation in a follow-up check, normal PyTorch ran at about the same speed as ONNX Runtime.

![Average time for each runtime at 1, 8, and 64 ECGs on the Apple M2 CPU.](speed_summary.png)

## Warmed inference timings

Each cell shows **mean / p95 milliseconds per batch**. P95 is the time that about 95% of the measured runs finished within. Speedups compare mean time with eager PyTorch, the baseline at the same batch size. [Full timing CSV](comparison.csv)

| ECGs per batch | Eager PyTorch | `torch.compile` | Conv1d–BatchNorm fusion | ONNX Runtime FP32 |
|---:|---:|---:|---:|---:|
| 1 | 1.219 / 1.303 | 0.811 / 0.980 · 1.50× | 1.015 / 1.067 · 1.20× | **0.615 / 0.650 · 1.98×** |
| 8 | 4.773 / 5.049 | **4.391 / 4.622 · 1.09×** | 4.756 / 5.199 · 1.00× | 4.668 / 4.964 · 1.02× |
| 64 | 407.636 / 524.486 | 385.050 / 428.750 · 1.06× | 388.820 / 422.493 · 1.05× | **39.366 / 47.146 · 10.36×** |

## What changed in the profiles

Perfetto Trace Processor v59.1 parsed all 12 traces. Each trace contains five warmed forwards. The profiler adds work of its own, so the table above uses the separate, uninstrumented timing loop. This mattered at batch 8, where the ONNX trace averaged 18.16 ms per forward and the timing loop averaged 4.67 ms. We used that trace to identify operations and their order. [Perfetto CLI reference](https://perfetto.dev/docs/reference/trace-processor-cli)

- **Compilation grouped work together.** Each forward contained one `Torch-Compiled Region` with a compiled graph inside it. At batch 1, Perfetto counted 5,415 PyTorch operation slices across the five eager forwards and 2,750 after compilation. Separate BatchNorm and ReLU calls also disappeared from the trace. The compiled region still invoked the same 180 convolutions across those forwards. Grouping the work reduced the overhead around convolution, which mattered most at batch 1. [Eager batch 1](operators/student_eager_batch1.txt) · [Compiled batch 1](operators/student_compile_batch1.txt)
- **Explicit fusion removed a separate pass through the data.** The 36 BatchNorm layers each apply a fixed scale and offset at inference. Folding those numbers into the preceding convolution produces the same result in one step. Perfetto showed 180 standalone BatchNorm calls before folding and zero afterward across five forwards. The convolution count stayed at 180. This helped at batch 1. At batch 8 the mean barely moved and p95 rose from 5.05 to 5.20 ms. [Eager batch 8](operators/student_eager_batch8.txt) · [Fused batch 1](operators/student_fused_batch1.txt) · [Fused batch 8](operators/student_fused_batch8.txt)
- **ONNX Runtime used a different convolution implementation.** Its trace showed 17 `FusedConv` nodes and 19 ordinary `Conv` nodes per forward. At batch 64, eager PyTorch spent about 1.91 of 1.95 seconds of the five traced forwards inside the NNPACK convolution implementation. The compiled and explicitly fused runs still called NNPACK 180 times across their five forwards. ONNX Runtime averaged 37.47 ms per traced forward at that batch size. A follow-up check isolated NNPACK's role in the gap. [ONNX batch 1](operators/student_onnx_batch1.txt) · [Eager batch 64](operators/student_eager_batch64.txt) · [Compiled batch 64](operators/student_compile_batch64.txt) · [Fused batch 64](operators/student_fused_batch64.txt) · [ONNX batch 64](operators/student_onnx_batch64.txt)

## Checking the large batch-64 gap

We timed eager PyTorch again with the same checkpoint, input, batch size, and thread setting. We alternated NNPACK **on, off, off, on**, with five warmups and 12 timed forwards per round. Mean times were **390.64, 41.62, 38.91, and 386.16 ms**. A three-forward profile confirmed 108 NNPACK convolution calls with the flag on and 108 calls to PyTorch's alternative convolution with the flag off. The 39–42 ms eager result with NNPACK off is close to ONNX Runtime's 39.37 ms in the main run. The 10.36× result therefore describes the gap against the default eager path on this Apple M2 and PyTorch build. [PyTorch NNPACK setting](https://docs.pytorch.org/docs/2.15/backends.html#torch.backends.nnpack.flags)

## Run details

The final label-weight-0.25 Student from seed 42 ran in FP32 on a MacBook Air with an Apple M2, 8 GB RAM, and macOS 26.7.3. The environment used Python 3.12.7, PyTorch 2.15.0, Apple Clang 21.0.0, and ONNX Runtime 1.31.1 with its CPU provider. Each setting used one CPU thread, a fixed synthetic input, 10 warmup calls, and 50 timed forwards. All 12 rows passed the eager output check. The largest absolute raw-score difference across the three speedups was `3.22e-6`.

The checkpoint SHA-256 is `1790715041db5a7bc30941207a57237584725c9961e4664a5cde65e6be5c48a3`, which matches the checkpoint used in the final GPU benchmark. The downloaded checkpoint and raw trace JSONs are in the local ignored `checkpoints/` and `runs/` folders. [Final GPU benchmark](../../student/final_speed_gpu.json)

```bash
CC=clang CXX=clang++ python scripts/run_profile.py \
  --student-only --student checkpoints/student/t08/best_student.pt \
  --device cpu --threads 1 --backends eager compile fused onnx \
  --compile-backend inductor --batch-sizes 1 8 64 \
  --warmup 10 --repeats 50 --profile-steps 5 \
  --output runs/t08-final/comparison.csv \
  --table-dir runs/t08-final/operators --trace-dir runs/t08-final/traces
```

The Perfetto query below counts the forwards and selected operators. `total_ms` is inclusive, so nested rows overlap. Compare the enclosing `ecg_forward` or `model_run` for total forward time.

```sql
SELECT name, COUNT(*) AS calls, ROUND(SUM(dur) / 1000000.0, 3) AS total_ms
FROM slice
WHERE dur >= 0 AND (
  name IN ('ecg_forward', 'model_run', 'aten::batch_norm', 'aten::relu_',
           'aten::_nnpack_spatial_convolution', 'aten::_slow_conv2d_forward')
  OR name GLOB 'Torch-Compiled Region*'
)
GROUP BY name;
```

ONNX Runtime records the operator type as `args.op_name`, even when a fused node's name still contains `Conv`.

```sql
SELECT EXTRACT_ARG(arg_set_id, 'args.op_name') AS operator,
       COUNT(*) AS calls, ROUND(SUM(dur) / 1000000.0, 3) AS total_ms
FROM slice
WHERE dur >= 0 AND name GLOB '*_kernel_time'
GROUP BY operator
ORDER BY total_ms DESC;
```
