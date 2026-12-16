"""Summarize saved profiler traces of single forward passes."""

import gzip
import json

import pandas as pd

CPU, CALL, KERNEL, COPY = "cpu_op", "cuda_runtime", "kernel", "gpu_memcpy"


def write_trace(path, *events):
    """Save a gzipped trace from (category, name, start, duration) entries, in microseconds."""
    entries = [{"ph": "X", "cat": cat, "name": name, "ts": start, "dur": length}
               for cat, name, start, length in events]
    with gzip.open(path, "wt") as file:
        json.dump({"traceEvents": entries + [{"ph": "M", "name": "process_name"}]}, file)


def summarize(tmp_path, load_script):
    output = tmp_path / "summary.csv"
    load_script("summarize_traces").main(["--traces", str(tmp_path / "student_eager_batch1.json.gz"),
                                          "--output", str(output)])
    return pd.read_csv(output).iloc[0]


def test_gpu_time_is_a_share_of_the_whole_forward_pass(tmp_path, load_script):
    write_trace(tmp_path / "student_eager_batch1.json.gz",
                (CPU, "aten::conv1d", 1000, 400), (CALL, "cudaLaunchKernel", 1100, 10),
                (KERNEL, "conv", 1200, 100), (KERNEL, "norm", 1700, 300))

    row = summarize(tmp_path, load_script)

    assert row[["trace", "span_ms", "gpu_busy_ms", "gpu_busy_percent", "gpu_kernels"]].tolist() == [
        "student_eager_batch1", 1.0, 0.4, 40.0, 2,
    ]


def test_overlapping_gpu_work_is_counted_once(tmp_path, load_script):
    write_trace(tmp_path / "student_eager_batch1.json.gz",
                (CPU, "aten::conv1d", 0, 1000), (KERNEL, "conv", 100, 200), (COPY, "copy", 200, 200))

    assert summarize(tmp_path, load_script)["gpu_busy_ms"] == 0.3


def test_a_cpu_trace_has_no_gpu_numbers(tmp_path, load_script):
    write_trace(tmp_path / "student_eager_batch1.json.gz", (CPU, "aten::conv1d", 0, 500))

    row = summarize(tmp_path, load_script)

    assert row["span_ms"] == 0.5
    assert row[["gpu_busy_ms", "gpu_busy_percent", "gpu_kernels"]].isna().all()
