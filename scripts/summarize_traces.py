#!/usr/bin/env python3
"""
Summarize profiler traces of one forward pass into one row per trace.

Purpose:
- Read the traces scripts/run_profile.py saves with --trace-dir, gzipped or not.
- Write each forward pass's length, the time the GPU was busy, and the number of GPU kernels.

Special Notes:
- Profiling slows the CPU side, so use these rows for shares and counts, not as speed numbers.
- Traces of random ECGs hold no patient data and are safe to commit.
"""

import argparse
import gzip
import json
from pathlib import Path

import pandas as pd

WORK = ("cpu_op", "cuda_runtime", "kernel", "gpu_memcpy", "gpu_memset")
GPU_WORK = ("kernel", "gpu_memcpy", "gpu_memset")


def busy_microseconds(intervals: list[tuple[float, float]]) -> float:
    """
    Return the time covered by at least one interval.

    Args:
        intervals: Start and end of each piece of work, in microseconds, in any order.

    Returns:
        The covered time, counting overlapping work once.
    """
    total, covered_until = 0.0, float("-inf")
    for start, end in sorted(intervals):
        total += max(0.0, end - max(start, covered_until))
        covered_until = max(covered_until, end)
    return total


def summarize_trace(path: Path) -> dict:
    """
    Summarize one trace file.

    Args:
        path: A Chrome trace in JSON, gzipped when the name ends in .gz.

    Returns:
        The trace's name, span_ms from the first to the last piece of work, gpu_busy_ms,
        gpu_busy_percent of the span, and gpu_kernels. GPU values are None for a CPU trace.
    """
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt") as file:
        events = [event for event in json.load(file)["traceEvents"] if event.get("cat") in WORK and "dur" in event]
    span = max(event["ts"] + event["dur"] for event in events) - min(event["ts"] for event in events)
    gpu = [(event["ts"], event["ts"] + event["dur"]) for event in events if event["cat"] in GPU_WORK]
    busy = busy_microseconds(gpu)
    return {
        "trace": path.name.removesuffix(".gz").removesuffix(".json"), "span_ms": round(span / 1000, 3),
        "gpu_busy_ms": round(busy / 1000, 3) if gpu else None,
        "gpu_busy_percent": round(100 * busy / span, 1) if gpu else None,
        "gpu_kernels": sum(event["cat"] == "kernel" for event in events) if gpu else None,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=Path, nargs="+", required=True, help="Trace files to summarize")
    parser.add_argument("--output", type=Path, default=Path("results/profiling/traces/summary.csv"))
    args = parser.parse_args(argv)
    table = pd.DataFrame([summarize_trace(path) for path in args.traces])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
