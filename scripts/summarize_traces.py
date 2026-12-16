#!/usr/bin/env python3
"""
Summarize profiler traces of one forward pass into two small tables.

Purpose:
- Read the traces scripts/run_profile.py saves with --trace-dir, gzipped or not.
- Write summary.csv: each forward pass's length, GPU busy time, and number of GPU kernels.
- Write operators.csv: the operators that took the most time on each device.

Special Notes:
- Profiling slows the CPU side, so use these rows for shares and counts, not as speed numbers.
- GPU kernels can run side by side, so an operator's percent is of their summed time.
- Traces of random ECGs hold no patient data and are safe to commit.
"""

import argparse
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

WORK = ("cpu_op", "cuda_runtime", "kernel", "gpu_memcpy", "gpu_memset")
GPU_WORK = ("kernel", "gpu_memcpy", "gpu_memset")
TOP_OPERATORS = 8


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


def self_microseconds(events: list[dict]) -> Counter:
    """
    Return the time each operator spent outside the operators it called.

    Args:
        events: Timed trace events, each with a thread in tid.

    Returns:
        Operator name to its total self time in microseconds.
    """
    by_thread = defaultdict(list)
    for event in events:
        by_thread[event.get("tid")].append(event)
    totals: Counter = Counter()
    for thread in by_thread.values():
        open_events: list[dict] = []
        for event in sorted(thread, key=lambda item: (item["ts"], -item["dur"])):
            while open_events and event["ts"] >= open_events[-1]["ts"] + open_events[-1]["dur"]:
                open_events.pop()
            if open_events:
                totals[open_events[-1]["name"]] -= event["dur"]
            totals[event["name"]] += event["dur"]
            open_events.append(event)
    return totals


def short_name(name: str) -> str:
    """Return a GPU kernel's name without its return type, template arguments, and parameters."""
    return name.removeprefix("void ").replace("(anonymous namespace)::", "").split("<")[0].split("(")[0]


def load_events(path: Path) -> list[dict]:
    """Return the timed CPU and GPU work in a Chrome trace, gzipped when the name ends in .gz."""
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt") as file:
        events = [event for event in json.load(file)["traceEvents"] if event.get("cat") in WORK and "dur" in event]
    return [{**event, "name": short_name(event["name"])} if event["cat"] == "kernel" else event for event in events]


def summarize_trace(name: str, events: list[dict]) -> dict:
    """
    Summarize one trace.

    Args:
        name: Name of the trace.
        events: Its timed work, from load_events.

    Returns:
        The trace's name, span_ms from the first to the last piece of work, gpu_busy_ms,
        gpu_busy_percent of the span, and gpu_kernels. GPU values are None for a CPU trace.
    """
    span = max(event["ts"] + event["dur"] for event in events) - min(event["ts"] for event in events)
    gpu = [(event["ts"], event["ts"] + event["dur"]) for event in events if event["cat"] in GPU_WORK]
    busy = busy_microseconds(gpu)
    return {
        "trace": name, "span_ms": round(span / 1000, 3),
        "gpu_busy_ms": round(busy / 1000, 3) if gpu else None,
        "gpu_busy_percent": round(100 * busy / span, 1) if gpu else None,
        "gpu_kernels": sum(event["cat"] == "kernel" for event in events) if gpu else None,
    }


def top_operators(name: str, events: list[dict]) -> list[dict]:
    """Return one row per device and operator, for the operators with the most self time."""
    rows = []
    for device, categories in (("cpu", ("cpu_op",)), ("gpu", ("kernel",))):
        chosen = [event for event in events if event["cat"] in categories]
        times, calls = self_microseconds(chosen), Counter(event["name"] for event in chosen)
        total = sum(times.values())
        for operator, time in sorted(times.items(), key=lambda item: (-item[1], item[0]))[:TOP_OPERATORS]:
            rows.append({"trace": name, "device": device, "operator": operator, "calls": calls[operator],
                         "self_ms": round(time / 1000, 3), "percent": round(100 * time / total, 1)})
    return rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=Path, nargs="+", required=True, help="Trace files to summarize")
    parser.add_argument("--output-dir", type=Path, default=Path("results/profiling/traces"))
    args = parser.parse_args(argv)
    summary, operators = [], []
    for path in args.traces:
        name, events = path.name.removesuffix(".gz").removesuffix(".json"), load_events(path)
        summary.append(summarize_trace(name, events))
        operators.extend(top_operators(name, events))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("summary", summary), ("operators", operators)):
        table = pd.DataFrame(rows)
        table.to_csv(args.output_dir / f"{name}.csv", index=False)
        print(table.to_string(index=False))


if __name__ == "__main__":
    main()
