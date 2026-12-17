#!/usr/bin/env python3
"""
Combine repeated timing sessions into a median and a range for every model and setting.

Purpose:
- Read CPU benchmark CSVs from scripts/benchmark_cpu.py and GPU JSON files from
  scripts/time_student.py and scripts/time_teacher.py, one file per session.
- Write one row per model, device, hardware, input, batch size, and thread count with the
  median, lowest, and highest ms per ECG across sessions, so sessions on different GPUs or on
  random and real ECGs never mix.

Special Notes:
- Each session counts as its median timed call, on CPU and GPU alike, so one slow call does not
  move a number.
"""

import argparse
import json
from pathlib import Path

import pandas as pd


def cpu_rows(paths: list[Path]) -> pd.DataFrame:
    """Return one row per CPU measurement, tagged with its session file."""
    frames = []
    for path in paths:
        frame = pd.read_csv(path)
        # latency_ms_per_ecg in these files is the mean call, so divide the median call instead.
        ms_per_ecg = frame["latency_p50_ms"] / frame["batch_size"]
        frames.append(frame[["model", "batch_size", "cpu_threads"]].assign(
            ms_per_ecg=ms_per_ecg, device="cpu", hardware="cpu", inputs="random", session=path.name,
        ))
    return pd.concat(frames, ignore_index=True)


def gpu_rows(paths: list[Path]) -> pd.DataFrame:
    """Return one row per GPU measurement, tagged with its session file."""
    rows = []
    for path in paths:
        result = json.loads(path.read_text())
        # Files from before the inputs setting name the split their ECGs came from.
        inputs = result["inputs"] if "inputs" in result else result["split"]
        for row in result["rows"]:
            # ms_per_ecg in these files has 4 decimals, too few for a batch of 256.
            rows.append({"model": f"{result['model']}_{row['precision']}", "batch_size": row["batch_size"],
                         "cpu_threads": None, "ms_per_ecg": row["ms_per_batch"] / row["batch_size"], "device": "gpu",
                         "hardware": result.get("gpu"), "inputs": inputs, "session": path.name})
    return pd.DataFrame(rows)


def summarize(rows: pd.DataFrame) -> pd.DataFrame:
    """Return the median, lowest, and highest ms per ECG per model and setting."""
    keys = ["device", "hardware", "inputs", "model", "batch_size", "cpu_threads"]
    grouped = rows.groupby(keys, dropna=False)["ms_per_ecg"]
    table = grouped.agg(sessions="count", median_ms_per_ecg="median", min_ms_per_ecg="min", max_ms_per_ecg="max")
    return table.reset_index()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", type=Path, nargs="*", default=[], help="CPU benchmark CSVs, one per session")
    parser.add_argument("--gpu", type=Path, nargs="*", default=[], help="GPU timing JSON files, one per session")
    parser.add_argument("--output", type=Path, default=Path("results/profiling/timing_sessions.csv"))
    args = parser.parse_args(argv)
    if not args.cpu and not args.gpu:
        parser.error("Give at least one --cpu or --gpu file")
    parts = ([cpu_rows(args.cpu)] if args.cpu else []) + ([gpu_rows(args.gpu)] if args.gpu else [])
    table = summarize(pd.concat(parts, ignore_index=True))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # A batch of 256 takes a few microseconds per ECG, so 4 decimals would round it by over 1 percent.
    table.round(6).to_csv(args.output, index=False)
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
