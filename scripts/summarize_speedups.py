#!/usr/bin/env python3
"""
Combine repeated sessions of the Student's speedup test into one table.

Purpose:
- Read one folder per device, named after it, with session CSVs from scripts/run_profile.py
  and, on a GPU, ONNX Runtime JSON files from scripts/time_onnx.py.
- Write the median, lowest, and highest ms per batch of each way of running the Student.

Special Notes:
- Each session counts as its median timed call, as in scripts/summarize_timing_sessions.py.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

ORDER = ("eager", "fused", "compile", "onnx")


def session_rows(folder: Path) -> pd.DataFrame:
    """Return the median call of every session, batch size, and way of running in one folder."""
    frames = [pd.read_csv(path)[["batch_size", "backend", "latency_p50_ms"]].rename(columns={"latency_p50_ms": "ms"})
              for path in sorted(folder.glob("*.csv"))]
    for path in sorted(folder.glob("onnx_*.json")):
        rows = json.loads(path.read_text())["rows"]
        frames.append(pd.DataFrame([{"batch_size": row["batch_size"], "backend": "onnx", "ms": row["ms_per_batch"]}
                                    for row in rows]))
    return pd.concat(frames, ignore_index=True).assign(device=folder.name)


def summarize(rows: pd.DataFrame) -> pd.DataFrame:
    """
    Summarize sessions and compare each way of running with regular PyTorch.

    Args:
        rows: Columns device, batch_size, backend, and ms, one row per session.

    Returns:
        One row per device, batch size, and way of running, with its speedup over eager medians.
    """
    rows = rows.assign(backend=pd.Categorical(rows["backend"], ORDER, ordered=True))
    table = rows.groupby(["device", "batch_size", "backend"], observed=True)["ms"].agg(
        sessions="count", median_ms_per_batch="median", min_ms_per_batch="min", max_ms_per_batch="max",
    ).reset_index()
    eager = table.loc[table["backend"].eq("eager")].set_index(["device", "batch_size"])["median_ms_per_batch"]
    keys = pd.MultiIndex.from_frame(table[["device", "batch_size"]])
    return table.assign(speedup_vs_eager=(eager.reindex(keys).to_numpy() / table["median_ms_per_batch"]).round(2))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folders", type=Path, nargs="+", required=True, help="One folder of sessions per device")
    parser.add_argument("--output", type=Path, default=Path("results/deployment/speedups/summary.csv"))
    args = parser.parse_args(argv)
    table = summarize(pd.concat([session_rows(folder) for folder in args.folders], ignore_index=True)).round(4)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
