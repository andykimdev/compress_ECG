#!/usr/bin/env python3
"""Convert the final timing sessions, or single timing files, to compute cost per million ECGs."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from compress_ecg.deployments import MODEL_LABELS, deployment_model

DEFAULT_RATES = Path(__file__).resolve().parents[1] / "configs/inference_prices.json"
CONFIG = ["model", "device", "backend", "batch_size", "cpu_threads"]


def cpu_timings(path: Path) -> pd.DataFrame:
    table = pd.read_csv(path)
    columns = set(CONFIG) | {"hardware", "latency_mean_ms", "ecgs_per_second"}
    missing = columns.difference(table.columns)
    if missing:
        raise ValueError(f"CPU benchmark {path} is missing {sorted(missing)}")
    if table.empty or not table["device"].eq("cpu").all() or table["hardware"].nunique(dropna=False) != 1:
        raise ValueError(f"{path} must contain one CPU's measurements")
    if "platform" in table and table["platform"].nunique(dropna=False) != 1:
        raise ValueError(f"{path} contains more than one CPU platform")
    selected = table[[*CONFIG, "hardware", "latency_mean_ms", "ecgs_per_second"]].copy()
    selected["model"] = selected["model"].map(deployment_model)
    selected["latency_ms_per_batch"] = selected.pop("latency_mean_ms")
    return selected.assign(timing_source=str(path))


def gpu_timings(paths: list[Path]) -> pd.DataFrame:
    rows = []
    for path in paths:
        result = json.loads(path.read_text())
        if result.get("split") != "val" or not result.get("gpu") or not result.get("rows"):
            raise ValueError(f"{path} must contain Validation timings and a named GPU")
        if result.get("device", "").split(":")[0] != "cuda":
            raise ValueError(f"{path} must contain CUDA timings")
        for row in result["rows"]:
            rows.append({
                "model": deployment_model(f"{result['model']}_{row['precision']}"),
                "device": "gpu", "backend": "eager", "hardware": result["gpu"],
                "batch_size": row["batch_size"], "cpu_threads": None,
                "latency_ms_per_batch": row["ms_per_batch"],
                "ecgs_per_second": row["ecgs_per_second"], "timing_source": str(path),
            })
    table = pd.DataFrame(rows)
    if table["hardware"].nunique() != 1:
        raise ValueError("GPU benchmark files must name the same GPU")
    return table


def session_timings(path: Path) -> pd.DataFrame:
    """Read the median times on random ECGs, the ones FINAL_RESULTS.md reports."""
    table = pd.read_csv(path)
    table = table.loc[table["inputs"].eq("random")]
    return pd.DataFrame({
        "model": table["model"].map(deployment_model), "device": table["device"],
        "backend": np.where(table["model"].str.endswith("_onnx"), "onnxruntime", "eager"),
        "hardware": table["hardware"], "batch_size": table["batch_size"], "cpu_threads": table["cpu_threads"],
        "latency_ms_per_batch": table["median_ms_per_ecg"] * table["batch_size"],
        "ecgs_per_second": 1000 / table["median_ms_per_ecg"], "timing_source": str(path),
    })


def cost_table(timings: pd.DataFrame, rates: dict) -> pd.DataFrame:
    result = timings.copy()
    for field in ("ecgs_per_second", "latency_ms_per_batch", "batch_size", "cpu_threads"):
        result[field] = pd.to_numeric(result[field], errors="raise")
        values = result[field].dropna() if field == "cpu_threads" else result[field]
        if not (np.isfinite(values) & values.gt(0)).all():
            raise ValueError(f"Expected positive finite {field} measurements")
    if result.loc[result["device"].eq("cpu"), "cpu_threads"].isna().any():
        raise ValueError("CPU measurements must identify the thread count")
    if result.duplicated(CONFIG).any():
        raise ValueError(f"Duplicate timing measurements for {CONFIG}")
    prices = pd.DataFrame.from_dict(rates, orient="index")
    price_fields = ["usd_per_hour", "offering", "source_url", "checked_on"]
    prices = prices.reindex(columns=price_fields)
    result = result.join(prices, on="device", validate="many_to_one")
    result["usd_per_hour"] = pd.to_numeric(result["usd_per_hour"], errors="raise")
    cited = result["source_url"].fillna("").str.startswith(("https://", "http://"))
    if (result[price_fields].isna().any().any() or not cited.all()
            or not (np.isfinite(result["usd_per_hour"]) & result["usd_per_hour"].gt(0)).all()):
        raise ValueError("Provide a positive hourly rate, offering, source URL and date for every device")
    result["latency_ms_per_ecg"] = result["latency_ms_per_batch"] / result["batch_size"]
    result["usd_per_million_ecgs"] = result["usd_per_hour"] * 1_000_000 / (3600 * result["ecgs_per_second"])
    return result.sort_values(CONFIG, ignore_index=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sessions", type=Path, help="Table from summarize_timing_sessions.py")
    parser.add_argument("--cpu", nargs="+", type=Path, help="CPU timing CSVs from benchmark_cpu.py")
    parser.add_argument("--gpu", nargs="+", type=Path, help="One timing JSON per GPU model family")
    parser.add_argument("--rates", type=Path, default=DEFAULT_RATES)
    parser.add_argument("--summary", action="store_true",
                        help="Keep batch 1 with four CPU threads, the audited models, and Student FP32 ONNX")
    parser.add_argument("--output", type=Path, default=Path("results/deployment/cost_per_million.csv"))
    args = parser.parse_args(argv)
    timings = [cpu_timings(path) for path in (args.cpu or [])]
    if args.gpu:
        timings.append(gpu_timings(args.gpu))
    if args.sessions:
        timings.append(session_timings(args.sessions))
    if not timings:
        parser.error("supply --sessions, --cpu, or --gpu")
    table = cost_table(pd.concat(timings, ignore_index=True), json.loads(args.rates.read_text()))
    if args.summary:
        at_four_threads = table["device"].eq("cpu") & table["cpu_threads"].eq(4)
        table = table.loc[table["batch_size"].eq(1) & table["model"].isin(MODEL_LABELS)
                          & (at_four_threads | table["device"].eq("gpu"))]
        if table.empty:
            parser.error("--summary requires batch 1 measurements for the selected models")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)
    print(f"Wrote {len(table)} timing configurations to {args.output}")


if __name__ == "__main__":
    main()
