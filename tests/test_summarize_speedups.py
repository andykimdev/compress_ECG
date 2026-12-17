"""Combine repeated sessions of the speedup test."""

import json

import pandas as pd


def test_each_way_of_running_gets_its_median_range_and_speedup(tmp_path, load_script):
    folder = tmp_path / "gpu"
    folder.mkdir()
    for index, (eager, compiled, onnx) in enumerate(((4.0, 2.0, 1.0), (6.0, 3.0, 1.5), (5.0, 2.5, 0.5)), start=1):
        pd.DataFrame({"backend": ["eager", "compile"], "batch_size": [8, 8], "latency_p50_ms": [eager, compiled]},
                     ).to_csv(folder / f"pytorch_s{index}.csv", index=False)
        (folder / f"onnx_s{index}.json").write_text(json.dumps({"rows": [{"batch_size": 8, "ms_per_batch": onnx}]}))
    output = tmp_path / "summary.csv"

    load_script("summarize_speedups").main(["--folders", str(folder), "--output", str(output)])

    assert pd.read_csv(output).values.tolist() == [
        ["gpu", 8, "eager", 3, 5.0, 4.0, 6.0, 1.0],
        ["gpu", 8, "compile", 3, 2.5, 2.0, 3.0, 2.0],
        ["gpu", 8, "onnx", 3, 1.0, 0.5, 1.5, 5.0],
    ]
