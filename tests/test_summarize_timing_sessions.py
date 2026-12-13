"""Combine repeated timing sessions."""

import json

import pandas as pd


def test_sessions_give_the_median_and_range_per_setting(tmp_path, load_script):
    script = load_script("summarize_timing_sessions")
    cpu = []
    for index, latency in enumerate((1.0, 3.0, 2.0)):
        path = tmp_path / f"cpu_{index}.csv"
        pd.DataFrame([{"model": "student_fp32", "batch_size": 1, "cpu_threads": 4, "latency_ms_per_ecg": latency}]).to_csv(path, index=False)
        cpu.append(path)
    gpus = []
    for index, (card, latency) in enumerate((("A100", 0.9), ("RTX", 0.5))):
        path = tmp_path / f"gpu_{index}.json"
        path.write_text(json.dumps({"model": "student", "gpu": card,
                                    "rows": [{"precision": "fp32", "batch_size": 1, "ms_per_ecg": latency}]}))
        gpus.append(path)
    output = tmp_path / "summary.csv"

    script.main(["--cpu", *map(str, cpu), "--gpu", *map(str, gpus), "--output", str(output)])

    table = pd.read_csv(output).set_index(["hardware", "model"])
    assert table.loc[("cpu", "student_fp32"), ["sessions", "median_ms_per_ecg", "min_ms_per_ecg", "max_ms_per_ecg"]].tolist() == [3, 2.0, 1.0, 3.0]
    assert table.loc[("A100", "student_fp32"), "median_ms_per_ecg"] == 0.9
    assert table.loc[("RTX", "student_fp32"), "median_ms_per_ecg"] == 0.5
