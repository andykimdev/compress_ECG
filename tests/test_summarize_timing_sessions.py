"""Combine repeated timing sessions."""

import json

import pandas as pd


def test_sessions_give_the_median_and_range_per_setting(tmp_path, load_script):
    script = load_script("summarize_timing_sessions")
    cpu = []
    for index, latency in enumerate((1.0, 3.0, 2.0)):
        path = tmp_path / f"cpu_{index}.csv"
        pd.DataFrame([{"model": "student_fp32", "batch_size": 1, "cpu_threads": 4, "latency_p50_ms": latency}]).to_csv(path, index=False)
        cpu.append(path)
    gpus = []
    for index, (card, latency) in enumerate((("A100", 0.9), ("RTX", 0.5))):
        path = tmp_path / f"gpu_{index}.json"
        path.write_text(json.dumps({"model": "student", "gpu": card, "inputs": "random",
                                    "rows": [{"precision": "fp32", "batch_size": 1, "ms_per_batch": latency}]}))
        gpus.append(path)
    output = tmp_path / "summary.csv"

    script.main(["--cpu", *map(str, cpu), "--gpu", *map(str, gpus), "--output", str(output)])

    table = pd.read_csv(output).set_index(["hardware", "model"])
    assert table.loc[("cpu", "student_fp32"), ["sessions", "median_ms_per_ecg", "min_ms_per_ecg", "max_ms_per_ecg"]].tolist() == [3, 2.0, 1.0, 3.0]
    assert table.loc[("A100", "student_fp32"), "median_ms_per_ecg"] == 0.9
    assert table.loc[("RTX", "student_fp32"), "median_ms_per_ecg"] == 0.5


def test_a_cpu_session_uses_the_median_call_divided_by_the_batch(tmp_path, load_script):
    script = load_script("summarize_timing_sessions")
    path = tmp_path / "cpu.csv"
    pd.DataFrame([{"model": "mini_fp32", "batch_size": 8, "cpu_threads": 4, "latency_mean_ms": 80.0,
                   "latency_p50_ms": 24.0, "latency_ms_per_ecg": 10.0}]).to_csv(path, index=False)
    output = tmp_path / "summary.csv"

    script.main(["--cpu", str(path), "--output", str(output)])

    assert pd.read_csv(output)["median_ms_per_ecg"].tolist() == [3.0]


def test_sessions_on_random_and_validation_ecgs_stay_apart(tmp_path, load_script):
    script = load_script("summarize_timing_sessions")
    # Older files name their input under split.
    for name, source, latency in (("new", {"inputs": "random"}, 1.0), ("old", {"split": "val"}, 2.0)):
        (tmp_path / f"{name}.json").write_text(json.dumps({
            "model": "student", "gpu": "RTX", **source,
            "rows": [{"precision": "fp32", "batch_size": 1, "ms_per_batch": latency}],
        }))
    output = tmp_path / "summary.csv"

    script.main(["--gpu", str(tmp_path / "new.json"), str(tmp_path / "old.json"), "--output", str(output)])

    table = pd.read_csv(output)
    assert list(zip(table["inputs"], table["median_ms_per_ecg"])) == [("random", 1.0), ("val", 2.0)]


def test_a_gpu_session_divides_the_batch_time_without_losing_digits(tmp_path, load_script):
    script = load_script("summarize_timing_sessions")
    path = tmp_path / "gpu.json"
    path.write_text(json.dumps({"model": "student", "gpu": "RTX", "inputs": "random", "rows": [
        {"precision": "fp32_onnx", "batch_size": 256, "ms_per_batch": 1.088, "ms_per_ecg": 0.0042},
    ]}))
    output = tmp_path / "summary.csv"

    script.main(["--gpu", str(path), "--output", str(output)])

    assert pd.read_csv(output)["median_ms_per_ecg"].tolist() == [0.00425]
