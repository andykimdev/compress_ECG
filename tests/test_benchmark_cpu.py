"""Run scripts/benchmark_cpu.py in smoke-test mode, which needs no checkpoints or data."""

import pandas as pd
import pytest

pytest.importorskip("onnxruntime")


def test_smoke_run_writes_one_row_per_batch_size_and_thread_count(tmp_path, load_script):
    script = load_script("benchmark_cpu")
    output = tmp_path / "bench.csv"

    script.main([
        "--smoke-test", "--batch-sizes", "1", "4", "--threads", "1", "2",
        "--warmup", "0", "--repeats", "2", "--output", str(output),
    ])

    table = pd.read_csv(output)
    assert sorted(zip(table["batch_size"], table["cpu_threads"])) == [(1, 1), (1, 2), (4, 1), (4, 2)]
    expected = table["latency_mean_ms"] / table["batch_size"]
    assert table["latency_ms_per_ecg"].tolist() == pytest.approx(expected.tolist())


def test_a_run_without_any_model_is_refused(tmp_path, load_script):
    script = load_script("benchmark_cpu")

    with pytest.raises(SystemExit):
        script.main(["--output", str(tmp_path / "bench.csv")])
