"""Run scripts/time_onnx.py on a tiny ONNX model in place of the exported Student."""

import json

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")


@pytest.fixture
def tiny_onnx(tmp_path):
    """An ONNX file in the Student's call format whose logits are the 7 numbers times a matrix."""
    weights = np.arange(84, dtype=np.float32).reshape(7, 12)
    inputs = [onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, shape)
              for name, shape in (("waveform", ["batch", 12, 2500]), ("tabular", ["batch", 7]))]
    output = onnx.helper.make_tensor_value_info("logits", onnx.TensorProto.FLOAT, ["batch", 12])
    graph = onnx.helper.make_graph(
        [onnx.helper.make_node("MatMul", ["tabular", "weights"], ["logits"])], "tiny", inputs, [output],
        [onnx.numpy_helper.from_array(weights, "weights")],
    )
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 17)], ir_version=8)
    path = tmp_path / "tiny.onnx"
    onnx.save(model, path)
    return path


def test_both_formats_are_timed_under_the_cpu_benchmark_names(tiny_onnx, tmp_path, load_script):
    output = tmp_path / "speed.json"

    load_script("time_onnx").main([
        "--fp32-onnx", str(tiny_onnx), "--int8-onnx", str(tiny_onnx), "--device", "cpu",
        "--batch-sizes", "1", "2", "--warmup", "0", "--repeats", "1", "--output", str(output),
    ])

    result = json.loads(output.read_text())
    assert (result["model"], result["inputs"], result["gpu"]) == ("student", "random", None)
    assert [(row["precision"], row["batch_size"]) for row in result["rows"]] == [
        ("fp32_onnx", 1), ("fp32_onnx", 2), ("int8_onnx", 1), ("int8_onnx", 2),
    ]
    assert result["files"]["fp32_onnx"]["nodes"] == {"CPUExecutionProvider": {"MatMul": 1}}
    assert result["files"]["fp32_onnx"]["max_logit_difference_from_cpu"] == 0.0


def test_a_missing_gpu_runtime_stops_instead_of_timing_the_cpu(tiny_onnx, tmp_path, load_script, monkeypatch):
    script = load_script("time_onnx")
    monkeypatch.setattr(script.ort, "get_available_providers", lambda: ["CPUExecutionProvider"])
    output = tmp_path / "speed.json"

    with pytest.raises(RuntimeError, match="CUDAExecutionProvider"):
        script.main(["--fp32-onnx", str(tiny_onnx), "--device", "cuda", "--output", str(output)])

    assert not output.exists()


def test_nodes_are_counted_by_the_device_that_ran_them(load_script):
    def kernel(provider, operator):
        return {"cat": "Node", "name": "n_kernel_time", "args": {"provider": provider, "op_name": operator}}

    events = [
        kernel("CUDAExecutionProvider", "Conv"), kernel("CUDAExecutionProvider", "Conv"),
        kernel("CPUExecutionProvider", "Gather"), {"cat": "Session", "name": "model_run", "args": {}},
    ]

    assert load_script("time_onnx").nodes_by_provider(events) == {
        "CPUExecutionProvider": {"Gather": 1}, "CUDAExecutionProvider": {"Conv": 2},
    }


def test_no_onnx_file_is_an_error(load_script):
    with pytest.raises(SystemExit):
        load_script("time_onnx").main(["--device", "cpu"])
