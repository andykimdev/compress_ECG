"""Run scripts/weight_bytes.py on tiny stand-in models with known sizes."""

import pytest
import torch
from torch import nn


class TinyModel(nn.Module):
    """Stand-in with 14 parameters and a 3 value buffer."""

    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(6, 2)
        self.register_buffer("scale", torch.ones(3))


def write_onnx(path, values: int):
    """Save an ONNX file whose only weights are `values` 8-bit numbers."""
    import onnx
    from onnx import TensorProto, helper

    weights = helper.make_tensor("w", TensorProto.INT8, [values], [0] * values)
    graph = helper.make_graph([], "g", [], [], initializer=[weights])
    onnx.save(helper.make_model(graph), str(path))


def test_each_model_gets_the_bytes_of_its_weights_at_stored_precision(tmp_path, load_script):
    pytest.importorskip("onnx")
    script = load_script("weight_bytes")
    script.load_mini = lambda mini_dir: TinyModel()
    script.load_student = lambda path, mini_dir: TinyModel()
    teacher = tmp_path / "teacher.pt"
    torch.save({"state_dict": {"a": torch.zeros(5), "b": torch.zeros(2, 2)}, "epoch": 1}, teacher)
    write_onnx(tmp_path / "student_fp32.onnx", 7)
    write_onnx(tmp_path / "student_int8.onnx", 4)
    output = tmp_path / "weight_bytes.csv"

    script.main([
        "--teacher-checkpoint", str(teacher), "--student-checkpoint", "student.pt",
        "--quantized-dir", str(tmp_path), "--output", str(output),
    ])

    rows = [line.split(",")[:2] for line in output.read_text().splitlines()]
    assert rows == [
        ["model", "weight_bytes"],
        ["teacher_fp32", "36"],
        ["mini_fp32", "68"],
        ["student_fp32", "68"],
        ["student_fp16", "34"],
        ["student_fp32_onnx", "7"],
        ["student_int8_onnx", "4"],
    ]
