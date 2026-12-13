#!/usr/bin/env python3
"""
Write the size of each model's weights, the Weight size column of FINAL_RESULTS.md.

Purpose:
- Count the bytes of the weights at their stored precision, the same way for every model.

Special Notes:
- File sizes are not used, because saved checkpoints also hold settings and other extras.
- ONNX files are counted by their initializers, the constant tensors that hold the weights.
- Install first: pip install -e .
"""

import argparse
import csv
from collections.abc import Iterable
from pathlib import Path

import torch
from torch import nn

from compress_ecg.baseline import DEFAULT_MINI_DIR, load_mini
from compress_ecg.student import load_student


def tensor_bytes(tensors: Iterable[torch.Tensor]) -> int:
    """Return the total bytes the values of these tensors take."""
    return sum(tensor.numel() * tensor.element_size() for tensor in tensors)


def model_bytes(model: nn.Module) -> int:
    """Return the bytes of a model's parameters and buffers."""
    return tensor_bytes([*model.parameters(), *model.buffers()])


def onnx_bytes(path: Path) -> int:
    """Return the bytes of the weights stored in an ONNX file."""
    import onnx
    from onnx import numpy_helper

    return sum(numpy_helper.to_array(tensor).nbytes for tensor in onnx.load(str(path)).graph.initializer)


def main(argv: list[str] | None = None) -> None:
    """
    Measure every model and write one CSV row for each.

    Args:
        argv: Command line arguments without the program name. None reads them from sys.argv.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher-checkpoint", required=True, help="best.pt of the Teacher")
    parser.add_argument("--student-checkpoint", required=True, help="best_student.pt of one final Student seed")
    parser.add_argument("--quantized-dir", type=Path, required=True,
                        help="Folder with student_fp32.onnx and student_int8.onnx for that seed")
    parser.add_argument("--mini-dir", type=Path, default=DEFAULT_MINI_DIR)
    parser.add_argument("--output", type=Path, default=Path("results/profiling/weight_bytes.csv"))
    args = parser.parse_args(argv)

    teacher = torch.load(args.teacher_checkpoint, map_location="cpu", weights_only=True)["state_dict"]
    student = load_student(args.student_checkpoint, mini_dir=args.mini_dir)
    fp32_onnx, int8_onnx = (args.quantized_dir / f"student_{name}.onnx" for name in ("fp32", "int8"))
    rows = [
        ("teacher_fp32", tensor_bytes(teacher.values()),
         f"sum of tensor bytes in the state_dict of {args.teacher_checkpoint}"),
        ("mini_fp32", model_bytes(load_mini(args.mini_dir)),
         "sum of parameter and buffer bytes of baseline.load_mini()"),
        ("student_fp32", model_bytes(student),
         f"sum of parameter and buffer bytes of {args.student_checkpoint}"),
        # half() changes the model in place, so this row must follow the FP32 one.
        ("student_fp16", model_bytes(student.half()), "the same Student after .half()"),
        ("student_fp32_onnx", onnx_bytes(fp32_onnx), f"sum of initializer bytes in {fp32_onnx}"),
        ("student_int8_onnx", onnx_bytes(int8_onnx), f"sum of initializer bytes in {int8_onnx}"),
    ]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("model", "weight_bytes", "how_measured"))
        writer.writerows(rows)
    print(args.output.read_text(), end="")


if __name__ == "__main__":
    main()
