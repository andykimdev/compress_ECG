#!/usr/bin/env python3
"""Benchmark ECG inference speed, memory, and model size on CPU."""

import argparse
import platform
from time import perf_counter

import numpy as np
import onnxruntime as ort
import copy
from pathlib import Path

import pandas as pd
import torch
from torch import nn

from compress_ecg.baseline import DEFAULT_MINI_DIR, load_mini
from compress_ecg.profiling import profile_models, synthetic_inputs, _measure_memory
from compress_ecg.quantize import to_fp16
from compress_ecg.student import load_student
from compress_ecg.teacher import DEFAULT_PRETRAINED, build_teacher, load_frozen_teacher


class SmokeECG(nn.Module):
    """Tiny test model, not used for final benchmark results."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(12, 12, kernel_size=3, padding=1)
        self.tabular = nn.Linear(7, 12)

    def forward(self, waveform, tabular):
        return self.conv(waveform).mean(dim=-1) + self.tabular(tabular)


def load_models(args):
    if args.smoke_test:
        return {"smoke_test": SmokeECG()}

    models = {}

    if args.include_mini:
        models["mini_fp32"] = load_mini(args.mini_dir)

    if args.student:
        student = load_student(args.student, mini_dir=args.mini_dir)
        models["student_fp32"] = student

        if args.include_fp16:
            models["student_fp16"] = to_fp16(copy.deepcopy(student))

    if args.teacher_checkpoint:
        models["teacher_fp32"] = load_frozen_teacher(
            args.teacher_checkpoint,
            pretrained_path=args.pretrained,
            device="cpu",
        )

    if args.public_teacher:
        # Speed does not depend on the weight values, so the public ones stand in for the private Teacher.
        models["teacher_public_weights"] = build_teacher(args.pretrained, use_tabular=True)

    if not models:
        raise ValueError(
            "Specify --student, --teacher-checkpoint, "
            "--public-teacher, --include-mini, or --smoke-test."
        )

    return models



def profile_onnx_model(path, name, batch_sizes, threads, warmup, repeats):
    """Benchmark one existing ONNX model with explicitly pinned CPU threads."""
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

    session = ort.InferenceSession(
        str(path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )

    rows = []

    for batch_size in batch_sizes:
        waveform, tabular = synthetic_inputs(batch_size)
        inputs = {
            "waveform": waveform.numpy(),
            "tabular": tabular.numpy(),
        }

        def forward():
            return session.run(["logits"], inputs)[0]

        output = forward()
        if output.shape != (batch_size, 12) or not np.isfinite(output).all():
            raise ValueError(f"Invalid output for {name}, batch {batch_size}")

        for _ in range(warmup):
            forward()

        timings = []
        for _ in range(repeats):
            start = perf_counter()
            forward()
            timings.append(perf_counter() - start)

        memory = _measure_memory(
            forward, torch.device("cpu"), min(repeats, 5)
        )

        mean_seconds = float(np.mean(timings))

        rows.append({
            "model": name,
            "backend": "onnxruntime",
            "device": "cpu",
            "batch_size": batch_size,
            "cpu_threads": threads,
            "latency_mean_ms": mean_seconds * 1000,
            "latency_p50_ms": float(np.median(timings)) * 1000,
            "latency_p95_ms": float(np.percentile(timings, 95)) * 1000,
            "ecgs_per_second": batch_size / mean_seconds,
            **memory,
            "artifact_format": "onnx",
            "artifact_bytes": Path(path).stat().st_size,
            "warmup": warmup,
            "repeats": repeats,
            "runtime_version": ort.__version__,
            "platform": platform.platform(),
            "hardware": platform.machine(),
        })

    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--student", type=Path)
    parser.add_argument("--teacher-checkpoint", type=Path)
    parser.add_argument("--public-teacher", action="store_true",
                        help="Time the Teacher's design with the public ECG-FM weights, without the private checkpoint")
    parser.add_argument("--include-mini", action="store_true")
    parser.add_argument("--include-fp16", action="store_true")
    parser.add_argument("--fp32-onnx", type=Path)
    parser.add_argument("--int8-onnx", type=Path)
    parser.add_argument("--mini-dir", type=Path, default=DEFAULT_MINI_DIR)
    parser.add_argument("--pretrained", type=Path, default=DEFAULT_PRETRAINED)

    parser.add_argument(
        "--batch-sizes", nargs="+", type=int, default=[1, 8, 64, 256]
    )
    parser.add_argument(
        "--threads", nargs="+", type=int, default=[1, 2, 4]
    )
    parser.add_argument("--warmup", type=int, default=300,
                        help="Untimed calls before each measurement. Use 20 for the Teacher, which takes 0.2 s per ECG")
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/profiling/cpu_benchmark.csv"),
    )

    args = parser.parse_args(argv)

    if args.include_fp16 and args.student is None:
        parser.error("--include-fp16 requires --student")

    if any(b <= 0 for b in args.batch_sizes):
        parser.error("Batch sizes must be positive")

    if any(t <= 0 for t in args.threads):
        parser.error("Thread counts must be positive")

    if args.warmup < 0 or args.repeats <= 0:
        parser.error("Warmup must be nonnegative and repeats must be positive")

    for name, model_path in (
        ("student", args.student),
        ("Teacher", args.teacher_checkpoint),
        ("FP32 ONNX", args.fp32_onnx),
        ("INT8 ONNX", args.int8_onnx),
    ):
        if model_path is not None and not model_path.is_file():
            parser.error(f"{name} file not found: {model_path}")

    results = []

    run_pytorch = (
        args.smoke_test
        or args.include_mini
        or args.student is not None
        or args.teacher_checkpoint is not None
        or args.public_teacher
    )

    if not run_pytorch and args.fp32_onnx is None and args.int8_onnx is None:
        parser.error("Provide a PyTorch model or an ONNX file.")

    if run_pytorch:
        models = load_models(args)

        for threads in args.threads:
            torch.set_num_threads(threads)

            checkpoint_paths = {}
            if args.student:
                checkpoint_paths["student_fp32"] = args.student
            if args.teacher_checkpoint:
                checkpoint_paths["teacher_fp32"] = args.teacher_checkpoint

            table = profile_models(
                models,
                device="cpu",
                batch_sizes=tuple(args.batch_sizes),
                backends=("eager",),
                warmup=args.warmup,
                repeats=args.repeats,
                checkpoint_paths=checkpoint_paths,
            )

            results.append(table)

    for name, path in (
        ("student_fp32_onnx", args.fp32_onnx),
        ("student_int8_onnx", args.int8_onnx),
    ):
        if path is None:
            continue
        if not path.is_file():
            parser.error(f"ONNX file not found: {path}")

        for threads in args.threads:
            results.append(
                profile_onnx_model(
                    path, name, args.batch_sizes, threads,
                    args.warmup, args.repeats,
                )
            )

    combined = pd.concat(results, ignore_index=True)
    combined["latency_ms_per_ecg"] = (
        combined["latency_mean_ms"] / combined["batch_size"]
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(args.output, index=False)

    columns = [
        "model",
        "batch_size",
        "cpu_threads",
        "latency_p50_ms",
        "latency_mean_ms",
        "latency_ms_per_ecg",
        "ecgs_per_second",
        "rss_peak_sampled_bytes",
        "artifact_bytes",
    ]

    print(combined[columns].to_string(index=False))
    print(f"\nSaved {len(combined)} measurements to {args.output}")


if __name__ == "__main__":
    main()
