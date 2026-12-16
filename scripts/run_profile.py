#!/usr/bin/env python3
"""Role A: measure speed and memory for each model. Install first: pip install -e ."""

import argparse
import copy
from pathlib import Path

import torch

from compress_ecg.baseline import DEFAULT_MINI_DIR, MINI_CHECKPOINT, load_mini
from compress_ecg.data import EchoNextDataset
from compress_ecg.profiling import BACKENDS, profile_models
from compress_ecg.quantize import to_fp16, to_int8_post_training
from compress_ecg.student import load_student
from compress_ecg.teacher import DEFAULT_PRETRAINED, load_frozen_teacher


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--student", help="Student checkpoint, once it exists")
    parser.add_argument("--student-only", action="store_true", help="Profile only the loaded FP32 Student")
    parser.add_argument("--quantized", choices=("fp16", "int8-post"),
                        help="Add a quantized version of the loaded Student")
    parser.add_argument("--data-dir", help="Defaults to ECHONEXT_DIR, then data/echonext/1.1.1")
    parser.add_argument("--mini-dir", type=Path, default=DEFAULT_MINI_DIR)
    parser.add_argument("--output", type=Path, default=Path("results/profiling/profile.csv"))
    parser.add_argument("--device", default="cpu", help="cpu, cuda or mps")
    parser.add_argument("--backends", nargs="+", choices=BACKENDS, default=["eager"])
    parser.add_argument("--compile-backend", default="inductor")
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 8, 32, 64])
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--threads", type=int, default=1, help="CPU threads per runtime")
    parser.add_argument("--trace-dir", type=Path, help="Save per-backend Perfetto traces here")
    parser.add_argument("--table-dir", type=Path, help="Save per-backend operator tables here")
    parser.add_argument("--profile-steps", type=int, default=1, help="Warmed forwards per trace and table")
    parser.add_argument("--teacher-checkpoint", "--checkpoint", dest="teacher_checkpoint",
                        help="Saved Teacher checkpoint to profile")
    parser.add_argument("--pretrained", type=Path, default=DEFAULT_PRETRAINED,
                        help="ECG-FM layout used to rebuild the Teacher")
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.student_only and (not args.student or args.teacher_checkpoint or args.quantized):
        parser.error("--student-only requires --student and excludes --teacher-checkpoint and --quantized")
    if args.quantized and not args.student:
        parser.error("--quantized requires --student")
    torch.set_num_threads(args.threads)

    models, checkpoint_paths = {}, {}
    if not args.student_only:
        models["mini"] = load_mini(args.mini_dir)
        checkpoint_paths["mini"] = args.mini_dir / MINI_CHECKPOINT
    if args.student:
        models["student"] = load_student(args.student, mini_dir=args.mini_dir)
        checkpoint_paths["student"] = args.student
    if args.teacher_checkpoint:
        models["teacher"] = load_frozen_teacher(
            args.teacher_checkpoint,
            pretrained_path=args.pretrained,
            device=args.device,
        )
        checkpoint_paths["teacher"] = args.teacher_checkpoint
    if args.quantized:
        source = models["student"]
        quantized_name = f"student_{args.quantized.replace('-', '_')}"
        try:
            if args.quantized == "fp16":
                quantized = to_fp16(copy.deepcopy(source))
            elif args.quantized == "int8-post":
                calibration = EchoNextDataset(args.data_dir, "train")
                quantized = to_int8_post_training(copy.deepcopy(source), calibration)
            models[quantized_name] = quantized
        except NotImplementedError as error:
            print(f"Skipped {quantized_name}: {error}")
    table = profile_models(
        models, device=args.device, batch_sizes=tuple(args.batch_sizes), backends=tuple(args.backends),
        warmup=args.warmup, repeats=args.repeats, checkpoint_paths=checkpoint_paths,
        trace_dir=args.trace_dir, compile_backend=args.compile_backend,
        table_dir=args.table_dir, profile_steps=args.profile_steps,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)
    print(args.output)


if __name__ == "__main__":
    main()
