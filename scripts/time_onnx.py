#!/usr/bin/env python3
"""
Measure the exported ONNX Student's prediction speed on a GPU, like time_student.py.

Purpose:
- Time the FP32 and INT8 ONNX files in ONNX Runtime at several batch sizes.
- Write rows in the same format as the Student's speed file, so the two compare directly.
- Record which device ran each operator, and how far the logits are from the CPU's.

Special Notes:
- A GPU needs onnxruntime-gpu, in its own environment. It replaces the onnxruntime package.
- Inputs and outputs stay in GPU memory, as in time_student.py, so copies are not timed.
"""

import argparse
import json
import os
import subprocess
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnxruntime as ort

from compress_ecg.predictions import code_version, sha256_file
from compress_ecg.timing import TIMING_INPUTS, forward_seconds, timing_inputs, timing_summary

PROVIDERS = {"cpu": "CPUExecutionProvider", "cuda": "CUDAExecutionProvider"}
TIMED = (
    "The model's forward pass in ONNX Runtime on a batch that is already on the device, with the "
    "logits left there. Reading from disk and data loading are not timed."
)


def nodes_by_provider(events: list[dict]) -> dict[str, dict[str, int]]:
    """
    Count the operators each device ran, from the profile of one forward pass.

    Args:
        events: Events of an ONNX Runtime profile file.

    Returns:
        Execution provider name to operator type to number of calls, both sorted by name.
    """
    counts: dict[str, Counter] = {}
    for event in events:
        if event.get("cat") == "Node" and event["name"].endswith("_kernel_time"):
            counts.setdefault(event["args"]["provider"], Counter())[event["args"]["op_name"]] += 1
    return {provider: dict(sorted(counts[provider].items())) for provider in sorted(counts)}


def open_session(path: str | Path, device: str, *, profile_prefix: str | None = None) -> ort.InferenceSession:
    """
    Open an ONNX file on one device.

    Args:
        path: The ONNX file.
        device: cpu or cuda.
        profile_prefix: Start of the profile file's path. None turns profiling off.

    Returns:
        A session with the CPU as fallback for operators the GPU cannot run.

    Raises:
        RuntimeError: When the device's provider is missing. ONNX Runtime would use the CPU silently.
    """
    provider = PROVIDERS[device]
    if provider not in ort.get_available_providers():
        raise RuntimeError(f"{provider} is not installed. Install onnxruntime-gpu in its own environment")
    options = ort.SessionOptions()
    if profile_prefix is not None:
        options.enable_profiling = True
        options.profile_file_prefix = profile_prefix
    session = ort.InferenceSession(
        str(path), sess_options=options, providers=list(dict.fromkeys([provider, PROVIDERS["cpu"]])),
    )
    if provider not in session.get_providers():
        raise RuntimeError(f"{provider} did not start for {path}. Check the CUDA and cuDNN libraries")
    return session


def bind(session: ort.InferenceSession, device: str, feed: dict[str, np.ndarray]) -> ort.IOBinding:
    """Place the inputs on the device and keep the logits there."""
    binding = session.io_binding()
    for name, values in feed.items():
        binding.bind_ortvalue_input(name, ort.OrtValue.ortvalue_from_numpy(values, device, 0))
    binding.bind_output("logits", device, 0)
    return binding


def inspect(path: str | Path, device: str, feed: dict[str, np.ndarray]) -> dict:
    """Describe an ONNX file: its hash, where its operators run, and its logits against the CPU's."""
    with TemporaryDirectory(prefix="onnx-profile-") as scratch:
        session = open_session(path, device, profile_prefix=str(Path(scratch) / "run"))
        logits = session.run(["logits"], feed)[0]
        events = json.loads(Path(session.end_profiling()).read_text())
    expected = open_session(path, "cpu").run(["logits"], feed)[0]
    return {
        "path": str(path), "sha256": sha256_file(path), "nodes": nodes_by_provider(events),
        "max_logit_difference_from_cpu": float(np.abs(logits - expected).max()),
    }


def visible_gpu_name() -> str:
    """Return the name of the one GPU in CUDA_VISIBLE_DEVICES, as nvidia-smi reports it."""
    index = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not index or "," in index:
        raise RuntimeError(f"Set CUDA_VISIBLE_DEVICES to exactly one GPU, got {index!r}")
    command = ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader", "-i", index]
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()


def main(argv: list[str] | None = None) -> None:
    """
    Time the ONNX files at several batch sizes and write the summary numbers.

    Args:
        argv: Command line arguments without the program name. None reads them from sys.argv.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fp32-onnx", type=Path, help="student_fp32.onnx from run_quantize.py")
    parser.add_argument("--int8-onnx", type=Path, help="student_int8.onnx from run_quantize.py")
    parser.add_argument("--data-dir", help="Defaults to ECHONEXT_DIR, then data/echonext/1.1.1")
    parser.add_argument("--inputs", default="random", choices=TIMING_INPUTS,
                        help="Fill the batches with random numbers, as the CPU benchmark does, or with a split's ECGs")
    parser.add_argument("--device", default="cuda", choices=tuple(PROVIDERS))
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 8, 64, 256])
    parser.add_argument("--warmup", type=int, default=300,
                        help="Untimed calls before each measurement. Too few leave a small model in its slow start")
    parser.add_argument("--repeats", type=int, default=100, help="Timed calls per measurement")
    parser.add_argument("--output", type=Path, default=Path("results/student/student_onnx_speed.json"),
                        help="JSON file for the summary numbers, which are safe to commit")
    args = parser.parse_args(argv)
    paths = {name: path for name, path in (("fp32_onnx", args.fp32_onnx), ("int8_onnx", args.int8_onnx)) if path}
    if not paths:
        parser.error("Give --fp32-onnx, --int8-onnx, or both")

    if args.device == "cuda" and hasattr(ort, "preload_dlls"):
        ort.preload_dlls()
    gpu = visible_gpu_name() if args.device == "cuda" and PROVIDERS["cuda"] in ort.get_available_providers() else None
    waveforms, tabulars = timing_inputs(args.inputs, max(args.batch_sizes), data_dir=args.data_dir)

    files, rows = {}, []
    for precision, path in paths.items():
        files[precision] = inspect(path, args.device, {
            "waveform": waveforms[:1].numpy(), "tabular": tabulars[:1].numpy(),
        })
        session = open_session(path, args.device)
        for batch_size in args.batch_sizes:
            binding = bind(session, args.device, {
                "waveform": waveforms[:batch_size].numpy(), "tabular": tabulars[:batch_size].numpy(),
            })
            seconds = forward_seconds(
                lambda *_: session.run_with_iobinding(binding), waveforms, tabulars,
                warmup=args.warmup, repeats=args.repeats, synchronize=binding.synchronize_outputs,
            )
            summary = {key: round(value, 4) if isinstance(value, float) else value
                       for key, value in timing_summary(seconds, batch_size).items()}
            rows.append({"precision": precision, **summary})

    result = {
        "model": "student", "files": files, "code": code_version(), "onnxruntime": ort.__version__,
        "inputs": args.inputs, "device": args.device, "gpu": gpu,
        "warmup": args.warmup, "repeats": args.repeats, "timed": TIMED, "rows": rows,
    }
    text = json.dumps(result, indent=2) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
