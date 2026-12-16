"""Measure inference speed, memory, and model size using synthetic ECG inputs."""

from __future__ import annotations

import copy
import io
import json
import platform
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import perf_counter
from typing import TYPE_CHECKING, Callable
from urllib.parse import quote

import numpy as np
import pandas as pd
import psutil
import torch
from torch import nn

from .predictions import sha256_file

if TYPE_CHECKING:
    from .baseline import EchoNextMini

BACKENDS = ("eager", "compile", "fused", "onnx")
MEMORY_SAMPLE_SECONDS = 0.005


def synthetic_inputs(batch_size: int = 1, *, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Create random inputs in the shared call format, containing no patient data.

    Args:
        batch_size: Number of synthetic ECGs.
        seed: Random seed.

    Returns:
        Waveform float32 [batch, 12, 2500] and tabular float32 [batch, 7].
    """
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    generator = torch.Generator().manual_seed(seed)
    return (
        torch.randn(batch_size, 12, 2500, generator=generator),
        torch.randn(batch_size, 7, generator=generator),
    )


@contextmanager
def exact_convolutions() -> Iterator[None]:
    """
    Run convolutions in full 32-bit precision on a GPU inside the block.

    Notes:
        By default a GPU uses TF32, which is faster and keeps fewer digits. Two versions of one
        model then differ by about 0.005 in their logits, which hides a real mistake.
    """
    before = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cudnn.allow_tf32 = before


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _measure_memory(forward: Callable[[], torch.Tensor], device: torch.device, repeats: int) -> dict:
    """Sample process RSS during forwards and read the CUDA allocator's peak when available."""
    process = psutil.Process()
    initial = process.memory_info().rss
    samples = [initial]
    done = Event()

    def sample_rss():
        while not done.wait(MEMORY_SAMPLE_SECONDS):
            samples.append(process.memory_info().rss)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    sampler = Thread(target=sample_rss, daemon=True)
    sampler.start()
    try:
        for _ in range(repeats):
            forward()
            _synchronize(device)
            samples.append(process.memory_info().rss)
    finally:
        done.set()
        sampler.join()
    return {
        "rss_start_bytes": initial,
        "rss_peak_sampled_bytes": max(samples),
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
    }


def fuse_mini_for_inference(model: EchoNextMini) -> tuple[EchoNextMini, int]:
    """Fold the pinned Mini/Student ResNet's Conv1d and BatchNorm1d pairs on a copy."""
    fused = copy.deepcopy(model).eval()
    backbone = fused.model
    pairs = [(backbone, "conv1", "bn1")]
    for stage in (backbone.layer1, backbone.layer2, backbone.layer3, backbone.layer4):
        for block in stage:
            pairs.extend([(block, "conv1", "bn1"), (block, "conv2", "bn2")])
            if block.downsample is not None:
                pairs.append((block.downsample, "0", "1"))
    for parent, conv_name, bn_name in pairs:
        conv = getattr(parent, conv_name)
        bn = getattr(parent, bn_name)
        setattr(parent, conv_name, nn.utils.fuse_conv_bn_eval(conv, bn))
        setattr(parent, bn_name, nn.Identity())
    return fused, len(pairs)


def _onnx_forward(model: nn.Module, inputs: tuple[torch.Tensor, ...], path: Path):
    try:
        import onnx  # noqa: F401 - required by the PyTorch exporter
        import onnxruntime as ort
    except ImportError as error:
        raise RuntimeError("Install ONNX profiling dependencies with pip install -e '.[onnx]'") from error

    input_names = ("waveform", "tabular")
    # The released model squeezes axis 1 of its 12-output tensor. PyTorch treats
    # that as a no-op. The TorchScript exporter preserves that behavior in ONNX.
    torch.onnx.export(
        model, inputs, path, input_names=input_names, output_names=["logits"],
        dynamo=False, opset_version=17, verbose=False,
    )
    arrays = dict(zip(input_names, (tensor.detach().numpy() for tensor in inputs)))

    def make_session(*, profiling=False):
        options = ort.SessionOptions()
        options.intra_op_num_threads = torch.get_num_threads()
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.enable_profiling = profiling
        options.profile_file_prefix = str(path.parent / "ort-profile")
        return ort.InferenceSession(
            str(path), sess_options=options, providers=["CPUExecutionProvider"],
        )

    session = make_session()
    feed = {argument.name: arrays[argument.name] for argument in session.get_inputs()}

    def forward():
        return torch.from_numpy(session.run(["logits"], feed)[0])

    def profile(warmup, steps, trace_path, table_path):
        profiling_session = make_session(profiling=True)
        for _ in range(warmup + steps):
            profiling_session.run(["logits"], feed)
        with Path(profiling_session.end_profiling()).open() as trace_file:
            events = json.load(trace_file)
        runs = sorted((event for event in events if event["name"] == "model_run"),
                      key=lambda event: event["ts"])
        if len(runs) != warmup + steps:
            raise RuntimeError("ONNX Runtime trace does not contain all expected model_run events")
        # Retain the last warmed forwards and their nested events, dropping session setup.
        start = runs[-steps]["ts"]
        events = [event for event in events if event["ts"] >= start]
        if trace_path is not None:
            trace_path.write_text(json.dumps(events) + "\n")
        if table_path is not None:
            durations = defaultdict(list)
            for event in events:
                if event["cat"] == "Node" and event["name"].endswith("_kernel_time"):
                    durations[event["args"]["op_name"]].append(event["dur"])
            lines = [
                f"ONNX Runtime CPUExecutionProvider | {steps} warmed forwards",
                f"{'Operator':<32} {'Calls':>8} {'Total us':>12} {'Mean us':>12}",
            ]
            for name, times in sorted(durations.items(), key=lambda item: (-sum(item[1]), item[0])):
                lines.append(f"{name:<32} {len(times):>8} {sum(times):>12.1f} {np.mean(times):>12.1f}")
            table_path.write_text("\n".join(lines) + "\n")

    return forward, ort.__version__, profile


def _torch_profile(
    forward: Callable[[], torch.Tensor], device: torch.device, steps: int,
    trace_path: Path | None, table_path: Path | None,
) -> None:
    activities = [torch.profiler.ProfilerActivity.CPU]
    cuda = torch.profiler.ProfilerActivity.CUDA
    if device.type == "cuda" and cuda in torch.profiler.supported_activities():
        activities.append(cuda)
    with torch.profiler.profile(activities=activities, record_shapes=True, profile_memory=True) as trace:
        for _ in range(steps):
            with torch.profiler.record_function("ecg_forward"):
                forward()
                _synchronize(device)
    if trace_path is not None:
        trace.export_chrome_trace(str(trace_path))
    if table_path is not None:
        sort_by = "self_device_time_total" if cuda in activities else "self_cpu_time_total"
        table = trace.key_averages().table(sort_by=sort_by, row_limit=-1)
        table_path.write_text(f"PyTorch Profiler | {steps} warmed forwards\n{table}\n")


def _state_dict_size(model: nn.Module) -> int:
    with io.BytesIO() as buffer:
        torch.save(model.state_dict(), buffer)
        return buffer.tell()


def profile_models(
    models: dict[str, nn.Module], *, batch_sizes: tuple[int, ...] = (1, 8, 32, 64), device: str = "cpu",
    backends: tuple[str, ...] = ("eager",), warmup: int = 5, repeats: int = 30,
    checkpoint_paths: dict[str, str | Path] | None = None, trace_dir: str | Path | None = None,
    compile_backend: str = "inductor", table_dir: str | Path | None = None, profile_steps: int = 1,
) -> pd.DataFrame:
    """Benchmark warm inference for models that accept waveform and tabular tensors.

    Models move to the chosen device and enter eval mode. Inputs stay on that
    device. Timings exclude compilation, export, memory sampling, and traces.
    RSS is a sampled process metric and includes the runtime and its caches.
    """
    if not models or not batch_sizes or any(size < 1 for size in batch_sizes):
        raise ValueError("Provide at least one model and positive batch sizes")
    if not backends or any(backend not in BACKENDS for backend in backends):
        raise ValueError(f"Choose profiling backends from {BACKENDS}")
    if warmup < 0 or repeats < 1:
        raise ValueError("warmup must be nonnegative and repeats must be positive")
    if profile_steps < 1:
        raise ValueError("profile_steps must be positive")
    target = torch.device(device)
    if "onnx" in backends and target.type != "cpu":
        raise ValueError("The ONNX Runtime benchmark uses the CPU execution provider; use --device cpu")
    if "fused" in backends:
        from .baseline import EchoNextMini

        if any(not isinstance(model, EchoNextMini) for model in models.values()):
            raise ValueError("The fused backend requires the Mini/Student ResNet design")
    traces = Path(trace_dir) if trace_dir is not None else None
    tables = Path(table_dir) if table_dir is not None else None
    for directory in (traces, tables):
        if directory is not None:
            directory.mkdir(parents=True, exist_ok=True)

    rows = []
    with TemporaryDirectory(prefix="echonext-profile-") as scratch:
        onnx_path = Path(scratch) / "model.onnx"
        for name, model in models.items():
            model = model.to(target).eval()
            parameter_count = sum(parameter.numel() for parameter in model.parameters())
            dtype = next((p.dtype for p in model.parameters() if p.is_floating_point()), torch.float32)
            checkpoint_sha256 = None
            if checkpoint_paths and name in checkpoint_paths:
                pytorch_size = Path(checkpoint_paths[name]).stat().st_size
                pytorch_format = "checkpoint"
                checkpoint_sha256 = sha256_file(checkpoint_paths[name])
            else:
                pytorch_size = _state_dict_size(model)
                pytorch_format = "state_dict"
            compiled = torch.compile(model, backend=compile_backend, dynamic=False) if "compile" in backends else None
            for batch_size in batch_sizes:
                inputs = tuple(tensor.to(device=target, dtype=dtype) for tensor in synthetic_inputs(batch_size))
                with torch.inference_mode(), exact_convolutions():
                    expected = model(*inputs)
                if expected.shape != (batch_size, 12) or not torch.isfinite(expected).all():
                    raise ValueError(f"{name} must return finite logits with shape [{batch_size}, 12]")

                for backend in backends:
                    _synchronize(target)
                    setup_start = perf_counter()
                    artifact_format, artifact_bytes = pytorch_format, pytorch_size
                    runtime_version = torch.__version__
                    fused_pairs = None
                    runner_parameters = parameter_count
                    if backend == "onnx":
                        forward, runtime_version, profile_onnx = _onnx_forward(model, inputs, onnx_path)
                        artifact_format, artifact_bytes = "onnx", onnx_path.stat().st_size
                    else:
                        runner = compiled if backend == "compile" else model
                        if backend == "fused":
                            runner, fused_pairs = fuse_mini_for_inference(model)
                            runner_parameters = sum(parameter.numel() for parameter in runner.parameters())
                            artifact_format, artifact_bytes = "fused_state_dict", _state_dict_size(runner)

                        def forward():
                            return runner(*inputs)

                    with torch.inference_mode():
                        with exact_convolutions():
                            actual = forward()
                        _synchronize(target)
                        setup_seconds = perf_counter() - setup_start
                        torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-4)
                        max_abs_logit_diff = (actual - expected).abs().max().item()
                        del actual
                        for _ in range(warmup):
                            forward()
                        _synchronize(target)
                        timings = []
                        for _ in range(repeats):
                            start = perf_counter()
                            forward()
                            _synchronize(target)
                            timings.append(perf_counter() - start)
                        memory = _measure_memory(forward, target, min(repeats, 5))
                        if traces is not None or tables is not None:
                            stem = f"{quote(name, safe='')}_{backend}_batch{batch_size}"
                            trace_path = traces / f"{stem}.json" if traces is not None else None
                            table_path = tables / f"{stem}.txt" if tables is not None else None
                            if backend == "onnx":
                                profile_onnx(max(1, warmup), profile_steps, trace_path, table_path)
                            else:
                                _torch_profile(forward, target, profile_steps, trace_path, table_path)

                    mean_seconds = float(np.mean(timings))
                    rows.append({
                        "model": name, "backend": backend, "device": str(target), "batch_size": batch_size,
                        "latency_mean_ms": mean_seconds * 1000,
                        "latency_p50_ms": float(np.median(timings)) * 1000,
                        "latency_p95_ms": float(np.percentile(timings, 95)) * 1000,
                        "ecgs_per_second": batch_size / mean_seconds,
                        **memory,
                        "parameter_count": runner_parameters, "artifact_format": artifact_format,
                        "artifact_bytes": artifact_bytes, "setup_seconds": setup_seconds,
                        "checkpoint_sha256": checkpoint_sha256, "dtype": str(dtype),
                        "fused_pairs": fused_pairs, "max_abs_logit_diff": max_abs_logit_diff,
                        "warmup": warmup, "repeats": repeats, "cpu_threads": torch.get_num_threads(),
                        "compile_backend": compile_backend if backend == "compile" else None,
                        "runtime_version": runtime_version, "torch_version": torch.__version__,
                        "platform": platform.platform(),
                        "hardware": torch.cuda.get_device_name(target) if target.type == "cuda" else platform.machine(),
                    })
                    del forward
    table = pd.DataFrame(rows)
    eager_times = (table.loc[table["backend"].eq("eager")]
                   .drop_duplicates(["model", "batch_size"]).set_index(["model", "batch_size"])["latency_mean_ms"])
    if not eager_times.empty:
        keys = pd.MultiIndex.from_frame(table[["model", "batch_size"]])
        table["speedup_vs_eager"] = eager_times.reindex(keys).to_numpy() / table["latency_mean_ms"]
    return table
