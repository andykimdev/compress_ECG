"""
Count how many ECGs each model reads in a fixed time, for the live demo.

Purpose:
- Run one model's turn and report its count while it works.
- Wrap a PyTorch or ONNX model so each call reads the next single ECG.
- Read each model's Test scores and parameter count from the committed result files.

Special Notes:
- The ECGs are random numbers in the shape of an ECG, so no patient data is used.
"""

from __future__ import annotations

import time
import warnings
from collections.abc import Callable, Iterator
from itertools import cycle
from pathlib import Path

import pandas as pd
import torch
from torch import nn

# Demo key to the model's name in estimates.csv, the description shown under it, and its name in the
# CPU benchmark files.
MODELS = {
    "teacher": ("Teacher", "Foundation Model", "teacher_fp32"),
    "mini": ("EchoNext-Mini", "FDA Cleared Research Model", "mini_fp32"),
    "student": ("Student", "HPML Goat\u2019s Model", "student_fp32"),
}

# Demo key to the calibration and metric columns of estimates.csv.
SCORES = {
    "auroc": ("none", "auroc"),
    "auroc_80s": ("none", "auroc age 80 to 89"),
    "calibration_error": ("recalibrated", "ece"),
}


def turn_counts(
    read: Callable[[], object], seconds: float, *, report_every: float = 1 / 30,
    clock: Callable[[], float] = time.perf_counter,
) -> Iterator[tuple[float, int]]:
    """
    Run one model's turn and yield its count as it goes.

    Args:
        read: Reads one ECG and returns when the scores are ready.
        seconds: Length of the turn.
        report_every: Seconds between reports.
        clock: Returns the current time in seconds.

    Returns:
        Pairs of seconds elapsed and ECGs finished. The last pair is the final count.

    Raises:
        ValueError: When seconds is not above 0.

    Notes:
        An ECG still being read when time runs out does not count. Time the caller spends
        between reports is part of the turn, so keep that work small.
    """
    if seconds <= 0:
        raise ValueError(f"seconds must be above 0, got {seconds}")
    count = 0
    start = clock()
    next_report = report_every
    while True:
        read()
        elapsed = clock() - start
        if elapsed > seconds:
            break
        count += 1
        if elapsed == seconds:
            break
        if elapsed >= next_report:
            yield elapsed, count
            next_report = elapsed + report_every
    yield seconds, count


def torch_reader(
    model: Callable[[torch.Tensor, torch.Tensor], object], waveforms: torch.Tensor, tabulars: torch.Tensor,
) -> Callable[[], object]:
    """
    Wrap a PyTorch model so each call reads the next ECG, starting over after the last.

    Args:
        model: Takes waveform [1, 12, 2500] and tabular [1, 7].
        waveforms: The ECGs to go through, [ECGs, 12, 2500].
        tabulars: Their 7 routine numbers, [ECGs, 7].

    Returns:
        A function that reads one ECG and returns its scores.
    """
    ecgs = cycle(list(zip(waveforms.split(1), tabulars.split(1))))

    def read():
        with torch.inference_mode():
            return model(*next(ecgs))

    return read


def onnx_reader(
    model: nn.Module, waveforms: torch.Tensor, tabulars: torch.Tensor, path: str | Path, *, threads: int,
) -> Callable[[], object]:
    """
    Export a model to ONNX and wrap it so each call reads the next ECG on the CPU.

    Args:
        model: The PyTorch model, in evaluation mode.
        waveforms: The ECGs to go through, [ECGs, 12, 2500].
        tabulars: Their 7 routine numbers, [ECGs, 7].
        path: ONNX file to write.
        threads: CPU threads ONNX Runtime may use.

    Returns:
        A function that reads one ECG and returns its scores.
    """
    import onnxruntime as ort

    # The TorchScript exporter handles the squeeze in the released layout, as in profiling.py.
    with warnings.catch_warnings():
        # The shape checks trace to constants, which is right because every call reads one ECG.
        warnings.simplefilter("ignore", torch.jit.TracerWarning)
        warnings.simplefilter("ignore", DeprecationWarning)
        # The exporter drops a squeeze that never applied, because that axis holds the 12 outputs.
        warnings.filterwarnings("ignore", message=".*squeeze operation on dimension 1", category=UserWarning)
        torch.onnx.export(
            model, (waveforms[:1], tabulars[:1]), str(path), input_names=["waveform", "tabular"],
            output_names=["logits"], opset_version=17, dynamo=False,
        )
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    ecgs = cycle([
        {"waveform": waveform.numpy(), "tabular": tabular.numpy()}
        for waveform, tabular in zip(waveforms.split(1), tabulars.split(1))
    ])
    return lambda: session.run(["logits"], next(ecgs))[0]


def load_facts(results_dir: str | Path) -> dict[str, dict]:
    """
    Read each model's Test scores and parameter count from the committed results.

    Args:
        results_dir: The repository's results folder.

    Returns:
        Demo key to name, description, parameters, and the SCORES (times 100), in the order the page
        shows them.

    Raises:
        ValueError: When the files do not agree on exactly one value for a model.
    """
    results_dir = Path(results_dir)
    estimates = pd.read_csv(results_dir / "significance/test/estimates.csv")
    estimates = estimates[estimates["precision"] == "fp32"]
    # The benchmark repeats the count on every row, one per batch size and thread count.
    benchmarks = pd.concat(
        pd.read_csv(results_dir / f"profiling/cpu_benchmark_{part}.csv") for part in ("teacher", "final")
    )

    def score(model: str, calibration: str, metric: str) -> float:
        rows = estimates[(estimates["calibration"] == calibration) & (estimates["metric"] == metric)]
        return round(one(rows, model, "estimate") * 100, 3)

    def one(table: pd.DataFrame, model: str, column: str) -> float:
        values = table.loc[table["model"] == model, column].unique()
        if len(values) != 1:
            raise ValueError(f"Expected one {column} for {model}, found {len(values)}")
        return float(values[0])

    return {
        key: {
            "name": name,
            "description": description,
            "parameters": int(one(benchmarks, benchmark_name, "parameter_count")),
            **{key: score(name, *columns) for key, columns in SCORES.items()},
        }
        for key, (name, description, benchmark_name) in MODELS.items()
    }
