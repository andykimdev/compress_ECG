"""
Convert the Student to smaller number formats.

Purpose:
- Produce FP16, post-training INT8, and quant-aware INT8 versions of the Student.
- Keep every version in the shared call format, so predictions.write_run can score it.

Special Notes:
- Owner: Role D. FP16 is implemented; INT8 PTQ, QAT, and device export remain pending.
- During Phase 1, baseline.load_mini gives a model with the same layout to test on.
- Hosted devices may only receive synthetic inputs, from profiling.synthetic_inputs.
"""

from __future__ import annotations

import numpy as np
from torch.utils.data import DataLoader, Subset
import copy #Copy so the original FP32 model stays unchanged.
from pathlib import Path
import torch
from torch import nn

from .data import EchoNextDataset

class FP16Inference(nn.Module):
    """Run an FP16 model using the team's existing input/output interface."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = copy.deepcopy(model).eval().half()

    def forward(self, waveform, tabular):
        logits = self.model(waveform.half(), tabular.half())
        return logits.float()


def to_fp16(student: nn.Module) -> nn.Module:
    """
    Convert a trained Student to 16-bit numbers.

    Args:
        student: The trained model.

    Returns:
        The FP16 model, in the shared call format.
    """
    return FP16Inference(student)

class ONNXInference(nn.Module):
    """Run an exported ONNX model on CPU using the team's model interface."""

    def __init__(self, path: str | Path):
        super().__init__()
        import onnxruntime as ort

        self.path = Path(path)
        self.session = ort.InferenceSession(
            str(self.path),
            providers=["CPUExecutionProvider"],
        )

    def forward(self, waveform, tabular):
        if waveform.device.type != "cpu" or tabular.device.type != "cpu":
            raise ValueError("ONNX INT8 inference requires CPU inputs")

        inputs = {
            "waveform": waveform.detach().float().contiguous().numpy(),
            "tabular": tabular.detach().float().contiguous().numpy(),
        }

        logits = self.session.run(["logits"], inputs)[0]
        return torch.from_numpy(logits.astype("float32", copy=False))


def to_int8_post_training(
    student: nn.Module,
    calibration: EchoNextDataset,
    *,
    output_dir: str | Path = "checkpoints/quantized",
    calibration_samples: int = 512,
    calibration_batch_size: int = 16,
    seed: int = 42,
) -> nn.Module:
    """Export a trained Student and calibrate an INT8 ONNX model on training ECGs."""
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import (
        CalibrationDataReader,
        QuantFormat,
        QuantType,
        quantize_static,
    )

    if calibration.split != "train":
        raise ValueError("INT8 calibration must use the training split")
    if calibration_samples <= 0 or calibration_batch_size <= 0:
        raise ValueError("Calibration sample count and batch size must be positive")
    if len(calibration) == 0:
        raise ValueError("Calibration dataset is empty")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    fp32_path = output_dir / "student_fp32.onnx"
    int8_path = output_dir / "student_int8.onnx"

    #export a coppy so the og trained model is unchanged.
    model = copy.deepcopy(student).cpu().eval()

    generator = torch.Generator().manual_seed(seed)
    waveform = torch.randn(2, 12, 2500, generator=generator)
    tabular = torch.randn(2, 7, generator=generator)

    #the legacy exporter works with this architecture's squeeze ops.
    with torch.inference_mode():
        expected = model(waveform, tabular).numpy()

        torch.onnx.export(
            model,
            (waveform, tabular),
            str(fp32_path),
            input_names=["waveform", "tabular"],
            output_names=["logits"],
            opset_version=17,
            dynamo=False,
            dynamic_axes={
                "waveform": {0: "batch"},
                "tabular": {0: "batch"},
                "logits": {0: "batch"},
            },
        )

    onnx.checker.check_model(str(fp32_path))

    #verify the exported FP32 graph preserves PyTorch predictions.
    fp32_session = ort.InferenceSession(
        str(fp32_path), providers=["CPUExecutionProvider"]
    )
    exported = fp32_session.run(
        ["logits"],
        {"waveform": waveform.numpy(), "tabular": tabular.numpy()},
    )[0]
    np.testing.assert_allclose(exported, expected, atol=1e-3, rtol=1e-3)

    #select a reproducible subset from the training ECGs.
    count = min(calibration_samples, len(calibration))
    rng = np.random.default_rng(seed)
    indices = np.sort(rng.choice(len(calibration), size=count, replace=False))
    subset = Subset(calibration, indices.tolist())

    class ECGCalibrationReader(CalibrationDataReader):
        def __init__(self):
            self.loader = DataLoader(
                subset, batch_size=calibration_batch_size, shuffle=False
            )
            self.rewind()

        def get_next(self):
            batch = next(self.iterator, None)
            if batch is None:
                return None
            return {
                "waveform": batch["waveform"].numpy(),
                "tabular": batch["tabular"].numpy(),
            }

        def rewind(self):
            self.iterator = iter(self.loader)

    print(f"Calibrating INT8 using {count} training ECGs...")

    quantize_static(
        str(fp32_path),
        str(int8_path),
        ECGCalibrationReader(),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["Conv", "Gemm", "MatMul"],
    )

    onnx.checker.check_model(str(int8_path))

    print(f"FP32 ONNX: {fp32_path.stat().st_size / 1024:.2f} KiB")
    print(f"INT8 ONNX: {int8_path.stat().st_size / 1024:.2f} KiB")

    #compatible with predictions.write_run() on CPU.
    return ONNXInference(int8_path)



def train_int8_quant_aware(
    student: nn.Module, train: EchoNextDataset, val: EchoNextDataset, output_dir: str | Path,
    *, device: str = "cpu", seed: int = 42,
) -> nn.Module:
    """
    Fine-tune a Student while simulating 8-bit numbers, then convert it.

    Args:
        student: The trained model.
        train: The Training ECGs.
        val: The Validation ECGs, used for tuning.
        output_dir: Folder for checkpoints.
        device: Where training runs.
        seed: Random seed.

    Returns:
        The INT8 model, in the shared call format.
    """
    raise NotImplementedError("Role D: run quant-aware training")


def export_for_device(model: nn.Module, path: str | Path) -> Path:
    """
    Save a model in the format the deployment device runs.

    Args:
        model: Any of the converted models.
        path: File to write.

    Returns:
        The written path.
    """
    raise NotImplementedError("Role D: choose the device, then export for it")
