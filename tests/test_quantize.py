"""Tests for Role D's model quantization."""

import torch
import pytest
from torch.utils.data import Dataset
from torch import nn

from compress_ecg.quantize import to_fp16
from compress_ecg.quantize import to_int8_post_training


class TinyECGModel(nn.Module):
    """Small stand-in using the team's waveform/tabular interface."""

    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(7, 12)

    def forward(self, waveform, tabular):
        return self.fc(tabular) + waveform.mean(dim=(1, 2)).unsqueeze(1)


def test_fp16_conversion():
    torch.manual_seed(42)

    original = TinyECGModel().eval()
    fp16 = to_fp16(original)

    waveform = torch.randn(2, 12, 2500)
    tabular = torch.randn(2, 7)

    with torch.inference_mode():
        expected = original(waveform, tabular)
        actual = fp16(waveform, tabular)

    #the original model must remain FP32.
    assert next(original.parameters()).dtype == torch.float32

    #the converted model must have FP16 parameters.
    assert next(fp16.parameters()).dtype == torch.float16

    #outputs must remain compatible with the shared pipeline.
    assert actual.shape == (2, 12)
    assert actual.dtype == torch.float32
    assert torch.isfinite(actual).all()

    #quantization should not substantially change predictions.
    torch.testing.assert_close(actual, expected, atol=0.01, rtol=0.01)

def test_fp16_real_student():
    import pytest
    from compress_ecg.baseline import DEFAULT_MINI_DIR
    from compress_ecg.student import build_student

    #the real Student requires the downloaded EchoNext-Mini source.
    source = DEFAULT_MINI_DIR / "cradlenet/models/resnet1d_tabular.py"
    if not source.is_file():
        pytest.skip("EchoNext-Mini source not downloaded")

    torch.manual_seed(42)

    student = build_student().eval()
    student_fp16 = to_fp16(student)

    waveform = torch.randn(2, 12, 2500)
    tabular = torch.randn(2, 7)

    with torch.inference_mode():
        expected = student(waveform, tabular)
        actual = student_fp16(waveform, tabular)

    #the original model stays in FP32.
    assert next(student.parameters()).dtype == torch.float32

    #the converted model uses FP16.
    assert next(student_fp16.parameters()).dtype == torch.float16

    #both models follow the same interface.
    assert actual.shape == expected.shape == (2, 12)
    assert actual.dtype == torch.float32
    assert torch.isfinite(actual).all()

    #reduced precision should preserve predictions closely.
    torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02)



def test_int8_post_training_real_student(tmp_path):
    """Check full INT8 conversion using synthetic calibration inputs."""
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")

    from compress_ecg.baseline import DEFAULT_MINI_DIR
    from compress_ecg.student import build_student

    source = DEFAULT_MINI_DIR / "cradlenet/models/resnet1d_tabular.py"
    if not source.is_file():
        pytest.skip("EchoNext-Mini source not downloaded")

    class SyntheticCalibration(Dataset):
        split = "train"

        def __len__(self):
            return 16

        def __getitem__(self, index):
            generator = torch.Generator().manual_seed(100 + index)
            return {
                "waveform": torch.randn(12, 2500, generator=generator),
                "tabular": torch.randn(7, generator=generator),
            }

    torch.manual_seed(42)
    student = build_student().eval()

    int8 = to_int8_post_training(
        student,
        SyntheticCalibration(),
        output_dir=tmp_path,
        calibration_samples=16,
        calibration_batch_size=8,
    )

    #verify the exported files exist.
    fp32_path = tmp_path / "student_fp32.onnx"
    int8_path = tmp_path / "student_int8.onnx"

    assert fp32_path.is_file()
    assert int8_path.is_file()
    assert int8_path.stat().st_size < fp32_path.stat().st_size

    #verify the original Student was not modified.
    assert next(student.parameters()).dtype == torch.float32

    #verify INT8 inference works with the shared interface.
    waveform = torch.randn(3, 12, 2500)
    tabular = torch.randn(3, 7)

    with torch.inference_mode():
        logits = int8(waveform, tabular)

    assert logits.shape == (3, 12)
    assert logits.dtype == torch.float32
    assert torch.isfinite(logits).all()
