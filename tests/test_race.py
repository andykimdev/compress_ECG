"""The race counts what each model really finished, and its facts come from the result files."""

import numpy as np
import pytest
import torch
from torch import nn

from compress_ecg.race import load_facts, onnx_reader, torch_reader, turn_counts


class FakeClock:
    """A clock that moves only when a reader says its ECG took time."""

    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now

    def reader(self, seconds):
        def read():
            self.now += seconds
        return read


class TinyECG(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(12, 12, kernel_size=3, padding=1)
        self.tabular = nn.Linear(7, 12)

    def forward(self, waveform, tabular):
        return self.conv(waveform).mean(dim=-1) + self.tabular(tabular)


def write_results(root, *, weight_models=("teacher_fp32", "mini_fp32", "student_fp32_onnx")):
    (root / "significance/test").mkdir(parents=True)
    (root / "profiling").mkdir()
    (root / "significance/test/estimates.csv").write_text(
        "model,precision,calibration,metric,seeds,estimate,ci_low,ci_high\n"
        "Teacher,fp32,none,auroc,1,0.9,0.8,1.0\n"
        "EchoNext-Mini,fp32,none,auroc,1,0.7,0.6,0.8\n"
        "Student,fp32,none,auroc,6,0.8,0.7,0.9\n"
        "Student,int8,none,auroc,6,0.1,0.0,0.2\n"
        "Student,fp32,none,auroc age 80 to 89,6,0.2,0.1,0.3\n"
    )
    sizes = dict(zip(("teacher_fp32", "mini_fp32", "student_fp32_onnx"), (300_000_000, 4_000_000, 500_000)))
    rows = "".join(f"{name},{sizes[name]},counted\n" for name in weight_models)
    (root / "profiling/weight_bytes.csv").write_text("model,weight_bytes,how_measured\n" + rows)


def test_a_turn_reports_at_the_set_interval_and_ends_with_the_final_count():
    clock = FakeClock()

    reports = list(turn_counts(clock.reader(0.25), 2.0, report_every=1.0, clock=clock))

    assert reports == [(1.0, 4), (2.0, 8)]


def test_an_ecg_that_finishes_after_time_is_up_does_not_count():
    clock = FakeClock()

    reports = list(turn_counts(clock.reader(0.75), 2.0, report_every=10.0, clock=clock))

    assert reports == [(2.0, 2)]


def test_a_model_too_slow_for_one_ecg_scores_zero():
    clock = FakeClock()

    assert list(turn_counts(clock.reader(5.0), 2.0, clock=clock)) == [(2.0, 0)]


def test_a_turn_without_any_time_is_refused():
    with pytest.raises(ValueError, match="seconds"):
        list(turn_counts(lambda: None, 0))


def test_facts_pair_each_models_test_auroc_with_its_weight_size(tmp_path):
    write_results(tmp_path)

    assert load_facts(tmp_path) == {
        "teacher": {"name": "Teacher", "auroc": 90.0, "megabytes": 300.0},
        "mini": {"name": "EchoNext-Mini", "auroc": 70.0, "megabytes": 4.0},
        "student": {"name": "Student", "auroc": 80.0, "megabytes": 0.5},
    }


def test_a_model_missing_from_the_result_files_is_named(tmp_path):
    write_results(tmp_path, weight_models=("teacher_fp32", "mini_fp32"))

    with pytest.raises(ValueError, match="student_fp32_onnx"):
        load_facts(tmp_path)


def test_a_reader_goes_through_the_ecgs_in_order_and_starts_over():
    seen = []

    def model(waveform, tabular):
        seen.append((waveform.shape, float(waveform[0, 0, 0]), float(tabular[0, 0])))

    waveforms = torch.tensor([1.0, 2.0]).reshape(2, 1, 1).expand(2, 12, 2500)
    read = torch_reader(model, waveforms, torch.tensor([3.0, 4.0]).reshape(2, 1).expand(2, 7))
    for _ in range(3):
        read()

    one_ecg = torch.Size([1, 12, 2500])
    assert seen == [(one_ecg, 1.0, 3.0), (one_ecg, 2.0, 4.0), (one_ecg, 1.0, 3.0)]


def test_the_onnx_reader_gives_the_models_own_scores(tmp_path):
    pytest.importorskip("onnxruntime")
    torch.manual_seed(0)
    model = TinyECG().eval()
    waveforms, tabulars = torch.randn(2, 12, 2500), torch.randn(2, 7)

    read = onnx_reader(model, waveforms, tabulars, tmp_path / "tiny.onnx", threads=1)
    scores = np.concatenate([read(), read()])

    with torch.inference_mode():
        np.testing.assert_allclose(scores, model(waveforms, tabulars).numpy(), atol=1e-5)
