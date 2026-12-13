"""Run scripts/run_quantize.py on the small dataset, with stand-ins for the source model."""

import copy
import json

import pytest
import torch
from torch import nn


class TinyModel(nn.Module):
    """Stand-in for EchoNext-Mini or the Student, in the shared call format."""

    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(7, 12)

    def forward(self, waveform, tabular):
        return self.layer(tabular)


def test_unwritten_versions_are_skipped_and_finished_ones_scored(data_dir, tmp_path, load_script, capsys):
    script = load_script("run_quantize")
    script.load_mini = lambda device="cpu": TinyModel()
    script.to_fp16 = copy.deepcopy
    script.to_int8_post_training = lambda model, calibration, output_dir, seed: copy.deepcopy(model)

    script.main(["--data-dir", str(data_dir), "--runs-root", str(tmp_path / "runs")])

    assert sorted(path.name for path in (tmp_path / "runs").iterdir()) == ["student_fp16", "student_int8_post"]
    output = capsys.readouterr().out
    assert "Skipped student_int8_qat: Role D: run quant-aware training" in output


def test_a_failing_conversion_still_stops_the_run(data_dir, tmp_path, load_script):
    script = load_script("run_quantize")
    script.load_mini = lambda device="cpu": TinyModel()

    def broken(model):
        raise ValueError("bad conversion")

    script.to_fp16 = broken

    with pytest.raises(ValueError, match="bad conversion"):
        script.main(["--data-dir", str(data_dir), "--runs-root", str(tmp_path / "runs")])


def test_a_conversion_that_changes_its_model_leaves_the_next_one_untouched(data_dir, tmp_path, load_script):
    script = load_script("run_quantize")
    source = TinyModel()
    original = source.layer.weight.detach().clone()
    script.load_mini = lambda device="cpu": source
    seen = {}

    def zero_in_place(model):
        model.layer.weight.data.zero_()
        return model

    def record(model, calibration, output_dir, seed):
        seen["weight"] = model.layer.weight.detach().clone()
        raise NotImplementedError("stop here")

    script.to_fp16 = zero_in_place
    script.to_int8_post_training = record
    script.main(["--data-dir", str(data_dir), "--runs-root", str(tmp_path / "runs")])

    assert torch.equal(seen["weight"], original)


def test_the_int8_post_training_model_is_scored_on_cpu_whatever_the_device(data_dir, tmp_path, load_script):
    script = load_script("run_quantize")
    script.load_mini = lambda device="cpu": TinyModel()
    script.to_fp16 = copy.deepcopy
    script.to_int8_post_training = lambda model, calibration, output_dir, seed: copy.deepcopy(model)
    devices = {}

    def record_device(model, name, dataset, *, runs_root, device, **manifest):
        devices[name] = device
        return name

    script.write_run = record_device
    script.main(["--data-dir", str(data_dir), "--runs-root", str(tmp_path / "runs"), "--device", "cuda"])

    assert devices == {"student_fp16": "cuda", "student_int8_post": "cpu"}


def test_the_calibration_seed_reaches_int8_and_its_manifest(data_dir, tmp_path, load_script):
    script = load_script("run_quantize")
    script.load_mini = lambda device="cpu": TinyModel()
    script.to_fp16 = copy.deepcopy
    seen = {}

    def convert(model, calibration, output_dir, seed):
        seen["seed"] = seed
        return copy.deepcopy(model)

    script.to_int8_post_training = convert
    script.main(["--data-dir", str(data_dir), "--runs-root", str(tmp_path / "runs"), "--calibration-seed", "7"])

    manifest = json.loads((tmp_path / "runs" / "student_int8_post" / "val" / "manifest.json").read_text())
    assert (seen["seed"], manifest["calibration_seed"]) == (7, 7)
