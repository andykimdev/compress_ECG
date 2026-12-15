"""Run scripts/time_student.py on the small dataset with a stand-in model."""

import json

import pytest
from torch import nn

from compress_ecg.baseline import MINI_CHECKPOINT


class TinyModel(nn.Module):
    """Stand-in for EchoNext-Mini, in the shared call format."""

    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(7, 12)

    def forward(self, waveform, tabular):
        return self.layer(tabular)


def test_mini_is_timed_without_a_student_checkpoint(data_dir, tmp_path, load_script):
    script = load_script("time_student")
    script.load_mini = lambda mini_dir, device="cpu": TinyModel()
    weights = tmp_path / "mini" / MINI_CHECKPOINT
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"weights")
    output = tmp_path / "speed.json"

    script.main([
        "--model", "mini", "--mini-dir", str(tmp_path / "mini"), "--data-dir", str(data_dir),
        "--batch-sizes", "1", "2", "--warmup", "0", "--repeats", "1", "--output", str(output),
    ])

    result = json.loads(output.read_text())
    assert (result["model"], result["checkpoint"], result["parameters"]) == ("mini", str(weights), 96)
    assert result["inputs"] == "random"
    assert [row["batch_size"] for row in result["rows"]] == [1, 2]


def test_a_student_needs_a_checkpoint(data_dir, load_script):
    script = load_script("time_student")

    with pytest.raises(SystemExit):
        script.main(["--data-dir", str(data_dir)])
