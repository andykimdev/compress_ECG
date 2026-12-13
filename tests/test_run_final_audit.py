"""Run scripts/run_final_audit.py on small saved runs for every final model."""

import numpy as np
import pandas as pd
import pytest

from compress_ecg.data import LABEL_COLUMNS, SHD_INDEX
from compress_ecg.predictions import save_run

N = 40


def save_fake_run(folder, split, model, seed):
    """Save one run whose SHD scores follow the labels with model-specific noise."""
    rng = np.random.default_rng(seed)
    labels = (rng.random((N, len(LABEL_COLUMNS))) < 0.4).astype(float)
    logits = 2 * labels - 1 + rng.normal(0, 1, labels.shape)
    rows = np.arange(N) if split == "val" else np.arange(N, 2 * N)
    outputs = {
        "logits": logits, "probabilities": 1 / (1 + np.exp(-logits)), "labels": labels,
        "label_mask": np.ones_like(labels, dtype=bool), "row_id": rows, "split_row": np.arange(N),
        "patient_key": rows.astype(str), "label_columns": np.array(LABEL_COLUMNS),
    }
    metadata = pd.DataFrame({
        "row_id": rows, "split_row": np.arange(N), "patient_key": rows.astype(str), "split": split,
        "race_ethnicity": np.where(rows % 2, "black", "white"), "sex": np.where(rows % 3, "male", "female"),
        "age_at_ecg": 30 + rows % 40, "location_setting": "outpatient",
    })
    save_run(folder / split, outputs, metadata, {"split": split, "model": model})


@pytest.fixture
def runs_root(tmp_path):
    root = tmp_path / "runs"
    for split in ("val", "test"):
        save_fake_run(root / "mini", split, "mini", 1)
        save_fake_run(root / "teacher", split, "teacher", 2)
        for offset, name in enumerate(("student", "student_fp16", "student_int8_post")):
            save_fake_run(root / "final" / "student_hlw0.25_s42" / name, split, name, 3 + offset)
    return root


def test_test_audit_scores_every_model_with_and_without_recalibration(runs_root, tmp_path, load_script):
    script = load_script("run_final_audit")
    script.SEEDS = (42,)
    script.MIN_GROUP_SIZE = 1

    script.main(["--split", "test", "--runs-root", str(runs_root), "--output-dir", str(tmp_path / "out")])

    overall = pd.read_csv(tmp_path / "out" / "overall.csv")
    expected = {(model, precision, calibration)
                for model, precision in [("EchoNext-Mini", "fp32"), ("Teacher", "fp32"), ("Student", "fp32"),
                                         ("Student", "fp16"), ("Student", "int8")]
                for calibration in ("none", "recalibrated")}
    assert set(zip(overall["model"], overall["precision"], overall["calibration"])) == expected
    student = overall[overall["model"] == "Student"].set_index(["precision", "calibration"])
    assert pd.isna(student.loc[("fp32", "none"), "flip_rate_vs_fp32"])
    assert student.loc[("fp16", "none"), "flip_rate_vs_fp32"] >= 0
    assert (tmp_path / "out" / "report.md").read_text().startswith("# Final audit, test")


def test_validation_audit_skips_recalibration(runs_root, tmp_path, load_script):
    script = load_script("run_final_audit")
    script.SEEDS = (42,)

    script.main(["--split", "val", "--runs-root", str(runs_root), "--output-dir", str(tmp_path / "out")])

    overall = pd.read_csv(tmp_path / "out" / "overall.csv")
    assert set(overall["calibration"]) == {"none"}
    assert len(overall) == 5
