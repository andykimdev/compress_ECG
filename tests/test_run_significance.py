"""Run scripts/run_significance.py on small saved runs and seed folders."""

import json

import numpy as np
import pandas as pd
import pytest

from compress_ecg.data import LABEL_COLUMNS
from compress_ecg.predictions import save_run

N = 80


def save_fake_run(folder, split, model, seed, manifest=None):
    """Save one run whose scores follow the labels with model-specific noise."""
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
        "race_ethnicity": "white", "sex": "male", "age_at_ecg": 80 + rows % 20, "location_setting": "outpatient",
    })
    save_run(folder / split, outputs, metadata, {"split": split, "model": model, **(manifest or {})})


@pytest.fixture
def runs_root(tmp_path):
    root = tmp_path / "runs"
    for split in ("val", "test"):
        save_fake_run(root / "mini", split, "mini", 1)
        save_fake_run(root / "teacher", split, "teacher", 2)
        for offset, name in enumerate(("student", "student_fp16", "student_int8_post")):
            save_fake_run(root / "final" / "student_hlw0.25_s42" / name, split, name, 3 + offset)
    return root


@pytest.fixture
def script(load_script):
    module = load_script("run_significance")
    audit = module.load_audit()
    audit.SEEDS = (42,)
    module.load_audit = lambda: audit
    return module


def test_test_split_gives_every_row_an_interval_and_every_comparison_a_p_value(script, runs_root, tmp_path):
    script.main(["--split", "test", "--runs-root", str(runs_root), "--output-dir", str(tmp_path / "out"), "--draws", "50"])

    estimates = pd.read_csv(tmp_path / "out" / "test" / "estimates.csv")
    auroc = estimates[estimates["metric"] == "auroc"]
    assert set(zip(auroc["model"], auroc["precision"])) == {
        ("EchoNext-Mini", "fp32"), ("Teacher", "fp32"), ("Student", "fp32"), ("Student", "fp16"), ("Student", "int8")}
    assert (estimates["ci_low"] <= estimates["ci_high"]).all()
    comparisons = pd.read_csv(tmp_path / "out" / "test" / "comparisons.csv")
    assert len(comparisons) == len(script.COMPARISONS) + len(script.RECALIBRATION_COMPARISONS)
    assert comparisons["p_value"].between(0, 1).all()
    signs = pd.read_csv(tmp_path / "out" / "test" / "seed_sign_tests.csv")
    assert set(signs["first"].str.split().str[0]) == {"Student"}


@pytest.mark.parametrize("split", ["val", "test"])
def test_every_metric_compares_each_model_with_the_fp32_student(script, runs_root, tmp_path, split):
    script.main(["--split", split, "--runs-root", str(runs_root), "--output-dir", str(tmp_path / "out"), "--draws", "20"])

    table = pd.read_csv(tmp_path / "out" / split / "comparisons.csv")
    compared = {(row.metric, row.first, row.second) for row in table.itertuples()}
    metrics = ["auroc", "auroc age 80 to 89", "auroc age 90 to 99", "brier", "ece", "sensitivity"]
    reference = "Student fp32 none"
    expected = {
        (metric, first, second) for metric in metrics for first, second in [
            (reference, "Teacher fp32 none"), (reference, "EchoNext-Mini fp32 none"),
            ("Student fp16 none", reference), ("Student int8 none", reference),
        ]
    }
    assert expected <= compared


def test_validation_split_skips_recalibration(script, runs_root, tmp_path):
    script.main(["--split", "val", "--runs-root", str(runs_root), "--output-dir", str(tmp_path / "out"), "--draws", "20"])

    estimates = pd.read_csv(tmp_path / "out" / "val" / "estimates.csv")
    assert set(estimates["calibration"]) == {"none"}


def test_seed_groups_are_compared_with_welch_tests(script, tmp_path):
    root = tmp_path / "student"
    scores = {"student_hlw0.25_s": [0.83, 0.832], "lab_retrain/student_hlw0.25_s": [0.83, 0.834],
              "student_distill_s": [0.829, 0.831], "student_labels_only_s": [0.82, 0.822]}
    for prefix, values in scores.items():
        for seed, value in zip((42, 43), values):
            folder = root / f"{prefix}{seed}"
            folder.mkdir(parents=True)
            (folder / "val_metrics.json").write_text(json.dumps({"shd_moderate_or_greater_flag": {"auroc": value}}))

    script.main(["--seed-groups", "--results-root", str(root), "--output-dir", str(tmp_path / "out")])

    table = pd.read_csv(tmp_path / "out" / "seed_groups.csv")
    assert len(table) == len(script.SEED_COMPARISONS)
    row = table[table["question"] == "Same settings on two GPU models"].iloc[0]
    assert row["difference"] == pytest.approx(0.832 - 0.831)


def test_int8_draws_are_listed_per_seed_and_draw(script, tmp_path):
    root = tmp_path / "runs"
    save_fake_run(root / "final" / "student_hlw0.25_s42" / "student_int8_post", "val", "student_int8_post", 1)
    save_fake_run(root / "draws" / "d1" / "student_hlw0.25_s42" / "student_int8_post", "val", "student_int8_post", 2,
                  manifest={"calibration_seed": 1})

    script.main(["--int8-draws", str(root), "--output-dir", str(tmp_path / "out")])

    table = pd.read_csv(tmp_path / "out" / "int8_calibration_draws.csv")
    assert list(zip(table["student_seed"], table["calibration_draw"])) == [(42, 1), (42, 42)]
