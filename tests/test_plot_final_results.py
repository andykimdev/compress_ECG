"""Run scripts/plot_final_results.py on a small made-up results folder."""

import pandas as pd
import pytest

MODELS = [("Teacher", "fp32"), ("EchoNext-Mini", "fp32"), ("Student", "fp32"),
          ("Student", "fp16"), ("Student", "int8")]
METRICS = ["auroc", "auroc age 80 to 89", "auroc age 90 to 99", "ece", "brier", "sensitivity"]
TIMED = ["teacher_fp32", "mini_fp32", "student_fp32", "student_fp16",
         "student_fp32_onnx", "student_int8_onnx"]


def estimate_rows():
    """Every row the figures need, with AUROC 0.8 plus one point per model."""
    rows = []
    for index, (model, precision) in enumerate(MODELS):
        for calibration in ("none", "recalibrated"):
            for metric in METRICS:
                value = 0.80 + index / 100
                rows.append((model, precision, calibration, metric, value, value - 0.01, value + 0.01))
        if model == "Student" and precision != "fp32":
            rows.append((model, precision, "none", "flip_rate", 0.02, 0.01, 0.03))
    names = ["model", "precision", "calibration", "metric", "estimate", "ci_low", "ci_high"]
    return pd.DataFrame(rows, columns=names)


def comparison_rows():
    """Every test against Student FP32, with a different p-value for each other model."""
    reference = "Student fp32 none"
    pairs = [(reference, "Teacher fp32 none", 0.0004), (reference, "EchoNext-Mini fp32 none", 0.005),
             ("Student fp16 none", reference, 0.02), ("Student int8 none", reference, 0.05)]
    rows = [(metric, first, second, p) for metric in METRICS for first, second, p in pairs]
    for model, precision in MODELS:
        name = f"{model} {precision}"
        rows.append(("ece", f"{name} recalibrated", f"{name} none", 0.0))
    return pd.DataFrame(rows, columns=["metric", "first", "second", "p_value"])


def timing_rows():
    """Rows on random ECGs for every model on CPU and the four PyTorch models on GPU."""
    rows = []
    for device, hardware, batches, models in (
        ("cpu", "cpu", (1, 8), TIMED), ("gpu", "NVIDIA RTX PRO 6000", (1, 256), TIMED[:4]),
    ):
        for model in models:
            rows += [(device, hardware, "random", model, batch, 2.5, 2.0, 3.0) for batch in batches]
    names = ["device", "hardware", "inputs", "model", "batch_size",
             "median_ms_per_ecg", "min_ms_per_ecg", "max_ms_per_ecg"]
    return pd.DataFrame(rows, columns=names)


def size_rows():
    names = ["teacher_fp32", "mini_fp32", "student_fp32", "student_fp16",
             "student_fp32_onnx", "student_int8_onnx"]
    return pd.DataFrame({"model": names, "weight_bytes": [361539504, 4201632, 423352,
                                                          211820, 415084, 106638]})


def drawn_text(figure):
    return [text.get_text() for axes in figure.axes for text in axes.texts]


def test_accuracy_figure_labels_each_model_with_its_auroc_and_significance(load_script):
    script = load_script("plot_final_results")

    figure = script.accuracy_figure(estimate_rows(), estimate_rows(), comparison_rows(), comparison_rows())

    assert drawn_text(figure)[:5] == ["80.00  ***", "81.00  **", "82.00  ref.", "83.00  *", "84.00  ns"]


def test_a_value_ending_in_five_rounds_up_like_the_tables(load_script):
    script = load_script("plot_final_results")
    rows = estimate_rows()
    flips = (rows["precision"] == "int8") & (rows["metric"] == "flip_rate")
    rows.loc[flips, ["estimate", "ci_low", "ci_high"]] = [0.03335, 0.030, 0.036]

    figure = script.calibration_figure(rows, comparison_rows())

    assert "3.34" in drawn_text(figure)


def test_cost_figure_marks_gpu_times_of_onnx_models_as_not_measured(load_script):
    script = load_script("plot_final_results")

    figure = script.cost_figure(timing_rows(), size_rows())

    text = drawn_text(figure)
    assert text.count("not measured") == 4
    assert text[:6] == ["361.5 MB", "4.20 MB", "0.42 MB", "0.21 MB", "0.42 MB", "0.11 MB"]


def test_cost_figure_leaves_out_times_on_validation_ecgs(load_script):
    script = load_script("plot_final_results")
    times = timing_rows()
    on_validation = times[times["device"] == "gpu"].assign(inputs="val", median_ms_per_ecg=9.0)

    figure = script.cost_figure(pd.concat([on_validation, times]), size_rows())

    text = " ".join(drawn_text(figure))
    assert "2.50" in text
    assert "9.00" not in text


def test_a_missing_result_row_is_an_error(load_script):
    script = load_script("plot_final_results")
    rows = estimate_rows()
    without_teacher = rows[rows["model"] != "Teacher"]

    with pytest.raises(KeyError, match="Teacher"):
        script.accuracy_figure(without_teacher, without_teacher, comparison_rows(), comparison_rows())


def test_main_writes_the_three_figures(tmp_path, load_script):
    script = load_script("plot_final_results")
    results = tmp_path / "results"
    for split in ("val", "test"):
        folder = results / "significance" / split
        folder.mkdir(parents=True)
        estimate_rows().to_csv(folder / "estimates.csv", index=False)
        comparison_rows().to_csv(folder / "comparisons.csv", index=False)
    (results / "profiling").mkdir()
    timing_rows().to_csv(results / "profiling" / "timing_sessions.csv", index=False)
    size_rows().to_csv(results / "profiling" / "weight_bytes.csv", index=False)

    script.main(["--results-dir", str(results), "--output-dir", str(tmp_path / "figures")])

    written = sorted(path.name for path in (tmp_path / "figures").iterdir())
    assert written == ["accuracy.png", "calibration.png", "cost.png"]


# 5 other models in each CPU panel and 3 in each GPU panel.
@pytest.mark.parametrize("step, width, marked", [(10.0, 0.0, 0), (0.0, 1.0, 16)])
def test_cost_figure_marks_times_whose_range_overlaps_the_fp32_students(load_script, step, width, marked):
    script = load_script("plot_final_results")
    times = timing_rows()
    place = times["model"].map({name: 10.0 + index * step for index, name in enumerate(TIMED)})
    times["median_ms_per_ecg"] = times["min_ms_per_ecg"] = place
    times["max_ms_per_ecg"] = place + width

    figure = script.cost_figure(times, size_rows())

    assert sum("(overlaps)" in text for text in drawn_text(figure)) == marked
