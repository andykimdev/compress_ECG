"""Check cost and Pareto calculations that depend on the benchmark and audit schemas."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from compress_ecg.profiling import exact_convolutions


def test_gpu_costs_match_t11_and_keep_precision(load_script):
    script = load_script("cost_per_million")
    root = Path(__file__).resolve().parents[1]
    timings = script.gpu_timings([root / "results/teacher/final_speed_gpu.json"])
    rate = {"gpu": {"usd_per_hour": 2.0, "offering": "test", "source_url": "https://example.com",
                    "checked_on": "2026-12-13"}}
    costs = script.cost_table(timings, rate)
    assert set(costs["model"]) == {"teacher_fp32", "teacher_bf16"}
    np.testing.assert_allclose(costs["usd_per_million_ecgs"], 2_000_000 / (3600 * costs["ecgs_per_second"]))
    with pytest.raises(ValueError, match="Duplicate timing"):
        script.cost_table(pd.concat([timings, timings]), rate)


def test_pareto_uses_lowest_defined_group_and_cost_direction(load_script):
    script = load_script("plot_pareto")
    overall = pd.DataFrame({"run": ["student_val", "teacher_val"], "auroc": [.8, .7], "ece": [.1, .05]})
    groups = pd.DataFrame([
        ("student_val", "sex", "female", 6, .6),
        ("student_val", "sex", "male", 9, .9),
        ("student_val", "age_at_ecg", "10-19", 1, None),
        ("teacher_val", "sex", "male", 9, .7),
    ], columns=["run", "subgroup_type", "subgroup", "group_size", "auroc"])
    costs = pd.DataFrame([
        ("student_fp32", "cpu", "eager", 1, 4, 50, 3.0),
        ("teacher_fp32", "gpu", "eager", 1, None, 100, 2.0),
        ("teacher_bf16", "gpu", "eager", 1, None, 120, 1.0),
    ], columns=["model", "device", "backend", "batch_size", "cpu_threads",
                "ecgs_per_second", "usd_per_million_ecgs"])
    scores = script.validation_scores(overall, groups)
    points, omitted = script.chart_points(scores, costs, batch_size=1, cpu_threads=4)
    assert omitted == ["teacher_bf16"]
    assert points["worst_group"].tolist() == ["female", "male"]
    assert points["worst_group_size"].tolist() == [6, 9]
    assert points["pareto_auroc_vs_ecgs_per_second"].tolist() == [True, True]
    assert points["pareto_ece_vs_usd_per_million_ecgs"].tolist() == [False, True]
    with pytest.raises(ValueError, match="only Validation"):
        script.validation_scores(overall.assign(run=["student_test", "teacher_val"]), groups)


def test_session_costs_use_the_median_time_on_random_ecgs(load_script, tmp_path):
    script = load_script("cost_per_million")
    sessions, rates, output = tmp_path / "sessions.csv", tmp_path / "rates.json", tmp_path / "cost.csv"
    pd.DataFrame([
        ("cpu", "cpu", "random", "student_int8_onnx", 1, 4, 0.36),
        ("gpu", "RTX", "random", "teacher_fp32", 256, None, 3.6),
        ("gpu", "RTX", "val", "teacher_fp32", 256, None, 99.0),
    ], columns=["device", "hardware", "inputs", "model", "batch_size", "cpu_threads", "median_ms_per_ecg"],
    ).to_csv(sessions, index=False)
    price = {"offering": "test", "source_url": "https://example.com", "checked_on": "2026-12-15"}
    rates.write_text(json.dumps({"cpu": {"usd_per_hour": 0.1, **price}, "gpu": {"usd_per_hour": 2.0, **price}}))

    script.main(["--sessions", str(sessions), "--rates", str(rates), "--output", str(output)])

    costs = pd.read_csv(output)
    # 1 million ECGs at 0.36 ms take 0.1 hours, and at 3.6 ms take 1 hour.
    assert costs[["model", "device", "backend", "batch_size"]].values.tolist() == [
        ["student_int8_post", "cpu", "onnxruntime", 1], ["teacher_fp32", "gpu", "eager", 256],
    ]
    assert costs["usd_per_million_ecgs"].tolist() == pytest.approx([0.01, 2.0])


def test_the_onnx_student_is_charted_with_the_scores_of_the_model_it_was_exported_from(load_script):
    script = load_script("plot_pareto")
    scores = pd.DataFrame({"model": ["student_fp32", "student_int8_post"], "auroc": [.84, .83], "ece": [.04, .05],
                           "worst_group_auroc": [.77, .76]})
    costs = pd.DataFrame([
        ("student_fp32", "cpu", "eager", 1, 4, 600, .06),
        ("student_fp32_onnx", "cpu", "onnxruntime", 1, 4, 3000, .01),
        ("student_int8_post", "cpu", "onnxruntime", 1, 4, 1900, .02),
        ("student_int8_post", "gpu", "onnxruntime", 1, None, 800, .61),
    ], columns=["model", "device", "backend", "batch_size", "cpu_threads", "ecgs_per_second", "usd_per_million_ecgs"])

    points, omitted = script.chart_points(scores, costs, batch_size=1, cpu_threads=4)

    # INT8 was only scored on the CPU, so its GPU time has no matching score.
    assert points[["model", "device", "auroc"]].values.tolist() == [
        ["student_fp32", "cpu", .84], ["student_fp32_onnx", "cpu", .84], ["student_int8_post", "cpu", .83],
    ]
    assert points["pareto_auroc_vs_usd_per_million_ecgs"].tolist() == [False, True, False]
    assert omitted == []


def test_final_sessions_give_every_audited_model_a_cost_and_a_point(load_script, tmp_path):
    cost, plot = load_script("cost_per_million"), load_script("plot_pareto")
    results = Path(__file__).resolve().parents[1] / "results"
    output = tmp_path / "cost.csv"

    cost.main(["--sessions", str(results / "profiling/timing_sessions.csv"), "--output", str(output)])

    costs = pd.read_csv(output)
    assert costs.groupby(["device", "batch_size"])["model"].nunique().to_dict() == {
        ("cpu", 1): 6, ("cpu", 8): 6, ("gpu", 1): 6, ("gpu", 256): 6,
    }
    scores = plot.validation_scores(pd.read_csv(results / "audit/val/overall.csv"),
                                    pd.read_csv(results / "audit/val/groups.csv"))
    points, omitted = plot.chart_points(scores, costs, batch_size=1, cpu_threads=4)
    assert (len(points), points["model"].nunique(), omitted) == (11, 6, [])
    assert scores["seed"].dropna().tolist() == [42, 42, 42]
    assert points["worst_group_size"].ge(100).all()


def test_exact_convolutions_turns_tf32_off_and_restores_it_after_an_error():
    before = torch.backends.cudnn.allow_tf32

    with pytest.raises(RuntimeError), exact_convolutions():
        inside = torch.backends.cudnn.allow_tf32
        raise RuntimeError

    assert (inside, torch.backends.cudnn.allow_tf32) == (False, before)
    assert before is True
