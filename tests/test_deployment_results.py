"""Check cost and Pareto calculations that depend on the benchmark and audit schemas."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest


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


def test_final_lab_files_produce_costs_and_pareto_for_all_audited_models(load_script, tmp_path):
    cost = load_script("cost_per_million")
    plot = load_script("plot_pareto")
    results = Path(__file__).resolve().parents[1] / "results"
    output = tmp_path / "cost.csv"
    timing_args = [
        "--cpu", str(results / "profiling/cpu_benchmark_final.csv"),
        str(results / "profiling/cpu_benchmark_teacher.csv"),
        "--gpu", str(results / "baselines/mini_speed_gpu.json"),
        str(results / "teacher/final_speed_gpu.json"), str(results / "student/final_speed_gpu.json"),
    ]
    cost.main([*timing_args, "--output", str(output)])
    costs = pd.read_csv(output)
    assert costs["device"].value_counts().to_dict() == {"cpu": 66, "gpu": 24}
    scores = plot.validation_scores(pd.read_csv(results / "audit/val/overall.csv"),
                                    pd.read_csv(results / "audit/val/groups.csv"))
    points, omitted = plot.chart_points(scores, costs, batch_size=1, cpu_threads=4)
    assert omitted == ["mini_fp16", "student_fp32_onnx", "teacher_bf16"]
    assert len(points) == 9
    assert points["model"].nunique() == 5
    assert scores["seed"].dropna().tolist() == [42, 42, 42]
    assert points["worst_group_size"].ge(100).all()
    int8 = points.loc[points["model"].eq("student_int8_post")].iloc[0]
    assert int8["auroc"] == pytest.approx(0.8322)
    assert int8["pareto_auroc_vs_usd_per_million_ecgs"]

    cost.main([*timing_args, "--summary", "--output", str(output)])
    summary = pd.read_csv(output)
    assert len(summary) == 10
    assert summary["batch_size"].eq(1).all()
    assert summary.loc[summary["device"].eq("cpu"), "cpu_threads"].eq(4).all()
    cheapest = summary.loc[summary["usd_per_million_ecgs"].idxmin()]
    assert (cheapest["model"], cheapest["device"]) == ("student_fp32_onnx", "cpu")
    summary_points, omitted = plot.chart_points(scores, summary, batch_size=1, cpu_threads=4)
    assert omitted == ["student_fp32_onnx"]
    pd.testing.assert_frame_equal(summary_points.reset_index(drop=True), points.reset_index(drop=True))
