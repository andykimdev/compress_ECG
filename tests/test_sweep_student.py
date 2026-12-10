"""Tests for Student sweep planning and scripts/sweep_student.py."""

import json
from pathlib import Path

import pytest

from compress_ecg.data import LABEL_COLUMNS, SHD_INDEX
from compress_ecg.student_sweep import (
    build_command, collect_student_runs, config_payload, expand_runs, group_name_for, run_id_for,
)

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def make_teacher_run(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("predictions.npz", "metadata.csv", "manifest.json", "metrics.json"):
        (folder / name).write_text("{}")
    return folder


def test_expand_runs_combines_grid_and_deduplicates():
    config = {
        "base": {"batch_size": 32, "num_workers": 4},
        "grid": {"hard_label_weight": [0.0, 0.25], "seed": [42, 43]},
        "extra_runs": [{"hard_label_weight": 0.0, "seed": 42}, {"hard_label_weight": 0.75, "seed": 42}],
    }
    runs = expand_runs(config)
    assert len(runs) == 5
    assert [(r["hard_label_weight"], r["seed"]) for r in runs] == [
        (0.0, 42), (0.0, 43), (0.25, 42), (0.25, 43), (0.75, 42),
    ]


def test_expand_runs_rejects_unknown_setting_and_missing_seed():
    with pytest.raises(ValueError, match="Unknown Student sweep settings"):
        expand_runs({"base": {"seed": 42, "bogus": 1}})
    with pytest.raises(ValueError, match="needs a seed"):
        expand_runs({"base": {"hard_label_weight": 0.5}})


def test_naming_includes_hlw_and_nondefault_params():
    base = {"hard_label_weight": 0.25, "temperature": 2.0, "learning_rate": 1e-3, "seed": 42}
    assert group_name_for(base) == "student_hlw0.25"
    assert run_id_for(base) == "student_hlw0.25_s42"

    tweaked = {**base, "temperature": 4.0, "batch_size": 64}
    assert group_name_for(tweaked) == "student_hlw0.25_t4_bs64"
    assert run_id_for(tweaked) == "student_hlw0.25_t4_bs64_s42"


def test_build_command_wires_wandb_and_run_args():
    settings = {"hard_label_weight": 0.25, "num_workers": 4, "seed": 43}
    assert config_payload(settings) == {"hard_label_weight": 0.25, "num_workers": 4}
    cmd = build_command(
        settings,
        config_path="cfg.json",
        run_id="student_hlw0.25_s43",
        group="student_hlw0.25",
        teacher_run="runs/teacher/train",
        output_dir="checkpoints/student/sweep/student_hlw0.25_s43",
        runs_root="runs/student_sweep/student_hlw0.25_s43",
        wandb_project="compress-ecg",
        wandb_entity="kk3851-columbia-university",
    )
    joined = " ".join(cmd)
    assert "run_student.py" in joined
    assert "--seed 43" in joined
    assert "--wandb-project compress-ecg" in joined
    assert "--wandb-entity kk3851-columbia-university" in joined
    assert "--wandb-group student_hlw0.25" in joined
    assert "--wandb-name student_hlw0.25_s43" in joined


def test_dry_run_fails_when_teacher_run_is_missing(tmp_path, monkeypatch, load_script):
    monkeypatch.chdir(tmp_path)
    script = load_script("sweep_student")
    with pytest.raises(FileNotFoundError, match="Teacher run folder"):
        script.main(["--config", str(CONFIGS / "student_sweep.json"), "--dry-run"])


def test_dry_run_plans_24_runs_and_skips_completed(tmp_path, monkeypatch, load_script, capsys):
    monkeypatch.chdir(tmp_path)
    make_teacher_run(tmp_path / "runs/teacher/train")
    done_dir = tmp_path / "checkpoints/student/sweep/student_hlw0_s42"
    done_dir.mkdir(parents=True)
    (done_dir / "best_student.pt").write_bytes(b"ckpt")

    script = load_script("sweep_student")
    script.main([
        "--config", str(CONFIGS / "student_sweep.json"),
        "--device", "cpu",
        "--wandb-project", "compress-ecg",
        "--dry-run",
    ])
    out = capsys.readouterr().out
    commands = [line for line in out.splitlines() if "run_student.py" in line]
    assert "skip student_hlw0_s42" in out
    assert len(commands) == 23
    assert all("--wandb-project compress-ecg" in line for line in commands)


def test_collect_and_export_aggregate_results(tmp_path, load_script):
    ckpt_dir = tmp_path / "checkpoints"
    runs_root = tmp_path / "runs"
    export_dir = tmp_path / "exported"

    for run_id, hlw, auc in (("student_hlw0_s42", 0.0, 0.831), ("student_hlw0.25_s42", 0.25, 0.835)):
        folder = ckpt_dir / run_id
        folder.mkdir(parents=True)
        (folder / "best_student.pt").write_bytes(b"weights")
        (folder / "training_config.json").write_text(json.dumps({
            "seed": 42, "hard_label_weight": hlw, "temperature": 2.0, "learning_rate": 1e-3, "batch_size": 32,
        }))
        (folder / "history.json").write_text(json.dumps([
            {"epoch": 1, "val_shd_auc": auc - 0.02, "val_mean_auroc": 0.78, "epoch_seconds": 30.0},
            {"epoch": 2, "val_shd_auc": auc, "val_mean_auroc": 0.80, "epoch_seconds": 30.0},
        ]))
        val_dir = runs_root / run_id / "student" / "val"
        val_dir.mkdir(parents=True)
        (val_dir / "metrics.json").write_text(json.dumps({
            LABEL_COLUMNS[SHD_INDEX]: {"auroc": auc, "brier": 0.142},
        }))

    table = collect_student_runs(ckpt_dir, runs_root=runs_root)
    assert list(table["run_id"]) == ["student_hlw0.25_s42", "student_hlw0_s42"]
    assert table.iloc[0]["best_val_shd_auroc"] == pytest.approx(0.835)
    assert table.iloc[0]["val_shd_brier"] == pytest.approx(0.142)

    script = load_script("sweep_student")
    script.export_aggregate_results(ckpt_dir, runs_root, export_dir, ["student_hlw0_s42", "student_hlw0.25_s42"])
    exported_files = sorted(p.name for p in (export_dir / "student_hlw0.25_s42").iterdir())
    assert exported_files == ["history.json", "training_config.json", "val_metrics.json"]
