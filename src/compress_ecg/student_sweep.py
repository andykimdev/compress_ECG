"""
Plan a sweep of Student distillation runs and collect their aggregate results.

Purpose:
- Expand a grid config into one settings dictionary per Student run.
- Name each run and its W&B group consistently from its settings and seed.
- Build the scripts/run_student.py command for one run (including W&B flags).
- Collect aggregate metrics across finished runs without touching patient-level data.

Special Notes:
- Mirrors src/compress_ecg/sweep.py (Teacher sweeps) so scripts/sweep_student.py works
  the same way as scripts/sweep_teacher.py.
- Everything here is pure (except reading finished JSONs), so it is tested without GPUs.
"""

from __future__ import annotations

import inspect
import itertools
import json
import sys
from pathlib import Path

import pandas as pd

from .data import LABEL_COLUMNS, SHD_INDEX
from .distill import train_student

# Settings that go into a run's JSON config for scripts/run_student.py.
STUDENT_CONFIG_SETTINGS = (
    "batch_size", "learning_rate", "weight_decay", "max_epochs", "patience", "min_delta",
    "temperature", "hard_label_weight", "num_workers",
)
# Settings that affect training results, and the short tag each adds to the run name.
# hard_label_weight is always included so distillation arms are unambiguous.
NAME_TAGS = (
    ("hard_label_weight", "hlw"),
    ("temperature", "t"),
    ("learning_rate", "lr"),
    ("batch_size", "bs"),
    ("weight_decay", "wd"),
    ("max_epochs", "ep"),
    ("patience", "pat"),
    ("min_delta", "md"),
)
ALWAYS_TAGGED = {"hard_label_weight"}


def train_student_defaults() -> dict:
    """Return the default values of train_student for every STUDENT_CONFIG_SETTINGS key."""
    params = inspect.signature(train_student).parameters
    return {name: params[name].default for name in STUDENT_CONFIG_SETTINGS}


def format_value(value: int | float | str) -> str:
    """Format a numeric setting compactly for run and group names."""
    if isinstance(value, bool) or isinstance(value, str):
        return str(value)
    return f"{value:g}"


def group_name_for(settings: dict, *, prefix: str = "student") -> str:
    """
    Name the W&B / experiment group for a Student setting (everything except the seed).

    Always includes hard_label_weight, plus any other hyperparameter that differs
    from train_student's defaults.
    """
    defaults = train_student_defaults()
    parts = [prefix]
    for name, tag in NAME_TAGS:
        value = settings.get(name, defaults[name])
        if name in ALWAYS_TAGGED or value != defaults[name]:
            parts.append(f"{tag}{format_value(value)}")
    return "_".join(parts)


def run_id_for(settings: dict, *, prefix: str = "student") -> str:
    """Name one Student run from its group name and seed."""
    return f"{group_name_for(settings, prefix=prefix)}_s{settings['seed']}"


def expand_runs(config: dict) -> list[dict]:
    """
    Turn a Student sweep config into one settings dictionary per run.

    Args:
        config: Has base (shared settings), grid (lists to combine), and optional
            extra_runs (overrides for single extra runs). Every run must provide seed
            (either in base, grid, or extra_runs), and all other keys must be valid
            STUDENT_CONFIG_SETTINGS.

    Returns:
        Deduplicated list of per-run settings dictionaries in grid order, then extra_runs.

    Raises:
        ValueError: When a run has an unknown setting or is missing seed.
    """
    allowed = set(STUDENT_CONFIG_SETTINGS) | {"seed"}
    base = config.get("base", {})
    grid = config.get("grid", {})
    combos = [dict(zip(grid, values)) for values in itertools.product(*grid.values())] if grid else [{}]
    runs, seen = [], set()
    for override in combos + list(config.get("extra_runs", [])):
        settings = {**base, **override}
        unknown = set(settings) - allowed
        if unknown:
            raise ValueError(f"Unknown Student sweep settings: {sorted(unknown)}. Allowed: {sorted(allowed)}")
        if "seed" not in settings or settings["seed"] is None:
            raise ValueError("Every Student sweep run needs a seed")
        key = tuple(sorted(settings.items()))
        if key not in seen:
            seen.add(key)
            runs.append(settings)
    return runs


def config_payload(settings: dict) -> dict:
    """Return the subset of settings accepted by scripts/run_student.py --config."""
    return {name: settings[name] for name in STUDENT_CONFIG_SETTINGS if name in settings}


def build_command(
    settings: dict,
    *,
    config_path: str | Path,
    run_id: str,
    group: str,
    teacher_run: str | Path,
    output_dir: str | Path,
    runs_root: str | Path,
    device: str = "cuda",
    data_dir: str | Path | None = None,
    wandb_project: str | None = None,
    wandb_entity: str | None = None,
    wandb_mode: str = "online",
    python: str = sys.executable,
) -> list[str]:
    """Build the subprocess command line for one scripts/run_student.py run."""
    script = Path(__file__).resolve().parents[2] / "scripts" / "run_student.py"
    command = [
        python, str(script),
        "--config", str(config_path),
        "--teacher-run", str(teacher_run),
        "--output-dir", str(output_dir),
        "--runs-root", str(runs_root),
        "--device", device,
        "--seed", str(settings["seed"]),
    ]
    if data_dir is not None:
        command += ["--data-dir", str(data_dir)]
    if wandb_project:
        command += [
            "--wandb-project", wandb_project,
            "--wandb-group", group,
            "--wandb-name", run_id,
            "--wandb-mode", wandb_mode,
        ]
        if wandb_entity:
            command += ["--wandb-entity", wandb_entity]
    return command


def check_teacher_run(teacher_run: str | Path) -> Path:
    """Check that the saved Teacher training prediction folder has all four run files."""
    folder = Path(teacher_run)
    required = ("predictions.npz", "metadata.csv", "manifest.json", "metrics.json")
    missing = [name for name in required if not (folder / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Teacher run folder {folder} is missing {missing}. "
            "Generate it first with scripts/run_teacher.py --score-splits train"
        )
    return folder


def collect_student_runs(
    checkpoints_dir: str | Path,
    *,
    runs_root: str | Path | None = None,
    prefix: str = "student",
) -> pd.DataFrame:
    """
    Collect aggregate metrics from every finished Student run under checkpoints_dir.

    Reads only history.json, training_config.json, and (when available) val metrics.json.
    """
    root = Path(checkpoints_dir)
    if not root.is_dir():
        return pd.DataFrame()
    rows = []
    for folder in sorted(root.iterdir()):
        history_path = folder / "history.json"
        config_path = folder / "training_config.json"
        if not (folder.is_dir() and history_path.is_file() and config_path.is_file()):
            continue
        history = json.loads(history_path.read_text())
        if not history:
            continue
        settings = json.loads(config_path.read_text())
        best = max(history, key=lambda record: record["val_shd_auc"])
        row = {
            "run_id": folder.name,
            "group": group_name_for(settings, prefix=prefix),
            "seed": settings.get("seed"),
            "hard_label_weight": settings.get("hard_label_weight"),
            "temperature": settings.get("temperature"),
            "learning_rate": settings.get("learning_rate"),
            "batch_size": settings.get("batch_size"),
            "best_val_shd_auroc": round(best["val_shd_auc"], 5),
            "best_val_mean_auroc": (
                round(best["val_mean_auroc"], 5) if best.get("val_mean_auroc") is not None else None
            ),
            "best_epoch": best["epoch"],
            "epochs_run": len(history),
            "total_minutes": round(sum(r.get("epoch_seconds", 0.0) for r in history) / 60.0, 2),
        }
        if runs_root is not None:
            metrics_path = Path(runs_root) / folder.name / "student" / "val" / "metrics.json"
            if metrics_path.is_file():
                metrics = json.loads(metrics_path.read_text())
                shd = metrics.get(LABEL_COLUMNS[SHD_INDEX], {})
                row["val_shd_brier"] = round(shd["brier"], 5) if shd.get("brier") is not None else None
        rows.append(row)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["best_val_shd_auroc", "run_id"], ascending=[False, True]).reset_index(drop=True)
