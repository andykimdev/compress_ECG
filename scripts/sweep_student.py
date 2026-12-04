#!/usr/bin/env python3
"""Run a sweep of Student distillation runs, each on its own idle GPU. Install first: pip install -e ."""

import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

from compress_ecg.student_sweep import (
    build_command, check_teacher_run, collect_student_runs, config_payload, expand_runs, group_name_for, run_id_for,
)
from compress_ecg.sweep import free_gpu_indices


def read_gpus() -> tuple[list[dict], set[str]]:
    """Read every GPU's memory and load, and the bus IDs of GPUs with a compute process."""
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,pci.bus_id,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
        text=True,
    )
    apps = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_bus_id", "--format=csv,noheader"], text=True)
    gpus = []
    for line in rows.strip().splitlines():
        index, bus_id, used, util = (field.strip() for field in line.split(","))
        gpus.append({"index": int(index), "bus_id": bus_id, "used_mib": int(used), "util": int(util)})
    return gpus, {line.strip() for line in apps.splitlines() if line.strip()}


def export_aggregate_results(
    checkpoints_dir: Path, runs_root: Path, export_dir: Path, run_ids: list[str],
) -> None:
    """Copy each finished run's aggregate JSONs (never checkpoints or patient predictions) into export_dir."""
    for run_id in run_ids:
        src_ckpt = checkpoints_dir / run_id
        history = src_ckpt / "history.json"
        train_cfg = src_ckpt / "training_config.json"
        val_metrics = runs_root / run_id / "student" / "val" / "metrics.json"
        if not (history.is_file() and train_cfg.is_file()):
            continue
        dest = export_dir / run_id
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copy2(history, dest / "history.json")
        shutil.copy2(train_cfg, dest / "training_config.json")
        if val_metrics.is_file():
            shutil.copy2(val_metrics, dest / "val_metrics.json")


def main(argv: list[str] | None = None) -> None:
    """
    Plan the runs of a Student sweep config and launch scripts/run_student.py on idle GPUs.

    Args:
        argv: Command line arguments without the program name. None reads them from sys.argv.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/student_sweep.json")
    parser.add_argument("--data-dir", help="Defaults to ECHONEXT_DIR, then data/echonext/1.1.1")
    parser.add_argument("--teacher-run", default="runs/teacher/train", help="Saved Teacher run on Training ECGs")
    parser.add_argument("--checkpoints-dir", default="checkpoints/student/sweep", help="One folder per run")
    parser.add_argument("--runs-root", default="runs/student_sweep", help="Private prediction files, one folder per run")
    parser.add_argument("--log-dir", default="runs/student_sweep_logs")
    parser.add_argument("--table", default="results/student/sweep_runs.csv", help="Aggregate scores CSV")
    parser.add_argument(
        "--export-results-dir",
        help="Optional folder (e.g. results/student) to copy aggregate history/config/val_metrics JSONs into",
    )
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu", "mps"))
    parser.add_argument("--max-parallel", type=int, help="Overrides the config")
    parser.add_argument("--poll-seconds", type=int, default=15)
    parser.add_argument("--give-up-minutes", type=int, default=120, help="Stop if no GPU frees up for this long")
    parser.add_argument("--wandb-project", help="Log to this W&B project. Without it nothing is logged")
    parser.add_argument("--wandb-entity", help="W&B team or user that owns the project")
    parser.add_argument("--wandb-mode", default="online", choices=("online", "offline"))
    parser.add_argument("--dry-run", action="store_true", help="Print the plan and idle GPUs, and start nothing")
    args = parser.parse_args(argv)

    config = json.loads(Path(args.config).read_text())
    prefix = config.get("prefix", "student")
    max_parallel = args.max_parallel or config.get("max_parallel", 1)
    checkpoints_dir = Path(args.checkpoints_dir)
    runs_root = Path(args.runs_root)
    log_dir = Path(args.log_dir)
    generated_configs_dir = log_dir / "configs"

    all_settings = expand_runs(config)
    all_run_ids = [run_id_for(settings, prefix=prefix) for settings in all_settings]
    pending = []
    for settings, run_id in zip(all_settings, all_run_ids):
        if (checkpoints_dir / run_id / "best_student.pt").exists():
            print(f"skip {run_id}: already recorded in {checkpoints_dir / run_id}")
        else:
            pending.append((settings, run_id))

    if pending:
        check_teacher_run(args.teacher_run)

    print(f"{len(pending)} runs, at most {max_parallel} at a time")
    if args.dry_run:
        for settings, run_id in pending:
            group = group_name_for(settings, prefix=prefix)
            cmd = build_command(
                settings,
                config_path=generated_configs_dir / f"{run_id}.json",
                run_id=run_id,
                group=group,
                teacher_run=args.teacher_run,
                output_dir=checkpoints_dir / run_id,
                runs_root=runs_root / run_id,
                device=args.device,
                data_dir=args.data_dir,
                wandb_project=args.wandb_project,
                wandb_entity=args.wandb_entity,
                wandb_mode=args.wandb_mode,
            )
            print(" ".join(cmd))
        if args.device == "cuda":
            try:
                gpus, busy = read_gpus()
                print("idle GPUs now:", free_gpu_indices(gpus, busy))
            except FileNotFoundError:
                print("nvidia-smi not found, so idle GPUs cannot be checked on this machine")
        return

    log_dir.mkdir(parents=True, exist_ok=True)
    generated_configs_dir.mkdir(parents=True, exist_ok=True)
    running, failed, idle_since = {}, [], time.time()
    next_slot = 0

    def launch(slot, gpu: int | None, settings: dict, run_id: str) -> None:
        group = group_name_for(settings, prefix=prefix)
        cfg_path = generated_configs_dir / f"{run_id}.json"
        cfg_path.write_text(json.dumps(config_payload(settings), indent=2) + "\n")
        command = build_command(
            settings,
            config_path=cfg_path,
            run_id=run_id,
            group=group,
            teacher_run=args.teacher_run,
            output_dir=checkpoints_dir / run_id,
            runs_root=runs_root / run_id,
            device=args.device,
            data_dir=args.data_dir,
            wandb_project=args.wandb_project,
            wandb_entity=args.wandb_entity,
            wandb_mode=args.wandb_mode,
        )
        env = os.environ.copy()
        if gpu is not None:
            env.update({"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": str(gpu)})
        with (log_dir / f"{run_id}.log").open("w") as log:
            process = subprocess.Popen(
                command, env=env, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
            )
        running[slot] = (process, run_id)
        where = f"GPU {gpu}" if gpu is not None else args.device
        print(f"{time.strftime('%H:%M:%S')} started {run_id} on {where}", flush=True)

    while pending or running:
        for slot, (process, run_id) in list(running.items()):
            code = process.poll()
            if code is not None:
                del running[slot]
                where = f"GPU {slot}" if args.device == "cuda" else args.device
                print(f"{time.strftime('%H:%M:%S')} {run_id} on {where} exited with code {code}", flush=True)
                if code != 0:
                    failed.append(run_id)
        if pending and len(running) < max_parallel:
            if args.device == "cuda":
                gpus, busy = read_gpus()
                for gpu in [g for g in free_gpu_indices(gpus, busy) if g not in running]:
                    if not pending or len(running) >= max_parallel:
                        break
                    settings, run_id = pending.pop(0)
                    launch(gpu, gpu, settings, run_id)
                    idle_since = time.time()
            else:
                while pending and len(running) < max_parallel:
                    settings, run_id = pending.pop(0)
                    launch(next_slot, None, settings, run_id)
                    next_slot += 1
                    idle_since = time.time()
        if running:
            idle_since = time.time()
        elif time.time() - idle_since > args.give_up_minutes * 60:
            print(f"No idle GPU for {args.give_up_minutes} minutes. Giving up on {len(pending)} runs", flush=True)
            break
        if pending or running:
            time.sleep(args.poll_seconds)

    if args.export_results_dir:
        export_aggregate_results(checkpoints_dir, runs_root, Path(args.export_results_dir), all_run_ids)

    table = collect_student_runs(checkpoints_dir, runs_root=runs_root, prefix=prefix)
    if not table.empty:
        Path(args.table).parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(args.table, index=False)
        print("\nPer-run results:")
        print(table.to_string(index=False))
        grouped = (
            table.groupby("group", sort=False)["best_val_shd_auroc"]
            .agg(["count", "mean", "std"])
            .round(5)
            .sort_values("mean", ascending=False)
        )
        print("\nPer-group SHD AUROC summary:")
        print(grouped.to_string())
    print("failed runs:", failed or "none")


if __name__ == "__main__":
    main()
