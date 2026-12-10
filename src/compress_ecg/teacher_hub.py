"""
Download and load the best fine-tuned Teacher checkpoint from Hugging Face.

Purpose:
- Read the current best Teacher metadata from results/teacher/best_teacher.json.
- Download and SHA-256 verify best.pt from the private Hugging Face repo.
- Ensure the public ECG-FM pretrained weights and fairseq-signals are ready.
- Return a frozen Teacher model in the shared call format via load_best_teacher.

Special Notes:
- Keeps Hugging Face download and environment checks out of notebooks.
- The Teacher checkpoint is private under the EchoNext data use agreement; never commit it.
"""

from __future__ import annotations

from getpass import getpass
import importlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from torch import nn

from .predictions import sha256_file
from .teacher import load_frozen_teacher

REPO_ROOT = Path(__file__).resolve().parents[2]
BEST_TEACHER_RELPATH = Path("results/teacher/best_teacher.json")
ECG_FM_PRETRAINED_RELPATH = Path("checkpoints/pretrained/ecg_fm/mimic_iv_ecg_physionet_pretrained.pt")
FAIRSEQ_SIGNALS_SPEC = (
    "fairseq-signals @ git+https://github.com/Jwoo5/fairseq-signals"
    "@f8f0ff1c788a82c2059cb452cd5462898867489e"
)


def _resolve_repo_root(repo_dir: str | Path | None) -> Path:
    return Path(repo_dir).expanduser().resolve() if repo_dir is not None else REPO_ROOT


def read_best_teacher_record(repo_dir: str | Path | None = None) -> dict:
    """
    Read the current best Teacher record from results/teacher/best_teacher.json.

    Args:
        repo_dir: Repository root. Defaults to the installed package's repo root.

    Returns:
        The parsed JSON dictionary containing name, checkpoint, sha256, and huggingface info.

    Raises:
        FileNotFoundError: When best_teacher.json does not exist.
        ValueError: When required fields are missing from best_teacher.json.
    """
    record_path = _resolve_repo_root(repo_dir) / BEST_TEACHER_RELPATH
    if not record_path.is_file():
        raise FileNotFoundError(f"Missing best Teacher record at {record_path}")
    record = json.loads(record_path.read_text())
    required = {"name", "checkpoint", "sha256", "huggingface"}
    missing = required - set(record)
    if missing:
        raise ValueError(f"{record_path} is missing required fields: {sorted(missing)}")
    return record


def resolve_hf_token(token: str | None = None, *, repo_id: str = "compress-ecg/teacher") -> str:
    """
    Resolve a Hugging Face read token from explicit input, environment, Colab Secrets,
    saved CLI login, or interactive prompt.
    """
    resolved = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not resolved and ("COLAB_RELEASE_TAG" in os.environ or "google.colab" in sys.modules):
        try:
            from google.colab import userdata

            resolved = userdata.get("HF_TOKEN")
        except Exception:
            resolved = None
    if not resolved:
        from huggingface_hub import get_token

        resolved = get_token()
    if not resolved:
        resolved = getpass(f"Enter Hugging Face read token (for {repo_id}): ")
    if not resolved or not resolved.strip():
        raise ValueError(f"A Hugging Face read token is required to download {repo_id}.")
    return resolved.strip()


def _ensure_huggingface_hub(*, install: bool = True) -> None:
    if importlib.util.find_spec("huggingface_hub") is not None:
        return
    if not install:
        raise ImportError("huggingface_hub is required to download the Teacher. Run: pip install -U huggingface_hub")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "huggingface_hub"], check=True)
    importlib.invalidate_caches()


def download_best_teacher(
    *, repo_dir: str | Path | None = None, token: str | None = None, install_hf_hub: bool = True,
) -> Path:
    """
    Ensure the best fine-tuned Teacher checkpoint is downloaded locally and verified by SHA-256.

    Args:
        repo_dir: Repository root. Defaults to this repository.
        token: Optional Hugging Face read token. Resolved automatically when omitted.
        install_hf_hub: Install huggingface_hub via pip if missing.

    Returns:
        Path to the verified Teacher best.pt checkpoint.
    """
    root = _resolve_repo_root(repo_dir)
    record = read_best_teacher_record(root)
    checkpoint_path = root / record["checkpoint"]
    expected_sha256 = record["sha256"]

    if checkpoint_path.is_file() and sha256_file(checkpoint_path) == expected_sha256:
        print(f"Using verified Teacher checkpoint: {checkpoint_path}")
        return checkpoint_path

    _ensure_huggingface_hub(install=install_hf_hub)
    from huggingface_hub import hf_hub_download

    hf_info = record["huggingface"]
    repo_id = hf_info["repo"]
    filename = hf_info["file"]
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {filename} from Hugging Face repo {repo_id}...")
    downloaded = Path(
        hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            revision=hf_info.get("commit"),
            local_dir=str(checkpoint_path.parent),
            token=resolve_hf_token(token, repo_id=repo_id),
        )
    )
    if downloaded.resolve() != checkpoint_path.resolve():
        shutil.copy2(downloaded, checkpoint_path)

    actual_sha256 = sha256_file(checkpoint_path)
    if actual_sha256 != expected_sha256:
        raise ValueError(
            f"Teacher checkpoint SHA-256 mismatch: expected {expected_sha256}, got {actual_sha256}"
        )
    print("Teacher checkpoint downloaded and verified.")
    return checkpoint_path


def ensure_ecg_fm_pretrained(repo_dir: str | Path | None = None) -> Path:
    """
    Ensure the public pretrained ECG-FM checkpoint is present, downloading it via
    scripts/download_weights.sh if missing.
    """
    root = _resolve_repo_root(repo_dir)
    pretrained_path = root / ECG_FM_PRETRAINED_RELPATH
    if not pretrained_path.is_file():
        subprocess.run(["bash", "scripts/download_weights.sh"], cwd=root, check=True)
    if not pretrained_path.is_file():
        raise FileNotFoundError(f"Missing ECG-FM pretrained checkpoint at {pretrained_path}")
    return pretrained_path


def ensure_fairseq_signals(*, install: bool = True) -> None:
    """Ensure fairseq-signals is available to instantiate ECG-FM."""
    if importlib.util.find_spec("fairseq_signals") is not None:
        return
    if not install:
        raise ImportError("Loading ECG-FM needs fairseq-signals. See Teacher setup in the README.")
    print("Installing fairseq-signals and compatible transformers for ECG-FM...")
    try:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "transformers>=4.19,<4.50", FAIRSEQ_SIGNALS_SPEC],
            check=True,
        )
        importlib.invalidate_caches()
    except subprocess.CalledProcessError as error:
        raise RuntimeError(
            "Could not install fairseq-signals in this Python environment "
            f"(Python {sys.version_info.major}.{sys.version_info.minor}). "
            "Loading ECG-FM needs Python 3.10 with transformers>=4.19,<4.50 (see README Teacher setup), "
            "or pre-generate runs/teacher/train with scripts/run_teacher.py and set TEACHER_DIR."
        ) from error


def load_best_teacher(
    *, repo_dir: str | Path | None = None, device: str = "cpu",
    token: str | None = None, install_deps: bool = True,
) -> nn.Module:
    """
    Download (if needed) and load the best fine-tuned Teacher in frozen evaluation mode.

    Args:
        repo_dir: Repository root. Defaults to this repository.
        device: Where the model is placed (cpu, cuda, or mps).
        token: Optional Hugging Face read token. Resolved automatically when omitted.
        install_deps: Whether to auto-install huggingface_hub / fairseq-signals if missing.

    Returns:
        The frozen Teacher model in the shared call format: logits = model(waveform, tabular).
    """
    checkpoint_path = download_best_teacher(repo_dir=repo_dir, token=token, install_hf_hub=install_deps)
    pretrained_path = ensure_ecg_fm_pretrained(repo_dir=repo_dir)
    ensure_fairseq_signals(install=install_deps)
    return load_frozen_teacher(checkpoint_path, pretrained_path=pretrained_path, device=device)
