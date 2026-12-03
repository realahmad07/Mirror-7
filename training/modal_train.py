"""Remote GitHub Actions -> Modal runner for Mirror 7 V5 fine-tuning.

GitHub Actions checks out this repository and deploys this file to Modal.
No Mirror repository clone or checkout is needed on the user's Windows machine.
The default mode validates the dataset and checkpoint presence without GPU use.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import modal

APP_NAME = "mirror7-v5-modal-training"
VOLUME_NAME = "mirror7-v5-training"
MOUNT = Path("/mnt/mirror7")
PROJECT = Path("/root/Mirror-7")

volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch>=2.0", "tqdm>=4.66", "cryptography>=42.0")
    .add_local_dir(
        "training",
        remote_path=str(PROJECT / "training"),
        ignore=["data/**", "**/*.pt", "**/*.pth", "**/*.dcrystal"],
    )
)
app = modal.App(APP_NAME)


def _safe_volume_path(relative_path: str) -> Path:
    path = (MOUNT / relative_path).resolve()
    if not path.is_relative_to(MOUNT):
        raise ValueError("Volume paths must stay inside the Mirror 7 volume.")
    return path


@app.function(image=image, volumes={str(MOUNT): volume}, timeout=900, cpu=2)
def audit_remote(checkpoint_rel: str, dataset_rel: str) -> dict:
    from training.dataset import load_jsonl, summarize, validate_split_isolation

    dataset = _safe_volume_path(dataset_rel)
    if not dataset.is_file():
        raise FileNotFoundError(f"Dataset missing from Modal Volume: {dataset}")

    examples = load_jsonl(dataset)
    validate_split_isolation(examples)
    summary = summarize(examples)
    splits = summary.get("splits", {})
    if not splits.get("train") or not splits.get("validation"):
        raise ValueError(f"Dataset needs train and validation splits; found {splits}")

    checkpoint = _safe_volume_path(checkpoint_rel)
    result = {
        "status": "DATASET_READY_CHECKPOINT_MISSING" if not checkpoint.is_file() else "DATASET_READY_CHECKPOINT_PRESENT",
        "checkpoint": str(checkpoint),
        "checkpoint_present": checkpoint.is_file(),
        "dataset": str(dataset),
        "dataset_summary": summary,
        "gpu_training_started": False,
    }
    if checkpoint.is_file():
        import torch
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        state = payload.get("state_dict") if isinstance(payload, dict) else None
        if not isinstance(state, dict) or not state:
            raise ValueError("Checkpoint has no usable state_dict; refusing to train.")
        result["parameters_from_state_dict"] = sum(
            int(t.numel()) for t in state.values() if hasattr(t, "numel")
        )
        result["checkpoint_format"] = payload.get("format")
        result["checkpoint_metadata"] = payload.get("metadata", {})

    print(json.dumps(result, indent=2, default=str))
    return result


@app.function(
    image=image,
    gpu="T4",
    volumes={str(MOUNT): volume},
    timeout=2700,
    cpu=4,
    memory=16384,
    max_containers=1,
)
def train_remote(
    checkpoint_rel: str,
    dataset_rel: str,
    epochs: int,
    learning_rate: float,
    max_runtime_minutes: int,
) -> dict:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Modal GPU was requested but CUDA is unavailable.")
    if not 1 <= epochs <= 2:
        raise ValueError("Initial safe run is limited to 1–2 epochs.")
    if not 1 <= max_runtime_minutes <= 40:
        raise ValueError("Runtime limit must be between 1 and 40 minutes.")
    if not 1e-6 <= learning_rate <= 1e-4:
        raise ValueError("Initial fine-tuning LR must be between 1e-6 and 1e-4.")

    checkpoint = _safe_volume_path(checkpoint_rel)
    dataset = _safe_volume_path(dataset_rel)
    if not checkpoint.is_file() or not dataset.is_file():
        raise FileNotFoundError("Checkpoint or dataset is missing from the Modal Volume.")

    output_dir = MOUNT / "runs" / "v5-python-security-pilot"
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / "mirror7_v5_modal_pilot.pt"
    command = [
        sys.executable, "-m", "training.gpu_train",
        "--dataset", str(dataset),
        "--output", str(output),
        "--resume", str(checkpoint),
        "--epochs", str(epochs),
        "--batch-size", "8",
        "--grad-accum", "4",
        "--lr", str(learning_rate),
        "--max-bytes", "512",
        "--device", "cuda",
        "--save-every-steps", "25",
        "--val-subset-size", "200",
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(PROJECT) + os.pathsep + env.get("PYTHONPATH", "")
    os.chdir(PROJECT)
    print("GPU:", torch.cuda.get_device_name(0))
    print("VRAM_GB:", round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2))
    print("COMMAND:", " ".join(command))
    completed = subprocess.run(
        command, cwd=PROJECT, env=env, check=False, timeout=max_runtime_minutes * 60
    )
    volume.commit()
    if completed.returncode != 0:
        raise RuntimeError(f"Training exited with code {completed.returncode}")

    result = {
        "status": "TRAINING_COMPLETED",
        "gpu": torch.cuda.get_device_name(0),
        "output": str(output),
        "best_output": str(output_dir / "mirror7_v5_modal_pilot.best.pt"),
        "max_runtime_minutes": max_runtime_minutes,
        "epochs": epochs,
        "learning_rate": learning_rate,
    }
    print(json.dumps(result, indent=2))
    return result


@app.local_entrypoint()
def main(
    mode: str = "audit",
    checkpoint: str = "checkpoints/mirror7_native_conversation_v5_ep5.best.pt",
    dataset: str = "datasets/mirror_oasst2_curated_v1.jsonl",
    epochs: int = 1,
    learning_rate: float = 3e-5,
    max_runtime_minutes: int = 20,
):
    if mode == "audit":
        print("Running remote dataset/checkpoint audit. No GPU will be allocated.")
        result = audit_remote.remote(checkpoint, dataset)
    elif mode == "train":
        print("Starting explicitly requested, time-bounded T4 training pilot.")
        result = train_remote.remote(
            checkpoint, dataset, epochs, learning_rate, max_runtime_minutes
        )
    else:
        raise ValueError("mode must be 'audit' or 'train'")
    print(json.dumps(result, indent=2, default=str))
