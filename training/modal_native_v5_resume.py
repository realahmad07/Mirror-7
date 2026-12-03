"""Safe Modal continuation runner for Mirror's own Native Conversation V5 checkpoint.

This runner clones the public Mirror-7 main branch inside the Modal container.
It never downloads or imports another model's weights. It refuses to train unless
the checkpoint loads strictly and its recorded dataset fingerprint matches the
exact curated dataset in the mounted Modal Volume.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import modal

APP_NAME = "mirror7-native-v5-resume"
VOLUME_NAME = "mirror7-v5-training"
REPO_URL = "https://github.com/realahmad07/Mirror-7.git"
REPO_DIR = "/opt/Mirror-7"
DATASET = Path("/data/datasets/mirror_oasst2_curated_v1.jsonl")
CHECKPOINT = Path("/data/checkpoints/mirror7_native_v5.best.pt")
OUTPUT = Path("/data/checkpoints/mirror7_native_v5_resume_1ep.pt")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install("torch==2.6.0", "numpy")
    .run_commands(
        f"git clone --depth 1 --branch main {REPO_URL} {REPO_DIR}"
    )
)
volume = modal.Volume.from_name(VOLUME_NAME)
app = modal.App(APP_NAME)


@app.function(
    image=image,
    gpu="T4",
    timeout=7200,
    volumes={"/data": volume},
)
def train_native_v5_resume() -> dict:
    sys.path.insert(0, REPO_DIR)

    from training.dataset import load_jsonl, summarize, validate_split_isolation
    from training.native_conversation_v5 import load_checkpoint

    if not DATASET.is_file():
        raise FileNotFoundError(
            f"Dataset missing from Modal Volume: {DATASET}. "
            "Upload mirror_oasst2_curated_v1.jsonl to datasets/ first."
        )
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(
            f"Native V5 checkpoint missing from Modal Volume: {CHECKPOINT}. "
            "Upload mirror7_native_v5.best.pt to checkpoints/ first."
        )

    # Validate data schema, unique IDs, split isolation and exact checkpoint lineage.
    examples = load_jsonl(DATASET)
    validate_split_isolation(examples)
    data_summary = summarize(examples)

    import torch

    payload = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    recorded_fingerprint = payload.get("metadata", {}).get("dataset_fingerprint")
    if not recorded_fingerprint:
        audit = {
            "status": "blocked_missing_dataset_fingerprint",
            "training_started": False,
            "reason": "Checkpoint metadata does not record dataset_fingerprint.",
            "checkpoint": str(CHECKPOINT),
            "checkpoint_metadata": payload.get("metadata", {}),
            "checkpoint_top_level_keys": sorted(payload.keys()),
            "dataset_summary": data_summary,
            "next_step": "Verify checkpoint training history/source dataset before authorizing continuation. No weights were changed.",
        }
        print(json.dumps(audit, indent=2, default=str))
        return audit
    if recorded_fingerprint != data_summary["fingerprint"]:
        raise RuntimeError(
            "Dataset/checkpoint fingerprint mismatch. "
            f"checkpoint={recorded_fingerprint}; dataset={data_summary['fingerprint']}. "
            "No training was started."
        )

    # Strict state-dict load is the architecture compatibility gate.
    model, loaded = load_checkpoint(str(CHECKPOINT), device="cpu")
    actual_params = sum(p.numel() for p in model.parameters())
    recorded_params = int(loaded.get("parameter_count", -1))
    if recorded_params != actual_params:
        raise RuntimeError(
            f"Parameter-count mismatch: checkpoint={recorded_params:,}, "
            f"loaded architecture={actual_params:,}. No training was started."
        )

    # Preserve the original checkpoint; write a separate one-epoch continuation.
    command = [
        sys.executable,
        "-m",
        "training.native_conversation_v5",
        "--dataset", str(DATASET),
        "--resume", str(CHECKPOINT),
        "--output", str(OUTPUT),
        "--epochs", "1",
        "--batch-size", "16",
        "--lr", "0.00005",
        "--weight-decay", "0.01",
        "--grad-clip", "1.0",
    ]
    subprocess.run(command, cwd=REPO_DIR, check=True)
    if not OUTPUT.is_file():
        raise RuntimeError("Training process returned without producing the output checkpoint.")

    # The current V5 CLI omits dataset lineage from its saved metadata. Restore it
    # explicitly so the continuation remains auditable and safely resumable.
    output_payload = torch.load(OUTPUT, map_location="cpu", weights_only=False)
    output_metadata = dict(output_payload.get("metadata", {}))
    output_metadata["dataset_fingerprint"] = data_summary["fingerprint"]
    output_metadata["dataset_summary"] = data_summary
    output_metadata["continued_from"] = CHECKPOINT.name
    output_metadata["continuation_epochs"] = 1
    output_payload["metadata"] = output_metadata
    torch.save(output_payload, OUTPUT)

    # Verify the newly written checkpoint before committing the Volume snapshot.
    continued_model, continued_payload = load_checkpoint(str(OUTPUT), device="cpu")
    continued_params = sum(p.numel() for p in continued_model.parameters())
    if continued_params != actual_params:
        raise RuntimeError(
            f"Output parameter-count mismatch: expected {actual_params:,}, "
            f"got {continued_params:,}. Volume will not be committed."
        )
    if continued_payload.get("metadata", {}).get("dataset_fingerprint") != data_summary["fingerprint"]:
        raise RuntimeError("Output checkpoint lost dataset lineage; Volume will not be committed.")

    result = {
        "status": "completed",
        "training_started": True,
        "repo": REPO_URL,
        "dataset": str(DATASET),
        "dataset_summary": data_summary,
        "checkpoint_input": str(CHECKPOINT),
        "checkpoint_output": str(OUTPUT),
        "parameters": actual_params,
        "output_parameters": continued_params,
        "starting_epoch_count": len(loaded.get("history", [])),
        "new_epochs": 1,
        "learning_rate": 5e-5,
        "gpu": "T4",
        "original_checkpoint_preserved": True,
    }
    volume.commit()
    print(json.dumps(result, indent=2))
    return result


@app.local_entrypoint()
def main():
    result = train_native_v5_resume.remote()
    print(json.dumps(result, indent=2))
