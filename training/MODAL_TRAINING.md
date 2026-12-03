# Mirror 7 — remote Modal training

This workflow lets GitHub Actions check out the latest `main` branch and deploy
`training/modal_train.py` to Modal. The user's Windows machine does not need a
Mirror repository clone or local training files.

## One-time GitHub setup

In GitHub repository Settings → Secrets and variables → Actions, add:
- `MODAL_TOKEN_ID`: the token ID from the Modal token settings
- `MODAL_TOKEN_SECRET`: the matching token secret

Do not put either value in the repository, workflow YAML, or chat.

## Dataset

The dataset is already stored in the Modal Volume at
`datasets/mirror_oasst2_curated_v1.jsonl`. The audit validates the canonical
Mirror JSONL schema, split isolation, and presence of train and validation rows.
It uses no GPU.

## Checkpoint

The runner defaults to
`checkpoints/mirror7_native_conversation_v5_ep5.best.pt` in the same Modal
Volume. A checkpoint must be uploaded to that exact path before training.
The repository's Google Drive manifest lists several V5 and V6 checkpoint
artifacts, but a manifest entry is not the checkpoint binary itself. This V5
runner must not be pointed at a V6 checkpoint until V6 architecture and loader
compatibility are independently verified.

## Run from GitHub — no local repo

Open Actions → Mirror V5 Modal Training → Run workflow.
- Choose `audit` first. This does not allocate a GPU and reports whether the
  dataset and checkpoint are present.
- Choose `train` only after audit confirms the checkpoint is present and valid.
  The pilot is limited to 1–2 epochs, T4, and at most 40 minutes.

Outputs are written to the persistent Modal Volume under
`runs/v5-python-security-pilot/`. Check Modal usage/billing before and after
each training run.
