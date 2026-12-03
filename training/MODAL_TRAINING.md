# Mirror 7 — Modal V5 training pilot

This is a separate neural-parameter experiment. It does not modify the CPU-native
learning phases. The runner uses the existing `training/gpu_train.py` pipeline
and the V5 checkpoint format. It does **not** train the V6 specialist hub.

## 1. Install and authenticate Modal locally

```powershell
python -m pip install modal
modal setup
```

Use the Modal CLI already authenticated on your machine. Never paste Modal tokens
or credentials into chat or commit them to Git.

## 2. Upload your checkpoint and prepared dataset

The screenshot showed a local V5 checkpoint named
`mirror7_native_conversation_v5_ep5.best.pt` with 957,251 parameters. Upload that
file and a prepared Mirror `TrainingExample` JSONL dataset to the named volume:

```powershell
modal volume put mirror7-v5-training "C:\path\to\mirror7_native_conversation_v5_ep5.best.pt" checkpoints/mirror7_native_conversation_v5_ep5.best.pt
modal volume put mirror7-v5-training "C:\path\to\mirror_oasst2_curated_v1.jsonl" datasets/mirror_oasst2_curated_v1.jsonl
```

The dataset must use the repository's canonical training schema and contain
separate `train` and `validation` splits. Do not upload raw Hugging Face files
without converting and validating them first.

## 3. Run audit first — no GPU charge

From the repository root:

```powershell
modal run training/modal_train.py
```

The default mode is `audit`. It checks the checkpoint state dictionary, actual
parameter count, dataset schema, split isolation and fingerprints. It does not
allocate a GPU or start training.

## 4. Start a small pilot only after AUDIT_PASS

```powershell
modal run training/modal_train.py --mode train --epochs 1 --learning-rate 0.00003 --max-runtime-minutes 20
```

The pilot uses a T4, a low learning rate, batch size 8 with gradient accumulation,
and writes new checkpoints under `runs/v5-python-security-pilot/`. It never
overwrites the uploaded source checkpoint. The remote function has a 45-minute
hard timeout; the default subprocess limit is 20 minutes.

## 5. Check outputs

```powershell
modal volume ls mirror7-v5-training
modal volume get mirror7-v5-training runs/v5-python-security-pilot ./mirror7-v5-pilot
```

Modal billing is controlled by the account and resource usage, not by this script.
Check the Modal dashboard before and after each run. This initial runner is a
V5 pilot only; V6 specialist training needs a separate verified loader and
checkpoint-specific pipeline.
