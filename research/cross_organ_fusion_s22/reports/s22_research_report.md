# Stage S22 — Cross-Organ Fusion, Dynamic Discourse Entity-State Binding & Official S11.1 Gate Closure Re-Audit

- **Stage / Protocol:** `S22` / `s22-cross-organ-fusion-v1`
- **Mode:** `real_external_benchmarks`
- **Honest Verdict:** `S22_PARTIAL_CLOSURE__HONEST_GATE_LEDGER_REPORTED`
- **Python / Platform:** `3.14.4` on `Windows-11-10.0.26300-SP0`
- **True Max OS Peak RSS / Peak Private Commit / Peak Tracemalloc:** `228.504 MB` / `217.926 MB` / `53.143 MB` (`< 256.0 MB`: `True`)
- **Production `.dcrystal` Vault Integrity:** `True` (`fc5adbee3e6adf640d65b67ebcc31dc65d77d235b71de90dc1abd33795de9fbc`)
- **AST & Python 3.11+ Stdlib Isolation:** `True` (`10` files scanned, `0` violations)
- **Reproduce:** `PYTHONHASHSEED=0 python -m research.cross_organ_fusion_s22.evaluation.run_s22_experiment`

## 1. WinoGrande-1267 Full `dev` Results (`0` `dev.jsonl` Tuning — Tuned Strictly on `train_xs`/`train_s`)

- **Overall Accuracy (`n=1267`):** `52.80%` `[49.88%, 55.49%]` (vs. Stage S16 `51.07%`)
- **Proper-Name Accuracy (`n=747`):** `52.48%` `[49.00%, 56.22%]` (vs. Stage S16 `48.59%`)
- **Common-Noun Accuracy (`n=520`):** `53.27%` `[49.23%, 57.12%]` (vs. Stage S16 `54.62%`)
- **Twin-Pair Consistency (`n=284` pairs):** `21.48%`

| Variant | Overall (`n=1267`) | 95% CI | Proper-Name (`n=747`) | Common-Noun (`n=520`) | Twin Consistency |
|---|---:|---|---:|---:|---:|
| `s22_full` | `52.80%` | `[49.88%, 55.49%]` | `52.48%` | `53.27%` | `21.48%` |
| `no_discourse_binder` | `49.17%` | `[46.49%, 51.85%]` | `48.59%` | `50.00%` | `1.41%` |
| `no_choice_delta` | `52.80%` | `[49.88%, 55.49%]` | `52.48%` | `53.27%` | `21.48%` |
| `no_cross_organ_kb` | `52.64%` | `[49.72%, 55.41%]` | `55.02%` | `49.23%` | `11.97%` |
| `no_s15_memory_hook` | `52.80%` | `[49.88%, 55.49%]` | `52.48%` | `53.27%` | `21.48%` |

## 2. Controlled Ablation Matrix on Frozen Stage S11.0 Open-World Splits (`hidden_eval`)

| Benchmark | Variant | Primary Score (95% CI) | Val Mirrored | Evidence F1 | Unans Recall | False Abstain | ECE |
|---|---|---:|---:|---:|---:|---:|---:|
| `balanced_copa` | `s22_full` | `64.34% [60.36%, 68.92%]` | `32.89%` | `82.17%` | `—` | `0.00%` | `0.0384` |
| `balanced_copa` | `no_discourse_binder` | `64.34% [60.36%, 68.92%]` | `32.89%` | `82.17%` | `—` | `0.00%` | `0.0384` |
| `balanced_copa` | `no_choice_delta` | `62.15% [57.77%, 65.94%]` | `20.13%` | `81.08%` | `—` | `0.00%` | `0.0810` |
| `balanced_copa` | `no_cross_organ_kb` | `49.40% [45.02%, 53.39%]` | `10.07%` | `74.70%` | `—` | `0.00%` | `0.0173` |
| `balanced_copa` | `no_s15_memory_hook` | `64.34% [60.36%, 68.92%]` | `32.89%` | `82.17%` | `—` | `0.00%` | `0.0384` |
| `squad_v2` | `s22_full` | `45.53% [41.58%, 49.91%]` | `—` | `66.67%` | `51.43%` | `22.86%` | `0.0878` |
| `squad_v2` | `no_discourse_binder` | `45.77% [41.82%, 50.38%]` | `—` | `66.19%` | `51.90%` | `23.33%` | `0.0739` |
| `squad_v2` | `no_choice_delta` | `45.53% [41.58%, 49.91%]` | `—` | `66.67%` | `51.43%` | `22.86%` | `0.0878` |
| `squad_v2` | `no_cross_organ_kb` | `45.77% [41.80%, 50.39%]` | `—` | `66.67%` | `51.90%` | `22.86%` | `0.0786` |
| `squad_v2` | `no_s15_memory_hook` | `45.53% [41.58%, 49.91%]` | `—` | `66.67%` | `51.43%` | `22.86%` | `0.0878` |
| `longmemeval` | `s22_full` | `32.97% [28.04%, 39.36%]` | `—` | `70.40%` | `35.71%` | `14.36%` | `0.1578` |
| `longmemeval` | `no_discourse_binder` | `32.97% [28.04%, 39.36%]` | `—` | `70.40%` | `35.71%` | `14.36%` | `0.1578` |
| `longmemeval` | `no_choice_delta` | `32.97% [28.04%, 39.36%]` | `—` | `70.40%` | `35.71%` | `14.36%` | `0.1578` |
| `longmemeval` | `no_cross_organ_kb` | `32.97% [28.04%, 39.36%]` | `—` | `70.40%` | `35.71%` | `14.36%` | `0.1578` |
| `longmemeval` | `no_s15_memory_hook` | `35.22% [29.59%, 41.56%]` | `—` | `75.17%` | `35.71%` | `8.51%` | `0.1681` |

## 3. Official Stage S11.1 Master Gate Re-Audit (`1/4` Gates, `16/22` Sub-Checks — Zero Gate Weakening)

### `S11_1_G1` (`3/4`) — `FAIL`
- [x] `beats_best_non_oracle_by_5pp`: `PASS`
- [x] `non_overlapping_bootstrap_ci95`: `PASS`
- [ ] `val_mirrored_pair_consistency_ge_50pct`: `FAIL`
- [x] `zero_manual_schemas`: `PASS`

### `S11_1_G2` (`4/7`) — `FAIL`
- [x] `answerable_f1_beats_best_baseline_by_5pp`: `PASS`
- [x] `overall_f1_beats_best_non_blanket_baseline_by_5pp`: `PASS`
- [ ] `overall_f1_beats_all_non_oracle_baselines_by_5pp`: `FAIL`
- [ ] `evidence_f1_ge_best_baseline`: `FAIL`
- [ ] `unanswerable_abstention_recall_ge_70pct`: `FAIL`
- [x] `answerable_false_abstention_le_30pct`: `PASS`
- [x] `ece_le_0_15`: `PASS`

### `S11_1_G3` (`2/4`) — `FAIL`
- [x] `primary_score_beats_best_non_oracle_by_5pp`: `PASS`
- [x] `cross_category_transfer_improved`: `PASS`
- [ ] `session_evidence_f1_ge_best_baseline`: `FAIL`
- [ ] `unanswerable_abs_recall_ge_60pct`: `FAIL`

### `S11_1_G4` (`7/7`) — `PASS`
- [x] `zero_gpu_llm_api_neural`: `PASS`
- [x] `zero_manual_domain_schemas`: `PASS`
- [x] `ast_isolation_passed`: `PASS`
- [x] `all_freeze_locks_enforced`: `PASS`
- [x] `zero_post_freeze_memory_writes`: `PASS`
- [x] `peak_tracemalloc_under_256mb`: `PASS`
- [x] `production_dcrystal_vault_untouched`: `PASS`

## 4. Full 500-Item `longmemeval_s_cleaned.json` (~48 Sessions/Item) Streaming Regression Check

- **All-500 Primary Score (S11.0 Metric):** `38.16%` `[34.21%, 42.05%]`
- **All-500 Cited Session Evidence F1 / Session Recall@K:** `71.15%` / `94.87%`
- **All-500 Unanswerable Abstention Recall (`n=30`):** `56.67%` (False Abstention: `10.43%`)
- **Held-Out 202-Item Slice Primary / Evidence F1 / Unans Recall:** `28.74%` / `63.48%` / `28.57%`

## 5. Per-Stage Memory Telemetry (`< 256.0 MB` Ceiling)

| Stage Process | Peak OS RSS (MB) | Peak Private Commit (MB) | Peak Tracemalloc (MB) |
|---|---:|---:|---:|
| `parent_orchestrator` | `140.328` | `129.711` | `53.143` |
| `winogrande` | `179.629` | `168.500` | `11.906` |
| `balanced_copa` | `228.504` | `217.926` | `10.729` |
| `squad_v2` | `171.305` | `160.746` | `3.949` |
| `longmemeval` | `166.879` | `155.512` | `9.214` |
| `longmemeval_500` | `216.105` | `207.695` | `52.398` |
