# Stage S11.1 Raw-Observation Open-World Learning — Reproducible Results & Gate Ledger

- **Stage / Protocol:** `S11.1` / `s11.1-raw-observation-learning-v1`
- **Honest Verdict:** `S11_1_PARTIAL_PROGRESS__PREREGISTERED_GATES_NOT_ALL_PASSED`
- **S11.1 Complete (All 4 Preregistered Gates Passed):** `False` (`1/4` gates passed)
- **Reproduce:** `PYTHONHASHSEED=0 python -m research.open_world.evaluation.run_s11_1_experiment`

## 1. Full S11.1 Learner vs. Six Controlled Ablations (Hidden Evaluation Splits)

| Benchmark | Variant | Primary Score (95% CI) | Val Mirr | Evid F1 | Unans Rec | False Abs | ECE | SHARD Cands/Q | CPU ms/item | Peak RAM (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `balanced_copa` | `s11_1_full` | `54.38% [50.2,58.8]` | `20.81%` | `77.19%` | `—` | `0.00%` | `0.0316` | `50.25` | `2.303` | `60.962` |
| `balanced_copa` | `A1_no_evidence_grounding_verifier` | `54.38% [50.2,58.8]` | `20.81%` | `77.19%` | `—` | `0.00%` | `0.0316` | `50.25` | `3.330` | `60.945` |
| `balanced_copa` | `A2_no_bitemporal_supersession` | `54.38% [50.2,58.8]` | `20.81%` | `77.19%` | `—` | `0.00%` | `0.0316` | `50.25` | `2.615` | `60.943` |
| `balanced_copa` | `A3_no_asymmetric_causal_lift` | `53.98% [49.2,58.4]` | `20.13%` | `76.99%` | `—` | `0.00%` | `0.0223` | `50.25` | `1.992` | `60.943` |
| `balanced_copa` | `A4_no_capability_anti_unification` | `54.38% [50.2,58.8]` | `20.81%` | `77.19%` | `—` | `0.00%` | `0.0316` | `110.95` | `4.077` | `60.956` |
| `balanced_copa` | `A5_no_shard_lsh_indexing` | `54.38% [50.2,58.8]` | `20.81%` | `77.19%` | `—` | `0.00%` | `0.0316` | `362.00` | `4.140` | `60.943` |
| `balanced_copa` | `A6_no_abstention_gate` | `54.38% [50.2,58.8]` | `20.81%` | `77.19%` | `—` | `0.00%` | `0.0316` | `50.25` | `2.490` | `60.943` |
| `squad_v2` | `s11_1_full` | `30.14% [25.7,33.8]` | `—` | `81.27%` | `22.86%` | `3.81%` | `0.0546` | `9.87` | `3.609` | `2.405` |
| `squad_v2` | `A1_no_evidence_grounding_verifier` | `26.45% [21.8,29.9]` | `—` | `79.52%` | `16.19%` | `8.57%` | `0.0540` | `9.87` | `3.013` | `2.430` |
| `squad_v2` | `A2_no_bitemporal_supersession` | `30.14% [25.7,33.8]` | `—` | `81.27%` | `22.86%` | `3.81%` | `0.0546` | `9.87` | `3.534` | `2.400` |
| `squad_v2` | `A3_no_asymmetric_causal_lift` | `30.14% [25.7,33.8]` | `—` | `81.27%` | `22.86%` | `3.81%` | `0.0546` | `9.87` | `4.130` | `2.399` |
| `squad_v2` | `A4_no_capability_anti_unification` | `29.00% [24.6,32.4]` | `—` | `81.27%` | `23.33%` | `3.81%` | `0.0712` | `193.54` | `4.576` | `2.751` |
| `squad_v2` | `A5_no_shard_lsh_indexing` | `30.14% [25.7,33.8]` | `—` | `81.27%` | `22.86%` | `3.81%` | `0.0546` | `10.00` | `3.534` | `2.399` |
| `squad_v2` | `A6_no_abstention_gate` | `19.13% [15.7,22.3]` | `—` | `83.37%` | `0.00%` | `0.00%` | `0.0357` | `9.87` | `3.646` | `2.400` |
| `longmemeval` | `s11_1_full` | `25.36% [18.9,31.1]` | `—` | `60.72%` | `64.29%` | `27.66%` | `0.0436` | `16.46` | `97.076` | `11.642` |
| `longmemeval` | `A1_no_evidence_grounding_verifier` | `23.36% [15.8,28.8]` | `—` | `73.75%` | `21.43%` | `14.36%` | `0.0357` | `16.46` | `91.894` | `11.675` |
| `longmemeval` | `A2_no_bitemporal_supersession` | `19.11% [14.1,24.3]` | `—` | `46.09%` | `64.29%` | `39.89%` | `0.0173` | `16.46` | `227.877` | `11.644` |
| `longmemeval` | `A3_no_asymmetric_causal_lift` | `25.36% [18.9,31.1]` | `—` | `60.72%` | `64.29%` | `27.66%` | `0.0436` | `16.46` | `162.516` | `11.644` |
| `longmemeval` | `A4_no_capability_anti_unification` | `23.75% [17.4,29.9]` | `—` | `60.72%` | `64.29%` | `27.66%` | `0.0255` | `141.56` | `145.266` | `11.873` |
| `longmemeval` | `A5_no_shard_lsh_indexing` | `25.36% [18.9,31.1]` | `—` | `60.72%` | `64.29%` | `27.66%` | `0.0436` | `18.00` | `138.769` | `11.643` |
| `longmemeval` | `A6_no_abstention_gate` | `23.34% [16.0,27.8]` | `—` | `81.29%` | `0.00%` | `0.00%` | `0.0404` | `16.46` | `153.079` | `11.642` |

## 2. Preregistered S11.1 Gate Evaluation (Zero Gate Weakening)

### `S11_1_G1` — `FAIL`
- [x] `beats_best_non_oracle_by_5pp`: `PASS`
- [ ] `non_overlapping_bootstrap_ci95`: `FAIL`
- [ ] `val_mirrored_pair_consistency_ge_50pct`: `FAIL`
- [x] `zero_manual_schemas`: `PASS`

### `S11_1_G2` — `FAIL`
- [x] `answerable_f1_beats_best_baseline_by_5pp`: `PASS`
- [ ] `overall_f1_beats_best_non_blanket_baseline_by_5pp`: `FAIL`
- [ ] `overall_f1_beats_all_non_oracle_baselines_by_5pp`: `FAIL`
- [x] `evidence_f1_ge_best_baseline`: `PASS`
- [ ] `unanswerable_abstention_recall_ge_70pct`: `FAIL`
- [x] `answerable_false_abstention_le_30pct`: `PASS`
- [x] `ece_le_0_15`: `PASS`

### `S11_1_G3` — `FAIL`
- [x] `primary_score_beats_best_non_oracle_by_5pp`: `PASS`
- [x] `cross_category_transfer_improved`: `PASS`
- [ ] `session_evidence_f1_ge_best_baseline`: `FAIL`
- [x] `unanswerable_abs_recall_ge_60pct`: `PASS`

### `S11_1_G4` — `PASS`
- [x] `zero_gpu_llm_api_neural`: `PASS`
- [x] `zero_manual_domain_schemas`: `PASS`
- [x] `ast_isolation_passed`: `PASS`
- [x] `all_freeze_locks_enforced`: `PASS`
- [x] `zero_post_freeze_memory_writes`: `PASS`
- [x] `peak_tracemalloc_under_256mb`: `PASS`
- [x] `production_dcrystal_vault_untouched`: `PASS`

## 3. Unseen-Combination & Stage 9 Rollback Probe Suite

- [x] `unseen_bitemporal_supersession_latest_and_historical`: `PASS`
- [x] `unseen_contradictory_observation_marked_contested_and_abstained`: `PASS`
- [x] `unseen_executable_date_arithmetic`: `PASS`
- [x] `unseen_adversarial_antonym_and_entity_swap_abstention`: `PASS`
- [x] `stage9_poison_quarantine_and_non_destructive_rollback`: `PASS`
- [x] `unseen_utf8_nonlatin_and_multichoice_causal_robustness`: `PASS`
