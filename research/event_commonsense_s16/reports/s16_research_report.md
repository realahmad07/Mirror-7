# Stage S16: Quotient Event-State Commonsense KB + Contrastive Latent-Fluent ITL — Reproducible Results

- **Stage / Protocol:** `S16` / `s16-quotient-event-commonsense-v1`
- **Mode:** `real_open_kbs_full_splits`
- **Verdict:** `S16_PREREGISTERED_GATES_PARTIAL` (`7/10` gates passed)
- **Memory Footprint:** `eval_peak_tracemalloc_mb = 53.812 MB`, `os_peak_rss_mb = 475.574 MB`, `os_peak_private_commit_mb = 267.5 MB`
- **Elapsed Wall Time:** `1381.757s`
- **Reproduce:** `PYTHONHASHSEED=0 python -m research.event_commonsense_s16.run_s16_experiment --no-download`

## 1. Frozen S11.0 Balanced COPA (`val = 300`, `hidden_eval = 502`)

| Variant | Hidden Acc | Hidden 95% CI (S11.0 / 1000-boot) | Val Acc | Val Mirr Consistency | Val Mirr 95% CI | Delta vs Full (Hidden) | ECE | ms/item |
|---|---:|---|---:|---:|---|---:|---:|---:|
| `full` | `64.74%` | `[60.36%, 68.92%]` / `[60.36%, 68.73%]` | `61.00%` | `29.53%` | `[22.82%, 36.91%]` | — | `0.0871` | `115.16` |
| `no_event_kb` | `51.59%` | `[47.61%, 55.98%]` / `[47.41%, 56.18%]` | `50.67%` | `15.44%` | `[10.07%, 21.48%]` | `+13.15pp [+8.37, +18.13]` | `0.0967` | `12.68` |
| `no_latent_fluents` | `67.13%` | `[62.35%, 70.92%]` / `[62.95%, 71.31%]` | `61.00%` | `27.52%` | `[20.13%, 34.90%]` | `-2.39pp [-5.78, +1.39]` | `0.1004` | `105.89` |
| `no_infinigram` | `63.55%` | `[58.96%, 67.73%]` / `[59.56%, 67.73%]` | `61.67%` | `30.20%` | `[22.82%, 37.58%]` | `+1.20pp [-1.79, +4.58]` | `0.0898` | `124.37` |
| `no_prior_debiasing` | `56.77%` | `[52.79%, 60.76%]` / `[52.39%, 61.35%]` | `57.33%` | `20.13%` | `[14.09%, 26.17%]` | `+7.97pp [+3.59, +12.55]` | `0.1276` | `84.92` |
| `no_quotient_bsc` | `62.55%` | `[57.97%, 66.53%]` / `[58.17%, 66.93%]` | `61.00%` | `28.86%` | `[21.48%, 36.24%]` | `+2.19pp [+0.00, +4.58]` | `0.0482` | `68.93` |

## 2. Full WinoGrande Dev (`n = 1,267`, `284` Twin Pairs, `Apache-2.0`)

| Variant | Full-Dev Acc | 95% CI (1000-boot) | Twin-Pair Consistency | Twin 95% CI | Proper-Name Acc | Common-Noun Acc | Delta vs Full | ms/item |
|---|---:|---|---:|---|---:|---:|---:|---:|
| `full` | `51.07%` | `[48.30%, 53.83%]` | `15.49%` | `[11.27%, 19.72%]` | `48.59%` | `54.62%` | — | `27.16` |
| `no_event_kb` | `50.99%` | `[48.22%, 53.75%]` | `14.79%` | `[10.56%, 19.01%]` | `50.87%` | `51.15%` | `+0.08pp [-3.08, +3.24]` | `7.74` |
| `no_latent_fluents` | `52.09%` | `[49.49%, 54.78%]` | `16.90%` | `[12.32%, 21.48%]` | `51.14%` | `53.46%` | `-1.03pp [-3.87, +1.89]` | `18.65` |
| `no_infinigram` | `50.36%` | `[47.75%, 53.20%]` | `14.79%` | `[10.92%, 19.01%]` | `48.59%` | `52.88%` | `+0.71pp [-0.87, +2.29]` | `24.06` |
| `no_prior_debiasing` | `50.67%` | `[48.07%, 53.28%]` | `15.14%` | `[10.92%, 19.37%]` | `49.67%` | `52.12%` | `+0.39pp [-2.21, +2.76]` | `28.11` |
| `no_role_binding` | `50.67%` | `[47.83%, 53.28%]` | `14.79%` | `[10.92%, 18.66%]` | `49.67%` | `52.12%` | `+0.39pp [-2.37, +3.31]` | `23.06` |
| `kb_zero_shot` | `51.14%` | `[48.46%, 53.91%]` | `15.14%` | `[11.27%, 19.37%]` | `49.13%` | `54.04%` | `-0.08pp [-1.82, +1.89]` | `26.65` |

## 3. Preregistered Gate Ledger (Zero Gate Weakening)

- [x] `isolation_zero_llm_gpu_api_py311`: `PASS`
- [x] `dcrystal_vaults_untouched`: `PASS`
- [x] `freeze_locks_and_zero_post_freeze_writes`: `PASS`
- [x] `winogrande_zero_leakage_verified`: `PASS`
- [ ] `peak_ram_under_256mb`: `FAIL`
- [x] `s11_1_g1_beats_best_s11_0_by_5pp`: `PASS`
- [x] `s11_1_g1_hidden_acc_ge_58pct`: `PASS`
- [x] `s11_1_g1_non_overlapping_bootstrap_ci95`: `PASS`
- [ ] `s11_1_g1_val_mirrored_pair_consistency_ge_50pct`: `FAIL`
- [ ] `winogrande_full_dev_acc_ge_55pct`: `FAIL`
