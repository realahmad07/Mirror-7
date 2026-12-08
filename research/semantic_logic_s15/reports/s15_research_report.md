# Stage S15 — 1-WL Micro-E-Graph Predicate-Argument & MacCartney Natural-Logic Engine

- **Stage / Protocol:** `S15` / `s15-semantic-natural-logic-v1`
- **Mode:** `real_external_benchmarks`
- **Honest Verdict:** `S15_PARTIAL_PROGRESS__HONEST_FRONTIER_GAPS_REPORTED`
- **Peak `tracemalloc` RAM:** `86.74 MB` (`PASS`, budget `< 256 MB`) | **Peak OS Process RSS:** `206.68 MB` (`PASS`, budget `< 256 MB`) | **Elapsed Wall Time:** `1250.71s`
- **Reproduce:** `PYTHONHASHSEED=0 python -m research.semantic_logic_s15.evaluation.run_s15_experiment`

## 1. SQuAD 2.0 (Exact Frozen S11.0 Splits: `420` Hidden Items Across `14` Unseen Articles)

| Variant | Val AUC | Hid AUC | Overall F1 (95% CI) | Answerable F1 (95% CI) | Evidence F1 | Unans Recall (95% CI) | False Abs | ECE | CPU ms/item |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `s15_full` | `0.7591` | `0.7162` | `48.23% [44.3,52.9]` | `39.78% [34.1,45.8]` | `66.51%` | `56.67% [50.0,63.3]` | `23.81%` | `0.0914` | `237.31` |
| `no_role_alignment` | `0.7647` | `0.7233` | `48.35% [44.0,53.3]` | `38.61% [32.7,44.4]` | `67.94%` | `58.10% [51.4,65.2]` | `22.38%` | `0.0730` | `173.92` |
| `no_natural_logic` | `0.6716` | `0.6738` | `47.73% [43.5,53.0]` | `35.94% [30.5,41.2]` | `61.90%` | `59.52% [53.3,64.8]` | `32.38%` | `0.0662` | `180.39` |
| `no_counterfactual_defeat` | `0.7624` | `0.7148` | `50.28% [46.0,55.4]` | `37.70% [32.0,43.7]` | `65.24%` | `62.86% [56.2,68.6]` | `26.19%` | `0.0828` | `226.56` |

## 2. HotpotQA Multi-Hop QA (ALL `600` Items, `CC-BY-SA-4.0`)

| System | Answer EM | Answer F1 (95% CI) | Supporting Title F1 | Supporting Fact F1 (95% CI) | ms/item |
|---|---:|---:|---:|---:|---:|
| `single_hop_bm25_baseline` | `10.67%` | `12.23% [10.0,14.2]` | `58.11%` | `44.35% [42.6,46.4]` | `6.40` |
| `s11_2_multihop_learner` | `16.50%` | `19.87% [16.7,22.7]` | `80.50%` | `60.75% [58.1,63.3]` | `1.67` |
| `s15_semantic_multihop` | `25.17%` | `32.15% [28.9,35.5]` | `85.08%` | `67.49% [65.1,69.9]` | `280.23` |

## 3. Preregistered Gate Evaluation (Zero Gate Weakening)

### Stage S11.1 `G2` (SQuAD 2.0) — `FAIL` (`4/7`)
- [x] `answerable_f1_beats_best_s11_0_by_5pp`: `PASS`
- [x] `overall_f1_beats_best_non_blanket_by_5pp`: `PASS`
- [ ] `overall_f1_beats_all_non_oracle_by_5pp`: `FAIL`
- [ ] `evidence_f1_ge_best_s11_0`: `FAIL`
- [ ] `unanswerable_abstention_recall_ge_70pct`: `FAIL`
- [x] `answerable_false_abstention_le_30pct`: `PASS`
- [x] `ece_le_0_15`: `PASS`

### Stage S15 Targets & Governance — `PASS` (`9/9`)
- [x] `squad_val_roc_auc_ge_0_75`: `PASS`
- [x] `hotpot_600_answer_f1_ge_30pct`: `PASS`
- [x] `hotpot_600_beats_s11_2_answer_f1`: `PASS`
- [x] `hotpot_600_beats_or_matches_s11_2_sf_f1`: `PASS`
- [x] `ast_isolation_zero_llm_gpu_neural`: `PASS`
- [x] `freeze_lock_and_zero_post_freeze_writes`: `PASS`
- [x] `peak_tracemalloc_under_256mb`: `PASS`
- [x] `peak_process_rss_under_256mb`: `PASS`
- [x] `production_vault_untouched`: `PASS`
