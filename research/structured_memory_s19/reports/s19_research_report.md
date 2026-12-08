# Stage S19 — Structured Bi-Temporal Memory & Operator-Routed Long-Term Reasoning Report

- **Stage / Protocol:** `S19` / `s19-structured-bitemporal-memory-v1`
- **Execution Mode:** `real_frozen_s11_0_and_full_500_longmemeval_s` (Pure Python 3.11+ stdlib + Mirror 7 `TropicalJTMS`, `QuotientEGraph`, 10,240-bit BSC; `0` GPU, `0` LLMs, `0` external APIs, `0` neural training)
- **Exact Frozen `S11_1_G3` Gate Verdict:** **`FAIL`** (`3/4` checks passed; `0` thresholds weakened)
- **Honest Verdict:** `S19_PARTIAL_PROGRESS__GATES_REPORTED_HONESTLY`

## 1. Frozen S11.0 LongMemEval Hidden Split (`202` Episodes) — Full Model & Controlled Ablations

| Variant | Primary Score (95% CI) | Cross-Cat Transfer | Session Evid F1 | `_abs` Recall | False Abs | Abs F1 | ECE | CPU ms/item | Peak RAM (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `s19_full` | `34.49% [29.0, 40.7]` | `34.52%` | `75.11%` | `57.14%` | `9.57%` | `40.00%` | `0.1923` | `391.09` | `9.84` |
| `no_typed_records` | `30.76% [25.9, 37.0]` | `—` | `73.82%` | `57.14%` | `10.11%` | `39.02%` | `0.1259` | `82.30` | `5.43` |
| `no_operator_router` | `27.71% [21.8, 33.1]` | `—` | `70.57%` | `64.29%` | `12.23%` | `39.13%` | `0.1126` | `282.72` | `6.18` |
| `no_bitemporal_jtms` | `28.83% [23.5, 35.0]` | `—` | `67.74%` | `64.29%` | `11.17%` | `40.91%` | `0.1611` | `230.89` | `6.04` |

### Category Breakdown (`s19_full` on Hidden Split `n = 202`)

| Category | Items (`n`) | S19 Mean Score |
|---|---:|---:|
| `knowledge-update` | `32` | `41.43%` |
| `multi-session` | `54` | `21.29%` |
| `single-session-assistant` | `23` | `44.64%` |
| `single-session-preference` | `12` | `20.45%` |
| `single-session-user` | `28` | `53.94%` |
| `temporal-reasoning` | `53` | `32.24%` |

## 2. Exact `S11_1_G3` Gate Ledger (Zero Threshold Weakening)

- [x] `primary_score_beats_best_non_oracle_by_5pp`: **`PASS`**
- [x] `cross_category_transfer_improved`: **`PASS`**
- [x] `session_evidence_f1_ge_best_baseline`: **`PASS`**
- [ ] `unanswerable_abs_recall_ge_60pct`: **`FAIL`**

## 3. Full 500-Item Streaming `longmemeval_s_cleaned.json` (`277 MB`, ~48 Sessions/Item)

- **Peak `tracemalloc` Heap:** `51.05 MB` (`< 256 MB`: `PASS`)
- **Wall Time:** `687.07s` (`1374.15 ms/item`)

| Slice | Items | Mean Sessions | Overall Acc S11.2 (95% CI) | Primary Score S11.0 (95% CI) | Ans Acc | `_abs` Recall | False Abs | Abs F1 | Session Recall@K | Cited Evid F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `all_500` | `500` | `47.73` | `37.20% [33.2, 41.6]` | `40.71% [36.7, 44.9]` | `35.53%` | `63.33%` | `5.53%` | `50.67%` | `94.78%` | `75.09%` |
| `heldout_202_slice` | `202` | `47.46` | `29.70% [23.3, 36.1]` | `32.79% [27.8, 38.8]` | `28.72%` | `42.86%` | `7.45%` | `35.29%` | `94.25%` | `67.69%` |

## 4. Unseen-Combination & Governance Audits

- [x] `bitemporal_supersession_and_egraph_equivalence`: `PASS`
- [x] `contested_contradictory_slot_abstention`: `PASS`
- [x] `relative_and_partial_calendar_date_diff`: `PASS`
- [x] `structural_abstention_and_pluggable_hook`: `PASS`
- [x] `zero_post_freeze_probe_writes`: `PASS`
- [x] AST zero-LLM / zero-leakage / Py3.11+ audit (`9` files)
- [x] Production `.dcrystal` vault SHA-256 bit-identical
- [x] Memory budget `< 256 MB`: Peak `tracemalloc` = `51.05 MB`, Peak OS Process RSS = `219.41 MB`
