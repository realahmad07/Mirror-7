# Stage S20 Research Report — ARC-AGI-1 Quotient-E-Graph Resonant Non-Neural Visual Learner

- **Protocol Version:** `s20-arc-agi-quotient-resonant-v1`
- **Execution Mode:** `real_arc_agi_1_400_train_400_eval_zero_shot`
- **Verdict:** `S20_ARC_AGI_NON_NEURAL_FOUNDATION_VERIFIED__BELOW_15PCT_EVAL_TARGET_HONESTLY_REPORTED` (`7 / 8` gates PASS)
- **Preregistered Target (`Pass@2 >= 15.0%` on public evaluation):** `47 / 400 (11.75%)` 95% CI `[8.75%, 15.00%]` -> **BELOW TARGET (REPORTED HONESTLY)**
- **Peak `tracemalloc` RAM:** `230.892 MB` (`< 256 MB` budget)
- **Total Wall Time:** `2027.43s`

## 1. Dataset Provenance & Zero-Leakage Isolation

- **Source:** `https://github.com/fchollet/ARC-AGI` (`Apache-2.0`, license verified: `True`)
- **Archive SHA-256:** `41d34778e944fe3a6e8192a6b3777d0c78818839b4fb6db98526f129781b2c58`
- **Training Manifest (`400` tasks) SHA-256:** `9f8b926460cc4b0e44f9811fdd5a76604e39c5c7e20bef16d0aa0253ab7678f1`
- **Evaluation Manifest (`400` tasks) SHA-256:** `56b4cda413975206b9ef63feedf8727ab5d39031076b6e3aa548c2ddf9486e9f`
- **AST Isolation Audit:** `passed=True` (`10` files scanned, `0` forbidden imports, `0` hardcoded ARC task IDs)
- **Wake-Sleep Library Frozen Before Evaluation:** `True`

## 2. Wake-Sleep Training Phase (ARC-AGI Training Split Only)

- **Training Tasks Evaluated:** `400`
- **Training Pass@1:** `122 / 400 (30.50%)` CI95 `[26.25%, 35.00%]`
- **Training Pass@2:** `125 / 400 (31.25%)` CI95 `[27.00%, 35.50%]`
- **Wake-Sleep Library Compression:** `2` macros (`0` closed pipelines, `2` Stitch hole abstractions), MDL `1431 -> 1298` bits (ratio `0.9071`)

## 3. Zero-Shot Evaluation & Controlled Ablations (ARC-AGI Evaluation Split)

| Variant | Pass@2 Exact (`n`) | Pass@2 95% CI | Pass@1 Exact (`n`) | Pass@1 95% CI | Train-Exact Precision | Mean Evals | Mean OE Merges | Wall Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `full` | **47/400 (11.75%)** | `[8.75%, 15.00%]` | `47/400 (11.75%)` | `[8.75%, 15.00%]` | `87.04%` | `437.1` | `130.4` | `996.20s` |
| `no_oe_egraph` | **44/400 (11.00%)** | `[8.00%, 14.25%]` | `44/400 (11.00%)` | `[8.25%, 14.25%]` | `86.27%` | `438.0` | `0.0` | `268.27s` |
| `no_wake_sleep_library` | **47/400 (11.75%)** | `[8.75%, 15.00%]` | `47/400 (11.75%)` | `[8.75%, 15.00%]` | `87.04%` | `438.5` | `116.3` | `268.63s` |
| `no_resonator_ranking` | **43/400 (10.75%)** | `[7.75%, 14.00%]` | `43/400 (10.75%)` | `[8.00%, 14.00%]` | `87.76%` | `443.0` | `128.2` | `230.18s` |
| `flat_dsl_baseline` | **9/400 (2.25%)** | `[1.00%, 3.75%]` | `9/400 (2.25%)` | `[1.00%, 3.75%]` | `100.00%` | `123.6` | `0.0` | `96.30s` |

## 4. Paired Bootstrap Delta Analysis (`full` minus Ablation, Pass@2)

| Comparison | Delta Pass@2 | Paired 95% CI |
|---|---:|---:|
| `full_minus_no_oe_egraph` | `+0.75pp` | `[+0.00pp, +1.75pp]` |
| `full_minus_no_wake_sleep_library` | `+0.00pp` | `[-1.25pp, +1.25pp]` |
| `full_minus_no_resonator_ranking` | `+1.00pp` | `[+0.00pp, +2.25pp]` |
| `full_minus_flat_dsl_baseline` | `+9.50pp` | `[+6.75pp, +12.50pp]` |

## 5. Gate Verification Ledger

| Gate | Status |
|---|---|
| `isolation_ast_and_zero_hardcoded_ids` | `PASS` |
| `dataset_license_and_sha256_verified` | `PASS` |
| `peak_ram_under_256mb` | `PASS` |
| `library_frozen_before_eval` | `PASS` |
| `wake_sleep_mdl_compressed` | `PASS` |
| `qe_oe_merges_redundant_eclasses` | `PASS` |
| `full_beats_flat_baseline` | `PASS` |
| `preregistered_eval_pass_at_2_ge_15pct` | `FAIL` |
