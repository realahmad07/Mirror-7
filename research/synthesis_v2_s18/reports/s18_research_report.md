# Stage S18 — Program Synthesis 2.0 (Stitch Hole Abstractions + QE-OE Bottom-Up + Property Signatures)

- **Verdict:** `S18_PROGRAM_SYNTHESIS_V2_SUBSTANTIAL_GAIN_OVER_S12__SOME_PREREGISTERED_TARGETS_MISSED` (`9/10` gates passed)
- **Mode:** `real_mbpp500_and_humaneval164` | **Peak `tracemalloc` Heap:** `11.359 MB` | **Peak OS Process RSS:** `80.344 MB` (`< 256 MB`) | **Wall Time:** `336.264s`
- **Stage S12 Baselines:** MBPP `30/120 (25.00%)`, HumanEval `13/164 (7.93%)`
- **Stitch Library (MBPP train `task_id >= 601`, `n=374`):** `12` mined AST hole abstractions (`+14,176` MDL gain bits; raw `512,224` -> `498,048` bits), `30` canonical hole families, `358` concrete train skills.

## Controlled Ablation Results (Bootstrap 95% CIs, B=2,000)

| Variant | MBPP Official Test Pass@1 | MBPP 95% CI | MBPP FP | MBPP Mean OE Merges | HumanEval Zero-Shot Pass@1 | HumanEval 95% CI | MDL Bits |
|---|---:|---|---:|---:|---:|---|---:|
| `s18_full` | `176/500 (35.20%)` | `[31.00%, 39.60%]` | `191` | `825.19` | `31/164 (18.90%)` | `[12.80%, 25.00%]` | `130,088` |
| `no_stitch_holes` | `166/500 (33.20%)` | `[29.00%, 37.40%]` | `191` | `825.19` | `31/164 (18.90%)` | `[12.80%, 25.00%]` | `123,048` |
| `no_oe_bottom_up` | `127/500 (25.40%)` | `[21.80%, 29.40%]` | `117` | `0.0` | `21/164 (12.80%)` | `[7.93%, 18.29%]` | `130,088` |
| `no_property_signatures` | `139/500 (27.80%)` | `[24.00%, 31.60%]` | `226` | `820.74` | `25/164 (15.24%)` | `[9.76%, 20.73%]` | `130,088` |
| `no_cegis` | `171/500 (34.20%)` | `[30.00%, 38.60%]` | `187` | `825.19` | `30/164 (18.29%)` | `[12.80%, 24.39%]` | `130,088` |

## Paired Bootstrap 95% CIs (`s18_full - ablation`)

| Ablation | MBPP Delta (pp) | MBPP Delta 95% CI (pp) | HumanEval Delta (pp) | HumanEval Delta 95% CI (pp) |
|---|---:|---|---:|---|
| `no_stitch_holes` | `+2.00pp` | `[+0.20, +3.80]` | `+0.00pp` | `[+0.00, +0.00]` |
| `no_oe_bottom_up` | `+9.80pp` | `[+6.80, +12.60]` | `+6.10pp` | `[+3.05, +9.76]` |
| `no_property_signatures` | `+7.40pp` | `[+4.40, +10.80]` | `+3.66pp` | `[+0.00, +7.32]` |
| `no_cegis` | `+1.00pp` | `[+0.20, +2.00]` | `+0.61pp` | `[+0.00, +1.83]` |

## Preregistered Gate Ledger

- `PASS` — `isolation_zero_llm_gpu_api_no_hardcoded_ids`
- `PASS` — `full_official_splits_evaluated`
- `FAIL` — `mbpp_pass_at_1_ge_40pct`
- `PASS` — `humaneval_zero_shot_ge_15pct`
- `PASS` — `beats_stage_s12_baselines`
- `PASS` — `stitch_holes_helps_or_matches`
- `PASS` — `oe_bottom_up_helps_or_matches`
- `PASS` — `property_signatures_help_or_match`
- `PASS` — `cegis_monotone_non_degrading`
- `PASS` — `peak_ram_under_256mb`
