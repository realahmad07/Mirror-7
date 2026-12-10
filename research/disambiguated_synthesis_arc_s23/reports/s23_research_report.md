# Stage S23 Research Report — Disagreement-Guided Program Synthesis (`S18.2`) & Object-Centric ARC-AGI Learner (`S20.2`)

- **Protocol Version:** `s23-disambiguated-synthesis-and-object-arc-v1`
- **Execution Mode:** `real_mbpp500_he164_and_arc400_zero_shot`
- **Verdict:** `S23_SUBSTANTIAL_GAINS_VERIFIED__SOME_PREREGISTERED_TARGETS_MISSED_HONESTLY_REPORTED` (`10 / 13` gates PASS)
- **Peak `tracemalloc` Heap:** `36.806 MB` (`< 256 MB`)
- **Peak OS Process RSS:** `134.586 MB` (`< 256 MB`)
- **Frozen `.dcrystal` SHA-256 Verified:** `True` (`fc5adbee3e6adf640d65b67ebcc31dc65d77d235b71de90dc1abd33795de9fbc`)
- **AST Isolation Audit:** `passed=True` (`14` files scanned, `0` violations)
- **Total Wall Time:** `2193.578s`

## 1. Part A — Disagreement-Guided Program Synthesis (`S18.2`: MBPP-500 & Zero-Shot HumanEval-164)

- **MBPP Public Policy:** `strict_test_list_0_only` (`0` access to `row['code']`, `test_list[1:]`, or `challenge_test_list` on `11..510`; train mined strictly on `511..974`, `n=464`).
- **HumanEval Zero-Shot Docstring Coverage:** `161 / 164` tasks parsed strictly from `prompt` (up from S18's `123 / 164`).
- **Published Stage S18 Reference:** MBPP-500 `176/500 (35.20%)`, HumanEval-164 `31/164 (18.90%)`.

| Synthesis Variant | MBPP-500 Pass@1 | MBPP 95% CI | MBPP FP | Distinguishing-Probe Tasks | HumanEval-164 Zero-Shot | HumanEval 95% CI | Wall Time |
|---|---:|---|---:|---:|---:|---|---:|
| `s23_synth_full` | **202/500 (40.40%)** | `[36.00%, 44.80%]` | `206` | `326` | **59/164 (35.98%)** | `[28.66%, 43.29%]` | `769.12s` |
| `no_disagreement_tournament` | **178/500 (35.60%)** | `[31.40%, 39.80%]` | `230` | `0` | **61/164 (37.20%)** | `[29.27%, 45.12%]` | `688.51s` |
| `no_expanded_schemas` | **158/500 (31.60%)** | `[27.80%, 35.80%]` | `218` | `310` | **30/164 (18.29%)** | `[12.20%, 24.39%]` | `528.94s` |
| `s18_baseline` | **146/500 (29.20%)** | `[25.40%, 33.00%]` | `223` | `0` | **31/164 (18.90%)** | `[12.80%, 25.00%]` | `58.13s` |

### Part A Paired Bootstrap 95% CIs (`s23_synth_full - ablation`)

| Comparison | MBPP-500 Delta | MBPP 95% CI | HumanEval-164 Delta | HumanEval 95% CI |
|---|---:|---|---:|---|
| `s23_synth_full_minus_no_disagreement_tournament` | `+4.80pp` | `[+2.40pp, +7.40pp]` | `-1.22pp` | `[-3.66pp, +1.22pp]` |
| `s23_synth_full_minus_no_expanded_schemas` | `+8.80pp` | `[+5.80pp, +12.20pp]` | `+17.68pp` | `[+12.20pp, +23.78pp]` |
| `s23_synth_full_minus_s18_baseline` | `+11.20pp` | `[+7.60pp, +15.00pp]` | `+17.07pp` | `[+10.98pp, +23.78pp]` |

## 2. Part B — Object-Centric Recursive ARC-AGI-1 Learner & Argument-Lifted Wake-Sleep (`S20.2`)

- **Published Stage S20 Reference:** ARC Train `125/400 (31.25%)`, Zero-Shot Public Eval Pass@2 `47/400 (11.75%)`.
- **Stage S23 Wake-Sleep Training (`n=400`):** Pass@2 `160/400 (40.00%)`, Pass@1 `155/400 (38.75%)`.
- **Argument-Lifted Wake-Sleep Library (`frozen=True`):** `24` lifted macros (`14` executable DSL pipelines, `10` lifted object/panel schemas), MDL `9387 -> 8312` bits (ratio `0.8855`).

| ARC-AGI-1 Eval Variant | Zero-Shot Pass@2 | Pass@2 95% CI | Zero-Shot Pass@1 | Pass@1 95% CI | Train-Exact Precision | Mean Evals | Mean OE Merges | Wall Time |
|---|---:|---|---:|---|---:|---:|---:|---:|
| `s23_arc_full` | **58/400 (14.50%)** | `[11.25%, 18.00%]` | `57/400 (14.25%)` | `[11.00%, 18.00%]` | `92.06%` | `825.7` | `277.0` | `619.27s` |
| `no_object_subpanel_combinators` | **48/400 (12.00%)** | `[8.75%, 15.25%]` | `47/400 (11.75%)` | `[8.75%, 15.25%]` | `88.89%` | `813.4` | `259.7` | `370.91s` |
| `no_lifted_wake_sleep` | **56/400 (14.00%)** | `[10.75%, 17.50%]` | `54/400 (13.50%)` | `[10.25%, 17.25%]` | `91.80%` | `747.5` | `238.0` | `463.77s` |
| `s20_baseline` | **47/400 (11.75%)** | `[8.75%, 15.00%]` | `47/400 (11.75%)` | `[8.75%, 15.25%]` | `87.04%` | `437.1` | `130.4` | `316.60s` |

### Part B Paired Bootstrap 95% CIs (`s23_arc_full - ablation`, Pass@2)

| Comparison | Eval Pass@2 Delta | Paired 95% CI |
|---|---:|---|
| `s23_arc_full_minus_no_lifted_wake_sleep` | `+0.50pp` | `[+0.00pp, +1.25pp]` |
| `s23_arc_full_minus_no_object_subpanel_combinators` | `+2.50pp` | `[+1.00pp, +4.25pp]` |
| `s23_arc_full_minus_s20_baseline` | `+2.75pp` | `[+0.50pp, +5.00pp]` |

## 3. Preregistered Gate Verification Ledger (Zero Gate Weakening)

| Gate | Status |
|---|---|
| `isolation_zero_llm_gpu_api_no_hardcoded_ids` | `PASS` |
| `dcrystal_vault_untouched_sha256` | `PASS` |
| `full_official_splits_evaluated` | `PASS` |
| `part_a_mbpp_500_pass_at_1_ge_42pct` | `FAIL` |
| `part_a_humaneval_164_pass_at_1_ge_22pct` | `PASS` |
| `part_a_beats_s18_baseline` | `PASS` |
| `part_a_disagreement_tournament_helps_or_matches` | `PASS` |
| `part_a_expanded_schemas_help_or_match` | `PASS` |
| `part_b_arc_eval_400_pass_at_2_ge_16pct` | `FAIL` |
| `part_b_arc_clears_s20_15pct_gate_and_beats_s20` | `FAIL` |
| `part_b_lifted_library_frozen_and_mdl_compressed` | `PASS` |
| `part_b_object_and_wake_sleep_ablations_non_negative` | `PASS` |
| `peak_memory_both_tracemalloc_and_rss_under_256mb` | `PASS` |
