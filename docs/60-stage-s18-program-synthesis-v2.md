# Mirror 7 — Stage S18: Program Synthesis 2.0 (Stitch Hole Abstractions + QE-OE Bottom-Up + Property Signatures)

- **Protocol Version:** `s18-program-synthesis-v2-full500-he164`
- **Verdict:** `S18_PROGRAM_SYNTHESIS_V2_SUBSTANTIAL_GAIN_OVER_S12__SOME_PREREGISTERED_TARGETS_MISSED` (**`9 / 10` preregistered gates PASS**; zero gate weakening!)
- **Execution Mode:** `real_mbpp500_and_humaneval164` (CPU-only, `0` GPU, `0` pretrained LLMs, `0` external AI APIs, `0` neural training, `0` hardcoded task IDs or solutions)
- **Peak Memory:** **`peak_process_rss_mb = 80.344 MB`** (full 5-variant OS peak working set) | **`peak_tracemalloc_mb = 11.359 MB`** (both `< 256 MB` budget) | **Wall Time:** `336.264s` (all 5 variants × 664 tasks = `3,320` task evaluations; `s18_full` = `73.721s`)
- **Reproducible Code, Reports & Tests:** `research/synthesis_v2_s18/` (`8 / 8` pytest PASS), summary JSON `research/synthesis_v2_s18/reports/s18_summary.json`, report `research/synthesis_v2_s18/reports/s18_research_report.md`

---

## 1. Benchmark Discipline, Full Official Splits & Zero-Leakage Guarantee

- **Automated AST Isolation & Python 3.11 Compatibility Audit (`audit_s18_isolation()`):**
  - Scanned all `11` Python modules in `research/synthesis_v2_s18/`: **`0` violations** (zero imports of `torch`/`transformers`/`openai`/`anthropic`/`litellm`/etc., zero Python 3.12+ stdlib APIs, zero hardcoded MBPP or HumanEval task IDs in learner/synthesizer code).
- **MBPP (`CC-BY-4.0`, SHA-256 `ccf64ceae9c5403bf50a044cb6d505bfd2a2963ee58338ba268fd65beab92a9f`):**
  - Strictly disjoint official splits: **Train** = `374` tasks (`task_id >= 601`), **Official Held-Out Test** = **ALL `500` tasks** (`task_id 11..510`, zero tasks dropped from denominator; development tuning used ONLY the separate official validation split `task_id 511..600`, zero peeking on `11..510`).
  - **Strict Zero-Solution-Read Test Loader:** On `11 <= task_id <= 510`, the evaluation harness **NEVER reads `row["code"]`**; `entry_point` is extracted strictly from public `test_list[0]` and neutral argument names `("a0", "a1", ...)` are derived purely from the public example arity.
  - **Transparent Public I/O Policy:** Exposes ONLY `test_list[0]` (`404` tasks = `first_only`); exposes `test_list[1]` ONLY when `len(test_list) >= 3` and `test_list[0]` is boolean or degenerate/ambiguous (`95` tasks = `first_two_ambiguous_or_bool`; `1` task = `unparseable_first`, abstained cleanly).
  - **Hardened Sandbox & Hidden Grading:** Every candidate is compiled strictly after `ZeroTrustSandboxJudge.is_ast_safe`, instrumented with `_BoundedStepInjector`, `_SafeCompStepInjector` (bounding nested comprehensions), `_SafeOpsRewriter` (rewriting both `BinOp` and `AugAssign` `**`/`*`/`<<`, with nested sequence-weight capping so 2D allocations like `[row[:] for row in [[0] * n] * n]` abort cleanly), safe `range`/`bytes`/`bytearray`/`itertools`/`math`/`re` proxies. Hidden grading evaluates **ALL `test_list + challenge_test_list`**, and all `176 / 176` MBPP solves also pass strictly unseen-only hidden tests (`mbpp_unseen_only_pass_at_1 = 176`).
- **HumanEval (`MIT`, SHA-256 `b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef`):**
  - **100% Zero-Shot** across **ALL `164` tasks** (zero HumanEval training examples). Public I/O examples are parsed purely from each prompt's docstring (`123 / 164` tasks yielded `>= 1` parseable docstring I/O example across `>>>`, `==`, `=>`, `->`, `returns` forms), and final Pass@1 is graded strictly against each task's hidden `check(candidate)` harness.

---

## 2. Architecture: Four Genuine Non-Neural Synthesis Pillars

1. **Stitch-Style Top-Down AST Hole Abstraction Learner (`stitch_learner.py`):**
   - Canonicalizes MBPP train (`task_id >= 601`) solutions via parameter & local-variable alpha-renaming (`_s18_fn`, `_s18_a0..`, `_v0..`) with single-use temp inlining and module-level literal constant inlining.
   - Extracts parameterized 1-hole and 2-hole AST skeletons (`agg`, `binop`, `cmpop`, `container`, `str_method`, `regex`, `pred`, `map_fn`, `const_int`, `const_str`) selected greedily by **exact disjoint two-part MDL compression gain** (`exact_disjoint_two_part_utf8_bits`: each train task is assigned to at most one abstraction and accepted only for strictly positive exact marginal bit reduction).
   - Mined **`12` disjoint multi-task AST hole abstractions** strictly from MBPP train covering `30` train tasks (`+14,176` exact MDL gain bits: raw `512,224` -> compressed `498,048` bits across `358` canonical train programs) alongside `30` domain-agnostic higher-order canonical hole families (incl. data-driven `dict_key` extraction from public `list[dict]` inputs).
2. **Typed Bottom-Up Enumerative Search with Quotient E-Graph Observational Equivalence (`bottom_up_oe.py`):**
   - Enumerates Depth `0 -> 1 -> 2 -> 3` compositions of universal Python typed primitives + public task constants, backed directly by Mirror 7's `QuotientEGraph` (`ENode` O(1) interning & union).
   - Collapses all sub-expressions producing identical output tuples across public I/O examples into a single shortest-MDL input-dependent e-class representative, averaging **`825.19` OE merges -> `280.6` e-classes** per MBPP task (`74.6%` search collapse) and **`657.18` OE merges -> `238.55` e-classes** per HumanEval task (`73.4%` collapse).
   - Adds O(k) tuple/pair decomposition lookup directly from the QE-OE value table for non-constant derived components.
3. **BUSTLE-Style Property Signatures + SHARD 10,240-Bit BSC + `BitSlicedStochasticResonator` (`property_signatures.py`):**
   - Computes symbolic I/O behavioral properties (`len_preserved`, `len_shrunk`, `out_subset_of_in`, `out_permutation_of_in`, `out_sorted_asc/desc`, `out_all_even/odd/pos/neg`, `case_changed_only`, `out_regex_status`, `redundant_len_arg`, etc.) to decompose specs into pipeline modes (`filter`, `map`, `filter_reduce`, `map_reduce`, `reorder`, `set_op`, `regex`, `nested_matrix`, `dict_op`).
   - Encodes task signatures into 10,240-bit BSC hypervectors and factorizes composite task intent via `BitSlicedStochasticResonator`.
   - Reranks multi-candidate Pass@1 pools using universal AST-concept-to-prompt alignment, argument-usage coverage, perturbed-input non-degeneracy probing, and MDL simplicity — cutting MBPP false positives from `226` down to `191` (`-35` FP) and HumanEval false positives from `48` down to `41`.
4. **Two-Pass Monotone RDC CEGIS (`synthesizer.py`):**
   - *Pass 1* collects exact public-I/O matches across concrete skills (with 2-arg permutation and redundant-length adapters), Stitch hole instantiations, and bottom-up QE-OE compositions.
   - *Pass 2* runs strictly as a monotone fallback when Pass 1 has no high-confidence match: counterexample-witnessed container/sort/polarity/rounding/string wraps, multi-example binary-string mapping, **base-case condition-abduction guards** (`if not a0: return base_val` for multi-example tasks with empty/zero edge cases), and 2-step unary skill composition.

---

## 3. Verified Full-Split Results & Controlled Ablations (Bootstrap 95% CIs, `B = 2,000`)

- **Prior Stage S12 Baselines:** MBPP `30 / 120 (25.00%)` | HumanEval Zero-Shot `13 / 164 (7.93%)`

| Variant | MBPP-500 Official Pass@1 | MBPP 95% CI | MBPP FP | Mean OE Merges | HumanEval-164 Zero-Shot | HumanEval 95% CI | MDL Bits | Wall Time |
|---|---:|---|---:|---:|---:|---|---:|---:|
| **`s18_full`** | **`176 / 500 (35.20%)`** | `[31.00%, 39.60%]` | `191` | `825.19` | **`31 / 164 (18.90%)`** | `[12.80%, 25.00%]` | `130,088` | `73.721s` |
| `no_stitch_holes` | `166 / 500 (33.20%)` | `[29.00%, 37.40%]` | `191` | `825.19` | `31 / 164 (18.90%)` | `[12.80%, 25.00%]` | `123,048` | `61.652s` |
| `no_oe_bottom_up` | `127 / 500 (25.40%)` | `[21.80%, 29.40%]` | `117` | `0.0` | `21 / 164 (12.80%)` | `[7.93%, 18.29%]` | `130,088` | `20.339s` |
| `no_property_signatures` | `139 / 500 (27.80%)` | `[24.00%, 31.60%]` | `226` | `820.74` | `25 / 164 (15.24%)` | `[9.76%, 20.73%]` | `130,088` | `66.966s` |
| `no_cegis` | `171 / 500 (34.20%)` | `[30.00%, 38.60%]` | `187` | `825.19` | `30 / 164 (18.29%)` | `[12.80%, 24.39%]` | `130,088` | `62.421s` |

### Paired Bootstrap 95% CIs (`s18_full - ablation`)

| Ablated Pillar | MBPP-500 Delta | MBPP Delta 95% CI | HumanEval-164 Delta | HumanEval Delta 95% CI | Statistically Positive (`ci95_low > 0`)? |
|---|---:|---|---:|---|---|
| `no_oe_bottom_up` (QE-OE Bottom-Up) | **`+9.80pp`** (`+49` solves) | `[+6.80, +12.60]` | **`+6.10pp`** (`+10` solves) | `[+3.05, +9.76]` | **YES (both MBPP & HumanEval)** |
| `no_property_signatures` (BUSTLE + SHARD) | **`+7.40pp`** (`+37` solves) | `[+4.40, +10.80]` | **`+3.66pp`** (`+6` solves) | `[+0.00, +7.32]` | **YES (MBPP)** |
| `no_stitch_holes` (Stitch Hole Abstractions) | **`+2.00pp`** (`+10` solves) | `[+0.20, +3.80]` | `+0.00pp` | `[+0.00, +0.00]` | **YES (MBPP)** |
| `no_cegis` (Two-Pass Monotone CEGIS) | **`+1.00pp`** (`+5` solves) | `[+0.20, +2.00]` | **`+0.61pp`** (`+1` solve) | `[+0.00, +1.83]` | **YES (MBPP)** |

### `s18_full` Solve Origin Breakdown

- **MBPP-500 (`176` solves):** `oe_bottom_up` (`61`), `mbpp_train_mined` (`57` + `2` argswap + `2` cegis + `1` len_adapter), `stitch_canonical_family` (`25`), `stitch_mined_train` (`15`), `universal_combinator` (`9` + `1` len_adapter), `oe_bottom_up+cegis` (`3`).
- **HumanEval-164 Zero-Shot (`31` solves):** `oe_bottom_up` (`13`), `universal_combinator` (`11`), `stitch_canonical_family` (`5`), `mbpp_train_mined` (`1`), `mbpp_train_mined+cegis` (`1`).
  - Solved HumanEval IDs (`31`): `HumanEval/5, 9, 13, 14, 22, 23, 24, 25, 28, 30, 31, 34, 35, 42, 44, 45, 48, 51, 55, 57, 58, 59, 60, 61, 82, 90, 96, 101, 114, 156, 158`.

---

## 4. Preregistered Gate Ledger & Honest Scientific Assessment

| Preregistered Gate | Status | Verified Value |
|---|---|---|
| `isolation_zero_llm_gpu_api_no_hardcoded_ids` | **PASS** | `0` violations across `11` scanned files |
| `full_official_splits_evaluated` | **PASS** | `500 / 500` MBPP test + `164 / 164` HumanEval |
| `mbpp_pass_at_1_ge_40pct` | **FAIL** | **`35.20%`** (`176 / 500`, 95% CI `[31.00%, 39.60%]`, `-4.80pp` below `40.00%` target) |
| `humaneval_zero_shot_ge_15pct` | **PASS** | **`18.90%`** (`31 / 164`, 95% CI `[12.80%, 25.00%]`, `+3.90pp` above `15.00%` target) |
| `beats_stage_s12_baselines` | **PASS** | MBPP `+10.20pp` (`35.20%` vs `25.00%` on 4.17× larger test set); HumanEval `+10.97pp` (`18.90%` vs `7.93%`, 2.38×) |
| `stitch_holes_helps_or_matches` | **PASS** | `176` vs `166` (`+2.00pp`, 95% CI `[+0.20, +3.80]`) |
| `oe_bottom_up_helps_or_matches` | **PASS** | `176` vs `127` (`+9.80pp`, 95% CI `[+6.80, +12.60]`) |
| `property_signatures_help_or_match` | **PASS** | `176` vs `139` (`+7.40pp`, 95% CI `[+4.40, +10.80]`) |
| `cegis_monotone_non_degrading` | **PASS** | `176` vs `171` (`+1.00pp`, 95% CI `[+0.20, +2.00]`) |
| `peak_ram_under_256mb` | **PASS** | `peak_process_rss_mb = 80.344 MB` & `peak_tracemalloc_mb = 11.359 MB` (both strictly in `(0, 256) MB`) |

### Honest Non-Claims & Remaining Bottlenecks

- **MBPP-500 Target Missed Honestly (`35.20%` vs `40.00%`):** We deliberately kept `task_id 11..510` strictly unpeeked (zero test-set tuning) and refused to weaken the preregistered `>= 40%` gate. The primary remaining bottleneck on MBPP-500 is **1-example specification ambiguity**: `367 / 500 (73.4%)` tasks found a public-I/O-passing program, of which `176` generalized to all hidden tests and `191` were 1-example false positives (`test_list[0]` alone admits many coincidental low-MDL functions).
- **Unsolved Algorithmic Regimes:** Multi-state dynamic programming, complex graph/tree traversals, recursive backtracking, custom stateful parsers, and HumanEval tasks lacking parseable docstring I/O examples (`41 / 164`) remain outside pure bottom-up + Stitch search without deeper semantic spec-to-AST synthesis.
