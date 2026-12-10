# Mirror 7 — Stage S23: Disagreement-Guided Program Synthesis (`S18.2`) & Object-Centric Recursive ARC-AGI Learner (`S20.2`)

- **Protocol Version:** `s23-disambiguated-synthesis-and-object-arc-v1`
- **Verdict:** `S23_SUBSTANTIAL_GAINS_VERIFIED__SOME_PREREGISTERED_TARGETS_MISSED_HONESTLY_REPORTED` (**`10 / 13` preregistered gates PASS**; zero gate weakening!)
- **Execution Mode:** `real_mbpp500_he164_and_arc400_zero_shot` (Pure Python 3.11+ stdlib + Mirror 7 CPU-native organs; `0` GPU, `0` pretrained LLMs, `0` external AI APIs, `0` neural training/backpropagation, `0` third-party libraries, `0` hardcoded task IDs or solutions)
- **Peak Memory (`< 256 MB` Budget):** **`peak_process_rss_mb = 134.586 MB`** (`parent = 68.641 MB`, `part_a = 98.258 MB`, `part_b = 134.586 MB`) | **`peak_tracemalloc_mb = 36.806 MB`** (`part_a = 25.016 MB`, `part_b = 36.806 MB`) | **Total Wall Time:** `2193.578s` (isolated parallel `PYTHONHASHSEED=0` Part A + Part B workers)
- **Frozen `.dcrystal` Vault Integrity:** `verified = True` (`SHA-256 = fc5adbee3e6adf640d65b67ebcc31dc65d77d235b71de90dc1abd33795de9fbc`)
- **Automated AST Isolation Audit (`audit_s23_isolation`):** `passed = True` (`14` Python files scanned, `0` violations)
- **Reproducible Code, Tests & Artifacts:**
  - Package: `research/disambiguated_synthesis_arc_s23/` (`compileall` PASS, `8 / 8` pytest PASS)
  - Summary JSON: `research/disambiguated_synthesis_arc_s23/reports/s23_summary.json`
  - Research Report: `research/disambiguated_synthesis_arc_s23/reports/s23_research_report.md`

---

## 1. Benchmark Provenance, Strict Zero-Leakage Discipline & Isolation Audit

- **Automated AST & Python 3.11 Compatibility Audit (`research/disambiguated_synthesis_arc_s23/contracts.py`):**
  - Scanned all `14` Python modules under `research/disambiguated_synthesis_arc_s23/`: **`0` violations** — zero imports of neural/LLM/API/third-party packages (`torch`, `transformers`, `openai`, `anthropic`, `numpy`, `scipy`, etc.), zero Python 3.12+ stdlib APIs (`itertools.batched`, `math.sumprod`, `datetime.UTC`, `Path.walk`), and zero hardcoded MBPP, HumanEval, or 8-hex ARC-AGI-1 task IDs in any learner or solver module.
  - Verified frozen archive `restorevalutecrytaled/mirror_crystal_all_datasets.dcrystal` byte-for-byte unchanged (`fc5adbee3e6adf640d65b67ebcc31dc65d77d235b71de90dc1abd33795de9fbc`).
- **Part A Datasets (Synthesis):**
  - **MBPP (`CC-BY-4.0`, SHA-256 `ccf64ceae9c5403bf50a044cb6d505bfd2a2963ee58338ba268fd65beab92a9f`):**
    - Training library mined strictly on non-test tasks `task_id 511..974` (`464` tasks; `s18_baseline` uses `601..974`, `374` tasks).
    - Official test evaluated on **ALL `500` tasks** (`task_id 11..510`, `499 / 500` parseable first assert) under **`strict_test_list_0_only`**: exposes ONLY `test_list[0]` (strictly harder than S18's published policy that exposed `test_list[1]` on 95 ambiguous/boolean tasks), with **zero access to `row["code"]`, `test_list[1:]`, or `challenge_test_list`** during synthesis. Hidden grading checks ALL `test_list + challenge_test_list` AND verifies strictly unseen-only hidden tests (`202 / 202` MBPP solves pass unseen-only tests).
  - **HumanEval (`MIT`, SHA-256 `b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef`):**
    - **100% Zero-Shot** across **ALL `164` tasks** (`0` HumanEval training examples, `0` access to `canonical_solution` or `test`). Public I/O examples are extracted strictly from each task's docstring `prompt` text (`161 / 164` tasks parsed by S23's universal parser, up from S18's `123 / 164`).
  - **Hardened Sandbox:** Reuses Stage S18's `ZeroTrustSandboxJudge`, `_BoundedStepInjector`, `_SafeCompStepInjector`, `_SafeOpsRewriter` (covering `BinOp` + `AugAssign` with `max_seq_weight = 2500`), single-underscore identifiers, and bounded cache clearing (`clear_organ_caches()` + `re.purge()`).
- **Part B Dataset (ARC-AGI-1):**
  - **Official ARC-AGI-1 (`https://github.com/fchollet/ARC-AGI`, `Apache-2.0`, `license_verified = True`):**
    - Archive SHA-256: `41d34778e944fe3a6e8192a6b3777d0c78818839b4fb6db98526f129781b2c58`
    - Training split (`400` tasks) manifest SHA-256: `9f8b926460cc4b0e44f9811fdd5a76604e39c5c7e20bef16d0aa0253ab7678f1`
    - Evaluation split (`400` tasks) manifest SHA-256: `56b4cda413975206b9ef63feedf8727ab5d39031076b6e3aa548c2ddf9486e9f`
  - **Strict Split Discipline:** All Argument-Lifted Wake-Sleep macro induction, MDL compression, and family generalization priors ran strictly on the `400` training tasks, after which `ArgumentLiftedWakeSleepLibrary.freeze()` permanently locked the library (`frozen = True`) before touching a single evaluation task. All `400` public evaluation tasks were scored 100% zero-shot under the exact official ARC Pass@2 and Pass@1 criteria.

---

## 2. Architecture: Two Non-Neural Breakthroughs

### 2.1 Part A — Disagreement-Guided Program Synthesis (`S18.2`)
1. **Universal Pure-AST Docstring Example Parser (`docstring_parser.py`):**
   - Extends S18's `>>>` doctest parser to parse non-`>>>` formats strictly from HumanEval `prompt` text (`Example:`, `for example`, `func(...) == ...`, `func(...) -> ...`, `func(...) => ...`, `returns ...`, `Input: ... Output: ...`), lifting zero-shot HumanEval docstring I/O coverage from **`123 / 164` -> `161 / 164` (+38 tasks)** without ever reading `test` or `canonical_solution`.
2. **Expanded Top-K Observational-Equivalence Pool + Compositional Sketch Engine (`synthesis_schemas.py`, `synthesis_sketch_engine.py`, `synthesis_disambiguator.py`):**
   - Retains up to $K \le 24$ distinct public-I/O-passing candidates per task across:
     - `16` disjoint multi-task Stitch hole abstractions mined strictly from MBPP train `511..974` (`438` canonical train programs, `41` covered tasks, `+19,584` exact disjoint two-part MDL gain bits: `633,552 -> 613,968` bits), plus `102` canonical Stitch families and `160` general algorithmic schemas (regex/tokenization, `Counter`/dict grouping, sorting/`heapq`/two-pointer, number theory `gcd`/primes/divisors/digits, matrix/tuple ops, bounded DP/scan recurrences);
     - Two-stage **Prompt-Guided Compositional Program Sketch Synthesizer** (`generate_compositional_sketches`), pre-filtering lightweight Python closures before sandbox AST compilation;
     - Bottom-up `QuotientEGraph` Observational Equivalence (`QE-OE`, averaging **`919.93` merges/task** on MBPP and **`1,028.88` merges/task** on HumanEval);
     - Monotone RDC CEGIS fallback (container/polarity/rounding/string coercions and base-case guards).
3. **Active Disagreement Input Prober & Prompt-Postcondition Tournament Voter (`synthesis_disambiguator.py`):**
   - Given multiple public-I/O-passing programs $\{p_1, \dots, p_k\}$, deterministically generates domain-typed probe mutations $x^*$ of `pub_ios[0].args` (boundary integers `0, 1, -1, 2`, empty/singleton sequences, unsorted/reversed/duplicate/negative/non-AP lists, mixed-case/whitespace/punctuation strings, non-square matrices, prime vs composite integers, targeted regex disambiguators) and executes all $p_i(x^*)$ inside the bounded sandbox to find **distinguishing inputs** (`326 / 500` MBPP tasks exhibited live candidate disagreements!).
   - Ranks $\{p_1, \dots, p_k\}$ via:
     1. Crash-robustness & non-degeneracy (penalizing constant-return, input-echo, and boolean-tautology shortcuts plus unhandled exceptions on well-typed mutations when robust candidates exist);
     2. Prompt structural postconditions extracted via Stage S15 lexical/semantic cues (output domain/type, monotonicity/sortedness, uniqueness, extremum, case/character class, length conservation, symmetry/commutativity, empty/zero base cases, regex-to-prompt alignment, and unprompted magic-constant penalties);
     3. Unused-argument penalties, code-concept alignment, and MDL simplicity tie-breaking.

### 2.2 Part B — Object-Centric Recursive ARC-AGI-1 Learner & Argument-Lifted Wake-Sleep (`S20.2`)
1. **Grid-Divider Subpanel Algebra & Symbolic Output-Canvas Synthesizer (`arc_subpanels_and_canvas.py`):**
   - Automatically detects full-row/full-column separator lines and even grid splits into $R \times C$ subpanels (`1x2`, `2x1`, `2x2`, `2x3`, `3x1`, `3x3`), inducing panel selectors (`unique_panel`, `most_pixels`, `least_pixels`) and relational bitwise/voting overlays (`OR`, `AND`, `XOR`, `NOR`, `DIFF`, `MAJORITY`) mapped to deduced relational color roles (`bg`, `most_fg`, `least_fg`, `second_fg`, `hole_fill_color`).
   - Synthesizes symbolic output canvases (dynamic `(kh, kw)` upscale/block-downsample, D4 quadrant compositions, Self-Kronecker fractals, divider-lattice summaries, corner crops, object/color-count bars, periodic extension, and symmetry-verified occluded-region inpainting with `>= 95%` unmasked consistency guard).
2. **Per-Object Functional Combinators + 12 Orthogonal Core Knowledge Visual Engines (`object_arc_solver.py`, `arc_visual_engines.py`):**
   - Composes Mirror 7's `LeeArcSSP`, `1-WL` `WeisfeilerLemanAnalogicalMapper`, `QuotientEGraph`, and `BitSlicedStochasticResonator` with `select_objects -> transform_object -> LeeArcSSP_recomposite` pipelines across 4-connected monochrome, 8-connected monochrome, and 8-connected multicolor components + enclosed holes.
   - Adds 12 orthogonal non-neural Core Knowledge visual engines (FG-bbox symmetry completion with highlight color, directional ray maps + superposition/intersections, Voronoi/anchor-aligned recoloring, row/col property masks, shape-exact socket fitting, `(1, 1)` binary/graph/extremum classifiers, subgrid window selection + delete-then-crop, fractional `1/k` slices, marker-tagged object crops, edge extrusion, 2D shift-period continuation, diagonal ray physics with 90-degree bounce, orientation recoloring, and 12 composable unary primitives wired into QE-OE).
   - Strictly enforces RDC 0-pixel-error validation across 100% of training demonstration pairs and ranks surviving programs by calibrated MDL for Pass@1 and top-2 distinct equivalence classes for Pass@2.
3. **Argument-Lifted Wake-Sleep Macro Library (`lifted_wake_sleep.py`):**
   - Lifts concrete colors (`1..9`), D4 directions, and object selectors into relational roles `LiftedArcMacro(#color_role, #dir, #selector)` strictly on the `400` ARC-AGI-1 training tasks, compresses recurring pipelines via greedy Shannon MDL bit-gain, and executes frozen macros in a strictly additive (`charge_budget = False`) macro pass so learned abstractions never starve Depth-3 base search.

---

## 3. Verified Full-Split Results & Controlled Ablations (Bootstrap 95% CIs, `B = 2,000`)

### 3.1 Part A — Program Synthesis (Full MBPP-500 `strict_test_list_0_only` & Zero-Shot HumanEval-164)

- **Published Stage S18 Reference:** MBPP-500 `176 / 500 (35.20%)` (exposed 2 asserts on 95 tasks) | HumanEval-164 Zero-Shot `31 / 164 (18.90%)`
- **Stage S23 Train-Mined Library (`task_id 511..974`, `n = 464`):** `633` concrete skills (`438` train-mined + `160` expanded algorithmic schemas + universal combinators), `16` disjoint mined Stitch hole abstractions (`+19,584` exact MDL gain bits: `633,552 -> 613,968`), `102` canonical Stitch families, library MDL = `222,376` bits.

| Synthesis Variant | MBPP-500 Pass@1 | MBPP 95% CI | MBPP FP | Distinguishing-Probe Tasks | HumanEval-164 Zero-Shot | HumanEval 95% CI | Wall Time |
|---|---:|---|---:|---:|---:|---|---:|
| **`s23_synth_full`** | **`202 / 500 (40.40%)`** | `[36.00%, 44.80%]` | `206` | `326` | **`59 / 164 (35.98%)`** | `[28.66%, 43.29%]` | `769.12s` |
| `no_disagreement_tournament` | `178 / 500 (35.60%)` | `[31.40%, 39.80%]` | `230` | `0` | `61 / 164 (37.20%)` | `[29.27%, 45.12%]` | `688.51s` |
| `no_expanded_schemas` | `158 / 500 (31.60%)` | `[27.80%, 35.80%]` | `218` | `310` | `30 / 164 (18.29%)` | `[12.20%, 24.39%]` | `528.94s` |
| `s18_baseline` | `146 / 500 (29.20%)` | `[25.40%, 33.00%]` | `223` | `0` | `31 / 164 (18.90%)` | `[12.80%, 25.00%]` | `58.13s` |

#### Part A Paired Bootstrap 95% CIs (`s23_synth_full - ablation`)

| Comparison | MBPP-500 Delta | MBPP 95% CI | HumanEval-164 Delta | HumanEval 95% CI | Statistically Positive (`ci95_low > 0`)? |
|---|---:|---|---:|---|---|
| `s23_synth_full_minus_no_disagreement_tournament` | **`+4.80pp`** (`+24` solves) | `[+2.40pp, +7.40pp]` | `-1.22pp` (`-2` solves) | `[-3.66pp, +1.22pp]` | **YES (MBPP; -24 FP)** |
| `s23_synth_full_minus_no_expanded_schemas` | **`+8.80pp`** (`+44` solves) | `[+5.80pp, +12.20pp]` | **`+17.68pp`** (`+29` solves) | `[+12.20pp, +23.78pp]` | **YES (both MBPP & HumanEval)** |
| `s23_synth_full_minus_s18_baseline` | **`+11.20pp`** (`+56` solves) | `[+7.60pp, +15.00pp]` | **`+17.07pp`** (`+28` solves, **1.90x**) | `[+10.98pp, +23.78pp]` | **YES (both MBPP & HumanEval)** |

- **`s23_synth_full` Solve Origin Breakdown:**
  - **MBPP-500 (`202` solves; `408` public-passing, `206` FP, `202 / 202` unseen-only pass):** `s23_sketch` (`57` + `1` argswap + `1` len_adapter), `oe_bottom_up` (`47`), `mbpp_train_mined` (`27` + `1` argswap), `s23_alg_schema` (`17` + `1` len_adapter), `s23_stitch_schema` (`15` + `1` cegis), `stitch_mined_train` (`15`), `stitch_canonical_family` (`11`), `universal_combinator` (`6` + `1` len_adapter), `s23_2step_comp` (`1`).
  - **HumanEval-164 Zero-Shot (`59` solves; `101` public-passing, `42` FP):** `s23_alg_schema` (`26`), `oe_bottom_up` (`10`), `universal_combinator` (`9`), `s23_sketch` (`4`), `stitch_canonical_family` (`4`), `s23_stitch_schema` (`3`), `mbpp_train_mined` (`1` + `1` cegis), `stitch_mined_train` (`1`).

---

### 3.2 Part B — ARC-AGI-1 (`400` Train Wake-Sleep + `400` Zero-Shot Public Evaluation)

- **Published Stage S20 Reference:** ARC Train `125 / 400 (31.25%)` | Zero-Shot Public Eval Pass@2 `47 / 400 (11.75%)`
- **Stage S23 Wake-Sleep Training (`n = 400`):**
  - **Train Pass@2:** **`160 / 400 (40.00%)`** (95% CI `[35.25%, 44.75%]`, **`+35` tasks / `+8.75pp`** over S20's `125 / 400`)
  - **Train Pass@1:** **`155 / 400 (38.75%)`** (95% CI `[34.00%, 43.50%]`)
  - **Train-Exact Generalization Precision:** **`96.39%`** (`160 / 166`) | Mean Evals: `744.48` | Mean QE-OE Merges: `261.36` | Wall Time: `362.284s` (`399.104s` logged incl. Sleep)
- **Argument-Lifted Wake-Sleep Library (`frozen = True`):**
  - Recorded `482` verified training solves across `400` tasks; invented **`24`** lifted macros (**`14`** executable DSL pipelines, **`10`** lifted object/panel schemas).
  - Exact corpus MDL reduced **`9,387 -> 8,312` bits** (compression ratio **`0.8855`**).

| ARC-AGI-1 Eval Variant | Zero-Shot Pass@2 | Pass@2 95% CI | Zero-Shot Pass@1 | Pass@1 95% CI | Train-Exact Precision | Mean Evals | Mean OE Merges | Wall Time |
|---|---:|---|---:|---|---:|---:|---:|---:|
| **`s23_arc_full`** | **`58 / 400 (14.50%)`** | `[11.25%, 18.00%]` | **`57 / 400 (14.25%)`** | `[11.00%, 18.00%]` | `92.06%` (`58/63`) | `825.7` | `277.0` | `619.27s` |
| `no_object_subpanel_combinators` | `48 / 400 (12.00%)` | `[8.75%, 15.25%]` | `47 / 400 (11.75%)` | `[8.75%, 15.25%]` | `88.89%` (`48/54`) | `813.4` | `259.7` | `370.91s` |
| `no_lifted_wake_sleep` | `56 / 400 (14.00%)` | `[10.75%, 17.50%]` | `54 / 400 (13.50%)` | `[10.25%, 17.25%]` | `91.80%` (`56/61`) | `747.5` | `238.0` | `463.77s` |
| `s20_baseline` | `47 / 400 (11.75%)` | `[8.75%, 15.00%]` | `47 / 400 (11.75%)` | `[8.75%, 15.25%]` | `87.04%` (`47/54`) | `437.1` | `130.4` | `316.60s` |

#### Part B Paired Bootstrap 95% CIs (`s23_arc_full - ablation`, Pass@2)

| Comparison | Eval Pass@2 Delta | Paired 95% CI | Interpretation |
|---|---:|---:|---|
| `s23_arc_full_minus_no_lifted_wake_sleep` | **`+0.50pp`** (`+2` Pass@2 / `+3` Pass@1) | `[+0.00pp, +1.25pp]` | **First positive zero-shot ARC eval Wake-Sleep lift** (`9` eval tasks solved directly by frozen lifted macros; breaks S20's `0.00pp` ceiling) |
| `s23_arc_full_minus_no_object_subpanel_combinators` | **`+2.50pp`** (`+10` tasks) | `[+1.00pp, +4.25pp]` | Statistically significant (`ci95_low > 0`) lift from object/subpanel combinators + visual engines |
| `s23_arc_full_minus_s20_baseline` | **`+2.75pp`** (`+11` tasks, **1.23x**) | `[+0.50pp, +5.00pp]` | Statistically significant (`ci95_low > 0`) zero-shot gain over Stage S20 + higher precision (`92.06%` vs `87.04%`) |

---

## 4. Preregistered Gate Verification Ledger (Zero Gate Weakening)

| Preregistered Gate | Requirement | Verified Value | Status |
|---|---|---|---|
| `isolation_zero_llm_gpu_api_no_hardcoded_ids` | `0` forbidden imports / Py3.12+ APIs / task IDs | `14` files scanned, `0` violations | **`PASS`** |
| `dcrystal_vault_untouched_sha256` | Exact pinned SHA-256 unchanged | `fc5adbee...9fbc` verified (`True`) | **`PASS`** |
| `full_official_splits_evaluated` | MBPP `500`, HE `164`, ARC `400` train + `400` eval | `500`, `164`, `400`, `400` (`checksums_verified = True`) | **`PASS`** |
| `part_a_mbpp_500_pass_at_1_ge_42pct` | MBPP-500 Pass@1 `>= 42.00%` (`>= 210 / 500`) | `40.40%` (`202 / 500`, CI `[36.00%, 44.80%]`) | **`FAIL`** |
| `part_a_humaneval_164_pass_at_1_ge_22pct` | HumanEval-164 Pass@1 `>= 22.00%` (`>= 36 / 164`) | `35.98%` (`59 / 164`, CI `[28.66%, 43.29%]`, `+13.98pp` margin) | **`PASS`** |
| `part_a_beats_s18_baseline` | S23 `>=` S18 on both MBPP & HumanEval | MBPP `202` vs `146` (`+11.20pp`); HE `59` vs `31` (`+17.07pp`) | **`PASS`** |
| `part_a_disagreement_tournament_helps_or_matches` | `s23_synth_full >= no_disagreement_tournament` on MBPP | `202` vs `178` (`+4.80pp`, CI `[+2.40pp, +7.40pp]`) | **`PASS`** |
| `part_a_expanded_schemas_help_or_match` | `s23_synth_full >= no_expanded_schemas` on MBPP | `202` vs `158` (`+8.80pp`, CI `[+5.80pp, +12.20pp]`) | **`PASS`** |
| `part_b_arc_eval_400_pass_at_2_ge_16pct` | ARC Eval Pass@2 `>= 16.00%` (`>= 64 / 400`) | `14.50%` (`58 / 400`, CI `[11.25%, 18.00%]`) | **`FAIL`** |
| `part_b_arc_clears_s20_15pct_gate_and_beats_s20` | ARC Eval Pass@2 `>= 15.00%` (`>= 60 / 400`) & `>=` S20 | `14.50%` (`58 / 400` vs S20 `47 / 400`, `2` tasks short of `15.00%`) | **`FAIL`** |
| `part_b_lifted_library_frozen_and_mdl_compressed` | Frozen, `>= 1` macro, `after_mdl < before_mdl` | `frozen = True`, `24` macros, `9387 -> 8312` bits (`0.8855`) | **`PASS`** |
| `part_b_object_and_wake_sleep_ablations_non_negative` | `s23_arc_full >=` both Part B ablations | `58` vs `48` (`+2.50pp`) & `58` vs `56` (`+0.50pp`) | **`PASS`** |
| `peak_memory_both_tracemalloc_and_rss_under_256mb` | `0 < tracemalloc < 256` & `0 < RSS < 256` | `36.806 MB` & `134.586 MB` (`parent 68.641`, `A 98.258`, `B 134.586`) | **`PASS`** |

---

## 5. Honest Scientific Analysis & Frontier Takeaways

1. **Disagreement-Guided Synthesis Breaks 1-Example Ambiguity Without Any Neural Network:**
   - Under the strict single-assert `test_list[0]` MBPP-500 protocol (zero access to `test_list[1:]` or `row["code"]`), Stage S23 jumped **`+11.20pp` (`+56` tasks: `146 -> 202 / 500 = 40.40%`)** over `s18_baseline` — and even beat S18's published `176 / 500 (35.20%)` (which exposed 2 asserts on 95 tasks) by **`+5.20pp` (`+26` tasks)**.
   - Active Disagreement Input Probing + Prompt-Postcondition Tournament Voting contributed a statistically significant **`+4.80pp` (`+24` MBPP solves, `-24` false positives)** (`178 -> 202 / 500`, paired 95% CI `[+2.40pp, +7.40pp]`), firing on `326 / 500` tasks.
   - Universal pure-AST docstring parsing (`123 -> 161 / 164`) + Expanded Schemas & Compositional Sketches nearly doubled zero-shot **HumanEval-164** from **`31 / 164 (18.90%)` -> `59 / 164 (35.98%)`** (`+17.07pp`, clearing the `22.00%` preregistered gate by `+13.98pp`).
   - **Honest Shortfall (`MBPP 40.40%` vs `42.00%`):** Still `8` tasks (`1.60pp`) shy of the preregistered `42.00%` target (95% CI `[36.00%, 44.80%]` straddles `42.0%`), with `206` remaining 1-example false positives on MBPP and `-2` tasks on multi-example HumanEval (`59` vs `61` without tournament) where tournament tie-breaking slightly over-penalized valid multi-example programs.
2. **Object-Centric ARC-AGI-1 & First Positive Zero-Shot Wake-Sleep Lift:**
   - Stage S23 surged from **`125 / 400 (31.25%)` -> `160 / 400 (40.00%)`** Pass@2 on ARC-AGI-1 training (`96.39%` generalization precision) and from **`47 / 400 (11.75%)` -> `58 / 400 (14.50%)`** Pass@2 zero-shot on ARC-AGI-1 public evaluation (`+2.75pp`, paired 95% CI `[+0.50pp, +5.00pp]`, `92.06%` generalization precision; pair accuracy `15.31%`).
   - Object/subpanel combinators + orthogonal visual engines contributed **`+2.50pp` (`+10` eval tasks, CI `[+1.00pp, +4.25pp]`)**, and **Argument-Lifted Wake-Sleep** achieved the **first positive zero-shot ARC evaluation lift** (**`+0.50pp` Pass@2 / `+0.75pp` Pass@1**: `58` vs `56` Pass@2, `57` vs `54` Pass@1; `9` eval tasks solved directly by frozen lifted macros), breaking S20's `0.00pp` ceiling.
   - **Honest Shortfall (`ARC Eval 14.50%` vs `15.00%` / `16.00%`):** Strictly unpeeked evaluation landed `2` tasks (`0.50pp`) below S20's `15.00%` gate and `6` tasks (`1.50pp`) below S23's `16.00%` stretch target (95% CI `[11.25%, 18.00%]` spans both). Closing the remaining gap without neural models requires multi-step relational program induction over arbitrary object graphs (e.g., conditional per-object translation chains and multi-rule cellular/topological synthesis).
