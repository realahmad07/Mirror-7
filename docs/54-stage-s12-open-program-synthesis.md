# Mirror 7 — Stage S12: Open-Ended Compositional Program Synthesis & Library Invention (MBPP + HumanEval)

- **Protocol Version:** `s12-open-program-synthesis-v1`
- **Verdict:** `S12_OPEN_SYNTHESIS_NONZERO_FOUNDATION_PASSED__FULL_GPT_CODING_PARITY_NOT_CLAIMED` (**`8 / 8` gates PASS**)
- **Execution Mode:** `real_mbpp_and_humaneval` (CPU-only, `0` GPU, `0` pretrained LLMs, `0` external AI APIs, `0` neural training)
- **Peak `tracemalloc` Heap:** **`16.682 MB`** (`< 128 MB` budget) | **Wall Time:** `35.365s` (all 4 variants across 284 tasks)
- **Reproducible Code & Tests:** `research/open_synthesis_s12/` (`2 / 2` pytest PASS), summary JSON `research/open_synthesis_s12/reports/s12_summary.json`

## 1. Benchmark Discipline & Zero-Leakage Guarantee

- **MBPP (`CC-BY-4.0`, SHA-256 `ccf64ceae9c5403bf50a044cb6d505bfd2a2963ee58338ba268fd65beab92a9f`):**
  - Strictly disjoint official splits: **Train** = `374` tasks (`task_id >= 601`), **Held-Out Test** = `120` tasks (`task_id 11..510`).
  - At synthesis time, the learner sees ONLY the natural-language prompt, function signature, and `test_list[0]` (plus `test_list[1]` only for boolean outputs to prevent trivial constant returns). Final Pass@1 is graded strictly against ALL `test_list + challenge_test_list` inside an AST-audited, step-bounded (`_BoundedStepInjector` + `_SafePowRewriter` + `_SafeItertoolsProxy`) sandbox.
- **HumanEval (`MIT`, SHA-256 `b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef`):**
  - **100% Zero-Shot** across all `164` tasks (ZERO HumanEval training examples, ZERO hardcoded task IDs or solutions). Evaluated strictly against each task's hidden `check(candidate)` harness.

## 2. Architecture: SHARD + ITL AST Library Invention + Two-Pass Monotone RDC CEGIS

1. **ITL Anti-Unification AST Library Mining:** Parses all `374` MBPP train-split solutions into canonical alpha-renamed AST templates (`_s12_fn(_s12_a0, ...)`), auditing every candidate with `ZeroTrustSandboxJudge.is_ast_safe`. Mined **`355` reusable AST skills** (`456` total library skills, compressed MDL `121,624` bits).
2. **SHARD 10,240-Bit BSC Structural Skill Ranking:** Encodes prompt content tokens + function arity + inferred public I/O argument/return types into 10,240-bit Binary Spatter Code hypervectors (`bundle10240`, `permute10240`, `hamming_sim10240`) to rank skills without neural embeddings.
3. **Two-Pass Monotone RDC Counterexample-Guided Repair (CEGIS):**
   - *Pass 1* searches all top-ranked pre-compiled library skills for an exact public-I/O pass first (preventing 1-example heuristic repair from preempting an exact match).
   - *Pass 2* applies counterexample-witnessed container/order/polarity/type wraps (`tuple`, `sorted`, `not`, `abs`, `round`, case normalization) to recorded near-misses only when Pass 1 abstains, followed by *Pass 3* 2-step skill composition `g(f(x))`.

## 3. Verified Held-Out Results & Ablations

- **Prior Mirror 7 MBPP Baseline (S0–S10 audit):** `0 / 20 (0.00%)`

| Variant | MBPP Held-Out Pass@1 (`n=120`) | MBPP Mean Evals | HumanEval Zero-Shot Pass@1 (`n=164`) | Library MDL Bits |
|---|---:|---:|---:|---:|
| **`s12_shard_itl_rdc_full`** | **`30 / 120 (25.00%)`** | `53.73` | **`13 / 164 (7.93%)`** | `121,624` |
| `ablation_no_train_library` | `20 / 120 (16.67%)` (`-8.33pp`) | `47.32` | `13 / 164 (7.93%)` | `15,320` |
| `ablation_no_cegis_repairs` | `28 / 120 (23.33%)` (`-1.67pp`) | `48.92` | `12 / 164 (7.32%)` (`-0.61pp`) | `121,624` |
| `ablation_no_shard_ranking` | `23 / 120 (19.17%)` (`-5.83pp`) | `69.62` (`+29.6%` evals) | `14 / 164 (8.54%)` | `121,624` |

## 4. Key Scientific Findings & Honest Frontier Scope

- **Every Core Pillar Contributed Measurable Held-Out Gain:**
  - ITL MBPP-train AST mining added **`+10` held-out MBPP solves (`+8.33pp`)** purely from disjoint train code.
  - SHARD 10,240-bit BSC ranking added **`+7` held-out MBPP solves (`+5.83pp`)** while cutting candidate evaluations by **`-22.8%`** (`53.73` vs `69.62`).
  - Two-pass monotone RDC CEGIS added **`+2` held-out MBPP solves** and **`+1` zero-shot HumanEval solve** (`13/164`, including `HumanEval/13`, `23`, `27`, `30`, `31`, `34`, `35`, `45`, `48`, `55`, `57`, `58`, `60`).
- **Honest Non-Claim:** `25.00%` MBPP and `7.93%` HumanEval represent a genuine CPU-native, zero-LLM breakthrough over Mirror 7's prior `0/20` baseline, **not** parity with frontier neural coding LLMs. Multi-function dynamic programming, stateful graph/regex parsers, and complex natural-language algorithm synthesis without matching library skeletons remain unsolved without deeper AST-level enumerative synthesis and semantic spec decomposition.
