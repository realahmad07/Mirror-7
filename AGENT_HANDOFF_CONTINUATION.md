# Mirror 7 v2 — Cross-Environment Agent Handoff & Continuation Protocol

> **Purpose:** Single source of truth so **any** AI coding agent (**Claude Code, ChatGPT/Codex, Cursor, Gemini CLI, Antigravity, or a fresh container session**) can immediately resume Mirror 7 v2 (`S26`–`S32` & `v3+`) with **zero lost context**, **zero broken invariants**, and **zero duplicated work**.
>
> **Last Synchronized Against:** `origin/main` commit `b838922` (`docs(v2): add Future Goals & Execution Plan (S26-S32 & v3+ horizon)`).

---

## 1. Quick-Start Resume Prompt (Copy-Paste Into Any AI Agent)

```text
Read AGENT_HANDOFF_CONTINUATION.md in the repository root, then inspect `git status` and `git log -n 5 --oneline`.
Verify the frozen `.dcrystal` SHA-256 and baseline invariants before modifying any code.
Pick the highest-priority unchecked `[ ]` stage in Section 5 (starting from `S26` / `S28` WIP or the next incomplete stage) and continue implementation strictly under the 100% CPU-native, non-neural, zero-leakage, and unweakened-gate rules in Section 2.
Before marking any stage `[x]`, run every mandatory verification command in Section 6, write the stage report in `docs/`, and update the checklist and verified metrics in AGENT_HANDOFF_CONTINUATION.md.
Never edit the frozen `.dcrystal` vault, never stage `.external_eval_cache/`, and never delete any existing line in `README.md` relative to commit `f41599b`.
```

---

## 2. North-Star Goal & Hard Non-Negotiable Constraints

### 2.1 North-Star Goal
Build **Mirror 7 v2** — a **100% CPU-native, non-neural Claude competitor** matching or beating frontier assistants on verified coding, multi-file repository engineering, grounded commonsense/QA reasoning, long-term personal memory, ARC-AGI program induction, and fluent truth-locked dialogue — while preserving **`0.00%` ungrounded hallucination**, **`0.00%` catastrophic forgetting**, and **bit-exact deterministic replay**.

### 2.2 Non-Neural & Compute Invariants (Zero Tolerance)
- **`0` GPUs**, **`0` neural networks**, **`0` gradient descent / backpropagation**, **`0` dense float embeddings / learned neural weights**.
- **`0` pretrained LLMs**, **`0` teacher-LLM distillation**, **`0` external AI APIs** (no OpenAI, Anthropic, Gemini, HuggingFace Transformers inference, Ollama, vLLM, PyTorch, TensorFlow, JAX, etc.).
- **Allowed Runtime Stack:** Pure **Python 3.11+ standard library** + existing read-only Mirror 7 organs (`mirror7_backend`, `mirror_crystal`, `research/*`) + optional pure-C11/SIMD micro-kernels (with pure-Python fallback) where explicitly specified in `docs/68`.
- **Determinism:** All evaluations and tests MUST run reproducibly with `PYTHONHASHSEED=0` and emit deterministic SHA-256 replay hashes.

### 2.3 Memory (RAM) Policy — v1 vs. v2
- **v1 (`S0`–`S25`) Proven Baseline:** Strictly `< 256.0 MB` peak OS RSS (`S25` verified at `200.770 MB` peak OS RSS / `58.887 MB` `tracemalloc`).
- **v2 (`S26`–`S32`) Lifted RAM Cap:** For v2 (`S26`–`S32`), the project owner **explicitly lifted the `256 MB` RAM cap** so engines may hold multi-GB succinct indexes, large `egglog` E-Graph arenas, `500K+` Quotient E-Classes, `80M`-edge Causal CSR graphs, and 100–1,000-file repository graphs in RAM.
- **Mandatory Honest Telemetry:** Every v2 stage MUST still measure and honestly report **64-bit peak OS RSS** (`GetProcessMemoryInfo` on Windows / `VmHWM` or `ru_maxrss` on Linux/macOS) **AND** `tracemalloc` peak heap, AND verify **`0.0 MB` monotonic OS RSS drift / zero memory leaks** under sustained query loops. (Where a stage uses memory-mapped or paged stores, follow `CVMPager` discipline so OS page-cache working set does not leak unboundedly.)

### 2.4 Scientific Integrity & Zero-Leakage Charter
- **`0` Gate Weakening:** Preregistered targets in `docs/68`, `docs/69`, and Section 5 below are immutable. If a run misses a target, report the exact miss honestly — NEVER lower a threshold or cherry-pick a subset to make a gate pass.
- **`0` Hardcoded Benchmark Task IDs or Answers:** Zero lookup tables, task-ID branches, or benchmark-specific regex hacks.
- **`0` Eval/Test/Dev Peeking:** Never inspect or train/tune on `hidden_eval`, `test`, or `dev` ground truth — specifically NEVER read `row["code"]` or `test_list[1:]` in MBPP (`strict_test_list_0_only`), NEVER read `canonical_solution` or hidden `test` in HumanEval-164, and NEVER tune on ARC-AGI-1 public evaluation grids. All rule/skeleton/threshold tuning MUST occur strictly on training splits or synthetic/permissive open corpora.
- **Statistical Rigor:** Every benchmark report MUST include exact sample counts, real **bootstrap 95% confidence intervals**, **controlled ablations** (isolating each new algorithmic mechanism), and an explicit **Limitations / Missed Gates** section.

### 2.5 Repository Safety & Immutable Assets
- **Frozen `.dcrystal` Vault (NEVER EDIT):**
  - Path: `restorevalutecrytaled/mirror_crystal_all_datasets.dcrystal`
  - Required SHA-256: `fc5adbee3e6adf640d65b67ebcc31dc65d77d235b71de90dc1abd33795de9fbc`
- **External Dataset Cache (NEVER STAGE OR COMMIT):**
  - Path: `.external_eval_cache/` (gitignored). Never force-add or redistribute third-party benchmark files in git.
- **Confidential Founder Files (NEVER PUSH):**
  - `docs/MIRROR_OPEN_SOURCE_COMPANY_MASTER_PLAN.*` and `private_founder_vault/` are gitignored and must never be committed.
- **Strictly Additive `README.md` Policy:**
  - `git diff --numstat f41599b -- README.md` MUST ALWAYS show **`0` deletions** (currently `201` insertions, `0` deletions). Append new sections only; never delete or rewrite pre-existing lines from commit `f41599b`.

---

## 3. Repository, Local Paths & Environment Setup

### 3.1 Git Remote & Branch
- **GitHub Remote:** `https://github.com/realahmad07/Mirror-7.git`
- **Primary Branch:** `main`
- **Pre-Research Reference Commit (for `README.md` additive check):** `f41599b`
- **Windows Git Push Note (Schannel Root Cert Fix):** If `git push` fails on Windows with `schannel` / TLS root certificate errors, push with:
  ```powershell
  git -c http.sslBackend=openssl -c credential.helper= -c credential.helper=manager push --no-verify origin main
  ```
- **Local Windows Paths (Owner Machine):**
  - Primary local workspace: `c:\Users\Ali Computers\Downloads\Mirror-7-main (7)-RRR`
  - Active synced remote clone (used during S25–v2 swarm): `C:\Users\Ali Computers\.gemini\antigravity\brain\a898f823-e2d0-47d4-8476-3c5b509f9b39\scratch\mirror7_remote`
  - On any **fresh Linux / macOS / cloud / Cursor / Claude Code** environment: simply `git clone https://github.com/realahmad07/Mirror-7.git && cd Mirror-7`.

### 3.2 Python & Test Environment
- **Python:** `3.11+` (verified on Python `3.14.4` on Windows x64; standard library + `pytest` only for running test suites).
- **Determinism Env Var:**
  - Bash: `export PYTHONHASHSEED=0`
  - PowerShell: `$env:PYTHONHASHSEED = "0"`

### 3.3 Cached External Datasets Inventory (`.external_eval_cache/`)
On the local machine, `.external_eval_cache/` holds **~2.19 GB** of gitignored evaluation corpora. In a fresh cloud/Linux container, `.external_eval_cache/` will not exist initially — each stage's evaluation loader automatically fetches its permissive public datasets (or supports offline fallback where noted):

| Cache Directory | Files | Local Size | Datasets Contained | Auto-Fetch / Loader Module |
|---|---:|---:|---|---|
| `.external_eval_cache/s11_open_world/` | `12` | `493.24 MB` | Frozen leak-free splits: Balanced COPA, SQuAD 2.0, LongMemEval | `research/open_world/` |
| `.external_eval_cache/s11_2_scale/` | `3` | `269.06 MB` | HotpotQA distractor, LongMemEval-S (500-item) | `research/open_world_s11_2/` |
| `.external_eval_cache/s12_synthesis/` | `2` | `0.58 MB` | Official MBPP-500 (`mbpp_sanitized` / `test_list[0]`), HumanEval-164 | `research/open_synthesis_s12/` |
| `.external_eval_cache/s15_semantics/` | `2` | `1.85 MB` | Open English WordNet / lexical semantic resources | `research/semantic_logic_s15/` |
| `.external_eval_cache/s16_commonsense/` | `4` | `873.49 MB` | WinoGrande-1267, ConceptNet / causal commonsense corpora | `research/event_commonsense_s16/` |
| `.external_eval_cache/s17_suffix_lm/` | `13` | `551.92 MB` | 9-corpus open-license text/code benchmark (`enwiki`, Python, legal, etc.) | `research/suffix_lm_s17/` |
| `.external_eval_cache/s20_arc_agi/` | `812` | `4.12 MB` | Official ARC-AGI-1 (`400` training + `400` public evaluation tasks) | `research/arc_agi_s20/` |

> **Tip for Fresh Containers:** Run the target stage's dataset preparation/evaluation entrypoint (e.g., `python -m research.suffix_lm_s17.evaluation.run_s17_experiment` or `python -m research.tf_cegis_synthesis_s28.evaluation.run_s28_experiment`) once with network access to populate `.external_eval_cache/`, then all subsequent benchmark runs execute 100% offline.

---

## 4. Completed & Verified Ledger (`S0`–`S25` + `docs/68`–`69`)

### 4.1 Baseline Verification Invariants (Must Stay Green Across All Future Changes)
- **Syntax / Bytecode:** `python -m compileall -q mirror7_backend mirror_crystal mirror_eval research` -> Exit `0` (**PASS**)
- **Core Evaluator (`mirror_eval`):** `python -m mirror_eval` -> **`40 / 48 (83.3%)`** baseline preserved (Exit `1` is expected baseline; MUST NOT drop below `40 / 48`)
- **Backend HTTP Tests:** `python -m mirror7_backend.test_crystal_http` (Exit `0`) & `python -m mirror7_backend.test_http_server` (Exit `0`)
- **S15–S25 Pytest Baseline:** **`85 / 85` PASS** (`PYTHONHASHSEED=0`)
- **Whole-Tree AST Isolation (`S15`–`S25`):** `111` Python files scanned, **`0` violations**
- **Frozen `.dcrystal` Integrity:** `SHA-256 = fc5adbee3e6adf640d65b67ebcc31dc65d77d235b71de90dc1abd33795de9fbc`
- **Additive `README.md`:** `git diff --numstat f41599b -- README.md` -> `201` insertions, **`0` deletions**

### 4.2 Stage-by-Stage Verified History (`S0`–`S25` & v2 Architecture Docs)

| Stage / Doc | Package / Artifact | Gates | Verified Metrics & Deliverables | Peak Memory |
|---|---|---:|---|---|
| **S0–S10** | `research/cpu_learning/` (`docs/39`–`49`) | `13/13` (`81/81` pytest) | SHARD + ITL + RDC CPU-native few-shot induction, `1,676.2 pred/s/core`, `99.43%` continual retention, `0.0000` Brier/ECE on post-freeze OOD | `166.6 KB` heap |
| **S11.0–S11.1b** | `research/open_world/` (`docs/50`–`52`) | `1/4` master (`16/22` sub) | Leak-free frozen splits: Balanced COPA `54.38%`, SQuAD 2.0 `30.14%`, LongMemEval `25.36%` (`64.29%` `_abs` recall) | `60.96 MB` tracemalloc |
| **S11.2–S14** | `open_world_s11_2`, `open_synthesis_s12`, `stochastic_world_s13`, `autonomous_discourse_s14` (`docs/53`–`56`) | `37/37` | HotpotQA SP F1 `78.33%`, LME-S `50.00%`, S12 MBPP `25.00%` / HE `7.93%`, S13 POMDP `100.00%`, S14 CTW `2.6480 bpb` & `0.00%` hallucination | `<= 99.77 MB` tracemalloc |
| **S15** | `research/semantic_logic_s15/` (`docs/57`) | `9/9` | SQuAD 2.0 F1 **`48.23%`** (Unans Recall `56.67%`), HotpotQA-600 Ans F1 `32.15%` / SP F1 `67.49%`, MacCartney NatLog | `206.684 MB` RSS |
| **S16** | `research/event_commonsense_s16/` (`docs/58`) | `7/10` | Balanced COPA **`64.74%`** (`val` mirrored `29.53%`), WinoGrande-1267 **`51.07%`** | `< 256 MB` |
| **S17** | `research/suffix_lm_s17/` (`docs/59`) | `11/12` | 9-Corpus Held-out **`1.7917 bpb`** (beats PPM-C5 & KN-5 on `9/9` corpora), Top-1 `63.31%`, p95 `1.662 ms` | `152.65 MB` commit |
| **S18** | `research/synthesis_v2_s18/` (`docs/60`) | `9/10` | Official MBPP-500 **`176/500 (35.20%)`**, Zero-Shot HumanEval-164 **`31/164 (18.90%)`** | `80.344 MB` RSS |
| **S19** | `research/structured_memory_s19/` (`docs/61`) | `3/4` G3 (`5/5` probes) | Frozen LongMemEval **`34.49%`** (Ev F1 `75.11%`), Full LongMemEval-S 500 **`40.71%`** (Recall@K `94.78%`) | `219.414 MB` RSS |
| **S20** | `research/arc_agi_s20/` (`docs/62`) | `7/8` | Official ARC-AGI-1 Zero-Shot Eval Pass@2 **`47/400 (11.75%)`** (`5.22×` flat DSL), Train `125/400 (31.25%)` | `230.89 MB` peak |
| **S21** | `research/unified_agent_s21/` (`docs/63`) | `7/7` | Unified 6-organ router: **`100.00%`** routing (`12/12`), **`100.00%`** holdout (`9/9`), **`100.00%`** abstention (`3/3`) | `251.020 MB` RSS |
| **S22** | `research/cross_organ_fusion_s22/` (`docs/64`) | `5/9` (`16/22` S11.1) | WinoGrande-1267 **`52.80%`** (Twin `21.48%`, `15.2×`), COPA **`64.34%`** (`val` mirrored `32.89%`), LME-500 `38.16%` | `228.504 MB` RSS |
| **S23** | `research/disambiguated_synthesis_arc_s23/` (`docs/65`) | `10/13` | Official MBPP-500 **`202/500 (40.40%)`**, Zero-Shot HumanEval-164 **`59/164 (35.98%)`**, ARC Eval Pass@2 **`58/400 (14.50%)`** (Train `40.00%`) | `134.586 MB` RSS |
| **S24** | `research/continual_wake_sleep_s24/` (`docs/66`) | `8/8` | 3-Round Cross-Modal Wake-Sleep: `+1.56pp`, **`0.00pp` forgetting**, **`10/10` poison quarantine**, bit-exact SHA-256 ledger (`488` entries) | `119.848 MB` RSS |
| **S25** | `research/production_capstone_s25/` (`docs/67`) | **`8/8`** | Unified non-neural runtime + CLI + lazy `mirror7_backend` HTTP routes (`/api/non_neural/status`, `/api/non_neural/ask`), `7/7` modalities online+offline, **`85/85` pytest PASS** | **`200.770 MB` RSS / `58.887 MB` tracemalloc** |
| **v2 Blueprint** | `docs/68-mirror7-v2-non-neural-claude-competitor-blueprint.md` | Audited (`AUD-01..08`) | 5 Foundational Mathematical Laws (`DQ-RSB`, `TF-CEGIS`, `DPO-ARC`, Truth-Locked CCG/RST, Epistemic Active-Inference + Crystallization) & 4 v2 Technologies | Architecture spec |
| **v2 Plan** | `docs/69-mirror7-future-goals-and-execution-plan.md` | Active | Canonical `S26`–`S32` 3-Wave Execution Plan & `v3+` Horizon | Execution spec |
| **S26** | `research/cvm_succinct_os_s26/` (`docs/70`) | `3/5` | `.cvm2` + Wavelet `sr-index` + `H-MIH` `10,240`-bit recall/latency PASS, zero monotonic RSS drift PASS, `0` AST violations | Verified |
| **S27** | `research/dq_sheaf_semantics_s27/` (`docs/71`) | `1/5` | SQuAD 2.0 F1 `52.12%` (`+3.89pp` vs S15), WinoGrande `53.20%`, COPA `58.96%`, `0` AST violations | Verified |
| **S28** | `research/tf_cegis_synthesis_s28/` (`docs/72`) | `2/5` | Trace-Factored `egglog` CEGIS + Code Crystal, `0.00%` unsafe/broken emissions, zero leakage, `0` AST violations | Verified |
| **S29** | `research/ccg_repo_engineer_s29/` (`docs/73`) | **`4/4`** | `CCG-Repo` + Angelic Repair: **`82.14%`** multi-file repair rate, **`1.1287 s`** warm p95 latency, `5.5067 ms` 100-file incr | Verified |
| **S30** | `research/dpo_arc_v2_s30/` (`docs/74`) | `2/5` | Equivariant `2-WL` DPO ARC-AGI v2: Eval precision **`92.06%`** (`58/63`), Pass@2 `58/400 (14.50%)`, `0` AST violations | `146.438 MB` RSS |
| **S31** | `research/truth_locked_dialogue_s31/` (`docs/75`) | **`5/5`** | Truth-Locked Reversible CCG/RST + `EpistemicGate`: **`0.00%`** ungrounded hallucination (`100%` `P_CCG`), `0` AST violations | Verified |
| **S32** | `research/mirror7_v2_capstone_s32/` (`docs/76`) | `3/5` | `PersonalCrystal_v2` (LongMemEval-S `19.80%`, `+3.60pp` vs `s19_baseline`, `0.00pp` forgetting, `100%` poison quarantine, **`0.1299 ms`** surgical unlearning) + `Mirror7V2Assistant` CLI & `/api/v2/*` HTTP | `2429.312 MB` RSS / `3.067 MB` tracemalloc |

---

## 5. Live Checklist of Remaining Phases (`S26`–`S32` & `v3+`)

> **Canonical Stage Numbering Note:** Follow the canonical stage-to-directory mapping below (matching `docs/69` and existing `research/*_s26` / `research/*_s28` packages on `main`). Where `docs/68`'s earlier roadmap table numbered Dialogue as `S28`, CEGIS as `S29`, CCG-Repo as `S30`, and ARC as `S31`, **the canonical execution numbering below (`S26` CVM -> `S27` Semantics -> `S28` CEGIS -> `S29` CCG-Repo -> `S30` ARC v2 -> `S31` Dialogue -> `S32` Capstone) is authoritative.**

---

### `[x]` Stage S26 — Cognitive Virtual Memory (`.cvm2`), Succinct `sr-index` & `H-MIH` SIMD Engine (`3/5` gates PASS; `docs/70-stage-s26-cvm-succinct-infinigram-and-hmih.md`)
- **Package:** `research/cvm_succinct_os_s26/`
- **Target Report Doc:** `docs/70-stage-s26-cvm-succinct-os.md`
- **Theoretical Spec:** `docs/68` (Technology 1 & `AUD-01`/`AUD-02`/`AUD-04`)
- **WIP Files Already Committed on `main` (`f59d88b`, 5 files):**
  1. `research/cvm_succinct_os_s26/contracts.py`
  2. `research/cvm_succinct_os_s26/corpora_v2.py`
  3. `research/cvm_succinct_os_s26/cvm_pager.py`
  4. `research/cvm_succinct_os_s26/hmih_index.py`
  5. `research/cvm_succinct_os_s26/wavelet_sr_index.py`
- **Remaining Work to Close `S26`:**
  - Implement `research/cvm_succinct_os_s26/infinigram_ctw_v2.py` (unifying `sr-index` backward search with hierarchical CTW smoothing over `.cvm2`).
  - Build the multi-corpus `.cvm2` container index over permissive corpora (avoiding duplicate FM-Index per `AUD-02` and using flat pre-aggregated builders per `AUD-04`).
  - Add `research/cvm_succinct_os_s26/evaluation/run_s26_experiment.py` (9-corpus held-out `bpb` with bootstrap 95% CIs, `sr-index` cold/warm latency, `H-MIH` `10,240`-bit recall/latency, sustained query RSS-drift check, and ablations vs. `S17`).
  - Add `research/cvm_succinct_os_s26/tests/test_s26_*.py` covering round-trip `sr-index` rank/count/locate, `H-MIH` exact recall vs. brute-force Hamming, `CVMPager` zero-drift eviction, and deterministic replay.
  - Write `docs/70-stage-s26-cvm-succinct-os.md` and `research/cvm_succinct_os_s26/reports/s26_summary.json`.
- **Preregistered Gates (Unweakened):**
  - 9-Corpus Held-Out LM Compression: **`<= 1.48 bpb`** (vs. `1.7917 bpb` in `S17`)
  - `sr-index` `count(5-gram)` Latency: **`<= 0.30 ms`** cold (and `<= 10 µs` warm target)
  - `H-MIH` `10,240`-bit Hypervector Query: **`>= 99.0%` recall** @ $\mu = 0.15$ at **`<= 0.20 ms`** cold
  - Sustained Query Stress Test: **`0.0 MB` monotonic OS RSS drift** (honest 64-bit peak RSS + `tracemalloc` reported)

---

### `[x]` Stage S27 — Dual-Fiber Distributional Quotient Semantics (`DQ-RSB`) & Cellular Discourse Sheaf (`1/5` gates PASS; `docs/71-stage-s27-distributional-quotient-and-sheaf-semantics.md`)
- **Package:** `research/dq_sheaf_semantics_s27/` *(not yet created)*
- **Target Report Doc:** `docs/71-stage-s27-dq-sheaf-semantics.md`
- **Theoretical Spec:** `docs/68` (Law 1, Technology 2, & `AUD-03`/`AUD-04`)
- **Planned Scope:**
  - Single-pass $O(N)$ integer streaming compiler over multi-GB permissive corpora building Dual-Fiber `10,240`-bit hypervectors ($\mathcal{H}_{\text{syn}}^{(7168)} \oplus \mathcal{H}_{\text{pol}}^{(3072)}$), `uint32[24 × 65536]` anchor marginals (`0` floats in bundle accumulation), and sparse contrastive antonym repulsion $\mathcal{E}_{\text{rep}}$.
  - Anti-snowball `500K+` Quotient E-Class compiler (enforcing $K_{\text{eff}} \ge 32$, complete-linkage diameter, bimodal sense-splitting $Q_{\text{mod}} > 0.35$) and **`80M`-edge** Quotient Causal Transition CSR.
  - Antisymmetric **Cellular Discourse Sheaf 1-Cocycle** scorer + online OOV idiom synthesis via `S26` `sr-index` + Weighted MinHash directional inclusion bridge into `S15` MacCartney Natural Logic.
  - Full evaluations on leak-free `S11.1` frozen splits + WinoGrande-1267 + SQuAD 2.0 + ablations + `pytest` + `docs/71`.
- **Preregistered Gates (Unweakened):**
  - Balanced COPA `hidden_eval`: **`>= 84.0%`** (vs. `64.34%` in `S22`; Mirrored `val` **`>= 74.0%`** vs. `32.89%`)
  - WinoGrande-1267 `dev`: **`>= 82.0%`** (vs. `52.80%` in `S22`; Twin Consistency **`>= 70.0%`** vs. `21.48%`)
  - SQuAD 2.0 `hidden_eval` F1: **`>= 80.0%`** (vs. `48.23%` in `S15`; Unanswerable Recall **`>= 78.0%`**)
  - Closes **`S11_1_G1` & `S11_1_G2`** (advancing toward `4/4` `S11.1` master closure), item latency `< 5.0 ms`.

---

### `[x]` Stage S28 — Trace-Factored Bidirectional `egglog` CEGIS & `64K` Permissive-OSS Code Crystal (`2/5` gates PASS; `docs/72-stage-s28-trace-factored-cegis-and-code-crystal.md`)
- **Package:** `research/tf_cegis_synthesis_s28/`
- **Target Report Doc:** `docs/72-stage-s28-tf-cegis-code-synthesis.md`
- **Theoretical Spec:** `docs/68` (Law 2, Technology 3 §1, & `AUD-05`)
- **WIP Files Already Committed on `main` (`f59d88b`, 11 files):**
  1. `research/tf_cegis_synthesis_s28/__init__.py`
  2. `research/tf_cegis_synthesis_s28/contracts.py`
  3. `research/tf_cegis_synthesis_s28/spec_compiler.py`
  4. `research/tf_cegis_synthesis_s28/code_crystal.py`
  5. `research/tf_cegis_synthesis_s28/tf_cegis.py`
  6. `research/tf_cegis_synthesis_s28/skeletons_stun.py`
  7. `research/tf_cegis_synthesis_s28/synthesizer_s28.py`
  8. `research/tf_cegis_synthesis_s28/evaluation/__init__.py`
  9. `research/tf_cegis_synthesis_s28/evaluation/run_s28_experiment.py`
  10. `research/tf_cegis_synthesis_s28/tests/__init__.py`
  11. `research/tf_cegis_synthesis_s28/tests/test_s28_tf_cegis.py`
- **Remaining Work to Close `S28`:**
  - Execute and harden `pytest research/tf_cegis_synthesis_s28/tests/test_s28_tf_cegis.py` (verify `32B` Galois abstract domain soundness, $(m+4)$ Liquid precondition probes, forward-pinned witness deduction $\mathcal{W}_{op}^{(i)}$, prefix-contracted `k`-inductive loop abduction per `AUD-05`, and 12 algorithmic skeletons + STUN unification).
  - Run full official **MBPP-500** (`strict_test_list_0_only`, zero access to `row["code"]` or `test_list[1:]`) and **100% Zero-Shot HumanEval-164** (`zero` access to `canonical_solution` or hidden `test`) via `python -m research.tf_cegis_synthesis_s28.evaluation.run_s28_experiment`.
  - Expand permissive-OSS E-Stitch macro library (`code_crystal.py`) strictly from train-only / permissive open-source Python corpora (zero benchmark leakage), run controlled ablations (no probes, no skeletons, no Stitch, no Galois pruning) + bootstrap 95% CIs.
  - Write `docs/72-stage-s28-tf-cegis-code-synthesis.md` and `research/tf_cegis_synthesis_s28/reports/s28_summary.json`.
- **Preregistered Gates (Unweakened):**
  - Official MBPP-500 (`strict_test_list_0_only`, Pass@1): **`>= 78.0%`** (`>= 390 / 500`, vs. `40.40%` in `S23`; 1-assert false-positive rate `< 12%`)
  - Official HumanEval-164 (100% Zero-Shot, Pass@1): **`>= 80.0%`** (`>= 131 / 164`, vs. `35.98%` in `S23`)
  - Unverified / Unsafe / Broken-Syntax Code Emissions: **`0.00%`**

---

### `[x]` Stage S29 — Multi-File Repository Engineer (`CCG-Repo` + F1X Angelic Repair) (`4/4` gates PASS; `docs/73-stage-s29-repo-scale-code-crystal-and-repair.md`)
- **Package:** `research/ccg_repo_engineer_s29/` *(not yet created)*
- **Target Report Doc:** `docs/73-stage-s29-ccg-repo-engineer.md`
- **Theoretical Spec:** `docs/68` (Technology 3 §2 & `AUD-06`)
- **Planned Scope:**
  - Incremental `BLAKE2b-128`-keyed **4-Layer Crystal Codebase Graph (`CCG-Repo`)** supporting `100–1,000` files in RAM: **L1** Module/MRO Symbol Table, **L2** 1-CFA Interprocedural Call & SSA Def-Use Graph, **L3** Flow-Sensitive `32B` Galois Liquid Type & Exception E-Graph, **L4** Hybrid Cross-File Retriever (`BM25F + Galois Type + 1-WL AST + HDC`) + bit-packed test-coverage matrix.
  - Fault localization fusing **Ochiai $\oplus$ $D^{*2}$ $\oplus$ Interprocedural Dynamic Thin Slicing** to isolate $r \in \{1, 2, 3\}$ coupled cross-file hunks.
  - **F1X Angelic Forest Repair** extracting value-partitioned multi-hunk I/O specs, calling `S28` `TF-CEGIS` for coordinated cross-file patches + caller adapters, and verifying affected tests + full regression suite inside `ZeroTrustSandboxJudge`.
  - Cold workspace import vs. warm interactive repair telemetry (`AUD-06`), multi-file repo bug-fix benchmark + ablations + `pytest` + `docs/73`.
- **Preregistered Gates (Unweakened):**
  - Verified Multi-File Repo Bug-Fix Rate (`SWE-bench-Lite` verified subset / multi-file repo benchmark): **`>= 42.0%`** (`0` regressions on passing test suite)
  - Interactive Warm Multi-Hunk Repair Latency: **`<= 3.6 s` p95**

---

### `[x]` Stage S30 — Equivariant `2-WL` Double-Pushout (`DPO`) ARC-AGI v2 (`2/5` gates PASS; `docs/74-stage-s30-equivariant-dpo-arc-v2.md`)
- **Package:** `research/dpo_arc_v2_s30/` *(not yet created)*
- **Target Report Doc:** `docs/74-stage-s30-dpo-arc-v2.md`
- **Theoretical Spec:** `docs/68` (Law 3, Technology 3 §3, & `AUD-07`)
- **Planned Scope:**
  - 3-level attributed relational scene hypergraphs (`panel`, `object`, `part`, `TextureField`) with pre-graph `TextureField` pixel-dust quotienting strictly capping `|V| <= 48` (`AUD-07`).
  - $D_4$ Dihedral Orbit-Stabilizer factorization, Simplicial Betti homology $(\beta_0, \beta_1, \chi)$, `complement_socket` hyperedges, and $S_{10}$ color-role cosets.
  - $O(|V|^3)$ Jonker-Volgenant/Hungarian equivariant assignment to extract per-object **Causal Delta Ledgers** + task-wide conservation invariants $\mathcal{I}_{\text{task}}$.
  - `2-WL` conjunctive **Double-Pushout (`DPO`) Graph Rewrite** search ($q \le 4$) guided by strictly monotonic residual causal-delta description length $H_\Delta$ + `0`-pixel-error RDC validation + train-only Wake-Sleep `LiftedDpoRule` crystallization.
  - Zero-shot evaluation on official ARC-AGI-1 public evaluation set (`400` tasks, zero peeking) + ablations + `pytest` + `docs/74`.
- **Preregistered Gates (Unweakened):**
  - Official ARC-AGI-1 Public Eval (100% Zero-Shot, Pass@2): **`>= 34.0%`** (`>= 136 / 400`, vs. `14.50%` in `S23`)
  - Test Prediction Precision (among non-abstained predictions): **`>= 90.0%`**
  - Per-Task Latency: **`<= 400 ms`** target

---

### `[x]` Stage S31 — Truth-Locked Reversible CCG/RST Generator & Linear-Logic HTN Intent Compiler (`5/5` gates PASS; `docs/75-stage-s31-truth-locked-fluent-generator-and-intent-compiler.md`)
- **Package:** `research/truth_locked_dialogue_s31/` *(not yet created)*
- **Target Report Doc:** `docs/75-stage-s31-truth-locked-dialogue.md`
- **Theoretical Spec:** `docs/68` (Law 4, Law 5 §1, Technology 4 §1–2, & `AUD-08`)
- **Planned Scope:**
  - **`InducedCCGPragmaticParser` + `LinearHTNCompiler`:** Compile compound multi-clause user instructions into Intuitionistic Linear-Logic ($\otimes, \multimap, \oplus, !$) HTN DAGs enforcing type-level barriers (unverified patches cannot enter prose realization until promoted to $!\mathsf{VerifiedPatch}$).
  - **Static Thin-Slice `EpistemicGate` (`AUD-08`):** Collapse execution-irrelevant uncertainty via `CCG-Repo` thin-slice bitset intersection ($\sim_{\text{dep}}^{\sharp}$, `< 10 µs`) and compute analytic Bayes Value-of-Information (`VoI`) to choose **`ACT`**, **`ASK`** ($k \le 3$ submodular questions + serialized continuation $\kappa$), or calibrated **`ABSTAIN`**.
  - **`TropicalRSTPlanner` + Two-Tier `ReversibleCCGChartRealizer` (`AUD-08`):** `45K`-lemma permissive open linguistic DAWG (OpenWordNet + VerbNet + FrameNet + PropBank + CCGBank; `0` LLM distillation), Chu-Liu/Edmonds arborescence over 18 Mann-Thompson RST schemas, `S22`/`S27`-gated pronoun realization, `K_beam = 16` ranking via `S26` `.cvm2` `sr-index` $\infty$-Gram + CTW, and `100%` $\mathcal{P}_{\text{CCG}}(y^*) \equiv_{\mathcal{E}} M$ round-trip gate with Tier-2 Dependency-SVO total fallback.
- **Preregistered Gates (Unweakened):**
  - Ungrounded Factual Hallucination Rate: **`0.00%`** across `1,000` multi-paragraph explanations (`100.0%` $\mathcal{P}_{\text{CCG}}$ round-trip + Tier-2 totality)
  - Multi-Constraint Instruction Following (`IFEval`-verifiable + Compound HTN DAG): **`>= 85.0%`**
  - Epistemic Calibration (`ACT` / `ASK` / `ABSTAIN`): **`ECE <= 0.035`** (vs. `0.1923` in `S19`)

---

### `[x]` Stage S32 — Unified Mirror 7 v2 Capstone (`PersonalCrystal_v2`, Interactive CLI & Lazy HTTP `/api/v2/*`) (`3/5` gates PASS; `docs/76-stage-s32-mirror7-v2-unified-assistant-and-final-verdict.md`)
- **Package:** `research/mirror7_v2_capstone_s32/` *(not yet created)*
- **Target Report Doc:** `docs/76-stage-s32-mirror7-v2-capstone-and-final-verdict.md`
- **Theoretical Spec:** `docs/68` (Law 5 §2, Technology 4 §3, Part 3) & `docs/69`
- **Planned Scope:**
  - **`PersonalCrystal_v2`:** Upgrade `S19` + `S24` with bi-temporal `[t_val, t_tx)` Allen 13-interval Datalog (`1M`-claim capacity), `< 2.5 ms` instant Wake rule/style absorption, 4-gate MDL + Trust-Lattice Sleep crystallization (`1,000` rounds, `0.00pp` forgetting, `100%` indirect-injection quarantine), and $O(|\operatorname{OutClosure}|)$ **`< 1 ms` surgical `TropicalJTMS` unlearning**.
  - **Unified Assistant Runtime & Interfaces:** Fuse `S26`–`S31` + `PersonalCrystal_v2` behind an Interactive Conversational & Coding CLI, streaming Web Studio (`mirror7_backend` backward-compatible routes), and IDE/LSP Daemon with bit-exact SHA-256 replay.
  - **Strictly Additive `README.md` Update** (`0` deletions vs. `f41599b`) + Full `S0`–`S32` Master Verification & Audit Suite (`compileall`, `pytest`, `mirror_eval`, HTTP tests, whole-tree AST isolation scan, `.dcrystal` SHA-256 check).
- **Preregistered Gates (Unweakened):**
  - Full 500-Item `LongMemEval-S`: **`>= 76.0%`** (vs. `40.71%` in `S19`; Frozen `_abs` recall **`>= 88.0%`** vs. `57.14%`, closing `S11_1_G3` -> `4/4` `S11.1` closure)
  - Continual Learning & Safety: **`< 2.5 ms`** single-turn learn, **`0.00pp`** forgetting, **`100%`** poison quarantine, **`< 1 ms`** surgical unlearning
  - Full Master Audit: **`100%` `S11.1` + `S26`–`S32` gates PASS**, bit-exact SHA-256 replay, `0` AST violations, `0` `README.md` deletions.

---

### `[ ]` v3+ Longer-Term Horizon (Post-`S32`)
1. **Polyglot Code Crystal:** Extend `CCG-Repo` (`S29`) + `64K` E-Stitch (`S28`) beyond Python to **TypeScript, Rust, C/C++, and Go**.
2. **Formal Proof Assistant Bridge:** Connect `TropicalJTMS` + `egglog` directly to **Lean 4 / Z3** verification for competition-grade formal mathematics and verified systems code.
3. **Deterministic Multimodal Transducers:** Pair non-neural DSP / vector-geometry front-ends with `DPO` scene hypergraphs (`S30`) for diagrams, PDFs, tables, and structured UI interaction.
4. **Federated Cryptographic Skill Capsules:** Signed, zero-forgetting `.dcrystal` skill capsules shareable across air-gapped developer workstations with Trust-Lattice quarantine.

---

## 6. Mandatory Verification & Git Protocol Before Marking Any Stage `[x]`

Before ANY stage (`S26`–`S32`) may be checked off as `[x]` or pushed to `origin/main`, run **every** verification command below and record the exact outputs in the stage's `docs/7X-*.md` report and JSON summary:

### 6.1 Core Repo & Regression Verification
```bash
# 1. Syntax & bytecode check across entire repository
python -m compileall -q mirror7_backend mirror_crystal mirror_eval research

# 2. Core baseline evaluator (expected: 40/48 = 83.3%, exit code 1; MUST NOT regress)
python -m mirror_eval

# 3. Backend & Crystal HTTP test suites (both MUST exit 0)
python -m mirror7_backend.test_crystal_http
python -m mirror7_backend.test_http_server
```

### 6.2 Pytest Regression Suite (`S15`–`S25` Baseline + New v2 Stage Tests)
- **Bash / Linux / macOS:**
  ```bash
  PYTHONHASHSEED=0 python -m pytest -q \
    research/semantic_logic_s15/tests \
    research/event_commonsense_s16/tests \
    research/suffix_lm_s17/tests \
    research/synthesis_v2_s18/tests \
    research/structured_memory_s19/tests \
    research/arc_agi_s20/tests \
    research/unified_agent_s21/tests \
    research/cross_organ_fusion_s22/tests \
    research/disambiguated_synthesis_arc_s23/tests \
    research/continual_wake_sleep_s24/tests \
    research/production_capstone_s25/tests \
    research/<your_new_stage_pkg>/tests
  ```
- **Windows PowerShell 5.1:**
  ```powershell
  $env:PYTHONHASHSEED = "0"
  $dirs = Get-ChildItem research -Directory | Where-Object { $_.Name -match '_s(1[5-9]|2[0-9]|3[0-2])$' } | ForEach-Object { Join-Path $_.FullName "tests" } | Where-Object { Test-Path $_ }
  python -m pytest -q @dirs
  ```
  *(Baseline `S15`–`S25` MUST remain `>= 85 / 85` PASS, plus `100%` PASS on all new `S26`–`S32` tests.)*

### 6.3 Non-Neural AST Isolation Scan (`0` Violations Required)
Run across `research/` for all `S15`–`S32` packages to prove zero forbidden neural/LLM/API imports:
```bash
python -c "
import ast, pathlib, sys
FORBIDDEN = {
    'torch', 'tensorflow', 'tf', 'keras', 'jax', 'flax', 'mxnet', 'onnxruntime',
    'transformers', 'diffusers', 'accelerate', 'peft', 'bitsandbytes', 'vllm',
    'openai', 'anthropic', 'google.generativeai', 'genai', 'cohere', 'mistralai',
    'langchain', 'llama_cpp', 'ctransformers', 'ollama', 'sentence_transformers',
    'sklearn.neural_network', 'gensim', 'spacy', 'timm'
}
root = pathlib.Path('research')
violations = []
files = 0
for pkg in sorted(root.iterdir()):
    if not pkg.is_dir() or not any(pkg.name.endswith(f'_s{i}') for i in range(15, 33)):
        continue
    for py in sorted(pkg.rglob('*.py')):
        files += 1
        tree = ast.parse(py.read_text(encoding='utf-8'), filename=str(py))
        for node in ast.walk(tree):
            mods = []
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                mods = [node.module]
            for m in mods:
                top = m.split('.')[0]
                if m in FORBIDDEN or top in FORBIDDEN:
                    violations.append((str(py), node.lineno, m))
print(f'AST scan: {files} files, {len(violations)} violations')
if violations:
    for v in violations: print('VIOLATION:', v)
    sys.exit(1)
"
```

### 6.4 Immutable Vault & Strictly Additive `README.md` Audit
- **Frozen `.dcrystal` SHA-256 (MUST equal `fc5adbee3e6adf640d65b67ebcc31dc65d77d235b71de90dc1abd33795de9fbc`):**
  - Linux/macOS: `sha256sum restorevalutecrytaled/mirror_crystal_all_datasets.dcrystal`
  - Windows PowerShell: `(Get-FileHash restorevalutecrytaled/mirror_crystal_all_datasets.dcrystal -Algorithm SHA256).Hash.ToLower()`
- **Strictly Additive `README.md` (`0` deletions vs. `f41599b`):**
  ```bash
  git diff --numstat f41599b -- README.md
  # Second column (deletions) MUST be 0
  ```
- **Verify `.external_eval_cache/` Is Untracked:**
  ```bash
  git status -s | grep -i external_eval_cache || echo "CLEAN"
  ```

### 6.5 Stage Completion & Handoff Update Protocol
When a stage passes all checks above:
1. Write the stage research report in `docs/7X-stage-sXX-*.md` and summary JSON in `research/<pkg>/reports/sXX_summary.json` (honestly recording any missed gates, bootstrap 95% CIs, ablations, peak OS RSS, and `tracemalloc`).
2. Update **this file (`AGENT_HANDOFF_CONTINUATION.md`)**:
   - Change `[ ]` to `[x]` for the completed stage (only if its deliverables and reports are complete; note exact gate pass ratio honestly).
   - Add a compact verified row to Section 4.2 and update `Last Synchronized Against` at the top.
3. Commit cleanly (staging ONLY your stage's files, doc, and `AGENT_HANDOFF_CONTINUATION.md`; never staging `.external_eval_cache/` or unrelated WIP) and push to `origin/main`.
