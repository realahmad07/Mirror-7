# Stage S29 — Repo-Scale Crystal Codebase Graph (`CCG-Repo`) & F1X Angelic Multi-Hunk Repair

- **Protocol Version:** `s29-ccg-repo-engineer-v1`
- **Mode:** `full-benchmark` (`28` multi-file Python repositories + `100`-file / `10,601` LOC stress repo)
- **Hardware & Purity Envelope:** `100%` CPU-native pure Python stdlib + Mirror 7 organs (`0` GPU, `0` LLMs, `0` neural networks, `0` external APIs, `0` hardcoded bug-ID lookups)
- **Verdict:** **`S29_CCG_REPO_VERIFIED__ALL_GATES_PASS`** (`4/4` preregistered gates PASS)
- **Wall-Clock Duration:** `82.65 s` | **Peak OS RSS:** `95.465 MB` | **Peak `tracemalloc`:** `3.954 MB`

---

## 1. Preregistered Stage S29 Gates (Zero Weakening)

| Gate | Preregistered Criterion | Observed Result | Status |
|---|---|---|---|
| `G1_multifile_repair_rate` | Solve rate `>= 42.0%` & `0.00%` passing-test regressions | **`82.14%`** (`23/28`, 95% CI `[67.86%, 96.43%]`), `0` regressions (`0.00%`) | **PASS** |
| `G2_interactive_repair_latency` | Warm median/p95 `<= 3.6 s` & 100-file incremental rebuild `<= 10 ms` | Warm median **`0.542 s`**, p95 **`1.129 s`**; 100-file dirty rebuild **`5.507 ms`** (max `7.039 ms`) | **PASS** |
| `G3_positive_ablations` | `s29_full` strictly beats `no_thin_slicing`, `no_angelic_synthesis`, `single_hunk_only` | vs `no_thin_slicing`: **`+3.57 pp`**; vs `no_angelic_synthesis`: **`+39.29 pp`**; vs `single_hunk_only`: **`+3.57 pp`** | **PASS** |
| `G4_zero_unsafe_and_integrity` | `0` forbidden imports, `0` unsafe emitted patches, `.dcrystal` untouched | `0` forbidden imports, `0` unsafe emitted (`0` rejected), `.dcrystal` SHA-256 match=`True` | **PASS** |

---

## 2. Architecture: 4-Layer `CCG-Repo` + Thin-Slice SBFL + F1X Angelic Multi-Hunk Repair

1. **Incremental 4-Layer Crystal Codebase Graph (`ccg_repo_graph.py`):**
   - Content-addressed by `BLAKE2b-128` (`16 B` digest). Editing a single file re-parses and re-links ONLY that dirty module and its 1-hop type neighborhood without re-parsing clean files.
   - **L1 (Module, Import, Class MRO & Symbol Table):** Resolves relative/absolute imports, C3 MRO linearization, signatures, and identifier tokens.
   - **L2 (Interprocedural Call Graph & SSA Def-Use Graph):** Builds intra-procedural SSA def-use edges, class `self.attr` def-use edges, and cross-file `call_arg` / `call_ret` dataflow edges.
   - **L3 (Flow-Sensitive Type & Exception Propagation):** Propagates explicit annotations, inferred expression types, `None` returnability, and raised exception sets across call edges via a bounded worklist.
   - **L4 (Bit-Packed Coverage Spectrum Matrix):** Runs test suites in isolated subprocesses under `sys.settrace`, storing per-test executed statements/functions as dense bitmasks (`int` bitsets) for `< 0.05 ms` affected-test selection.
2. **Spectrum Fault Localization + Backward Dynamic Thin Slicing (`fault_localizer.py`):**
   - Combines Ochiai, normalized $D^{*2}$, and interprocedural backward dynamic thin-slice distance $2^{-d_{\text{thin}}(s)}$ intersected with failing-test coverage bitmasks.
   - Pairs coupled cross-file/cross-function hunks along Layer-2 interprocedural paths for multi-hunk repair.
3. **F1X Value-Partitioned Angelic Forest + Multi-Hunk Differential Sandbox (`angelic_repair.py`):**
   - Extracts `(env -> angelic_val)` specifications via value-partitioned domain probing on failing tests while pinning passing-test observations.
   - Synthesizes replacement expressions via S28 `TraceFactoredCEGISSynthesizer.synthesize_angelic_hunk` + angelic-filtered general AST expression/operator/boundary/guard synthesis.
   - Verifies every candidate with `ZeroTrustSandboxJudge.is_ast_safe`, affected-first sandbox execution, full-suite regression check, and a fresh isolated OS subprocess verification.

---

## 3. Controlled Ablation Results (`s29_full` vs. Ablations)

| Condition | Solved / Total | Solve Rate | Bootstrap 95% CI | Delta vs `s29_full` | Regressions | Warm Median / p95 (ms) |
|---|---:|---:|---|---:|---:|---:|
| **`s29_full`** | **`23/28`** | **`82.14%`** | `[67.86%, 96.43%]` | `0.00 pp` | `0` | `541.6` / `1128.7` |
| `no_thin_slicing` | `22/28` | `78.57%` | `[64.29%, 92.86%]` | `-3.57 pp` | `0` | `622.0` / `1186.9` |
| `no_angelic_synthesis` | `12/28` | `42.86%` | `[25.00%, 60.71%]` | `-39.29 pp` | `0` | `393.9` / `544.8` |
| `single_hunk_only` | `22/28` | `78.57%` | `[64.29%, 92.86%]` | `-3.57 pp` | `0` | `610.7` / `1147.0` |

### Per-Category Breakdown (`s29_full`)

| Benchmark Category | Solved / Total | Solve Rate |
|---|---:|---:|
| `angelic_boundary` | `2/2` | `100.00%` |
| `angelic_cegis_formula` | `2/2` | `100.00%` |
| `angelic_formula` | `1/1` | `100.00%` |
| `angelic_sort` | `1/1` | `100.00%` |
| `angelic_state` | `1/1` | `100.00%` |
| `angelic_string` | `1/1` | `100.00%` |
| `arithmetic_single_hunk` | `2/2` | `100.00%` |
| `boundary_single_hunk` | `2/2` | `100.00%` |
| `coupled_2hunk_crossfile` | `6/6` | `100.00%` |
| `guard_single_hunk` | `2/2` | `100.00%` |
| `hard_multiline_rewrite` | `0/4` | `0.00%` |
| `state_single_hunk` | `2/2` | `100.00%` |
| `thin_slice_distractors` | `1/2` | `50.00%` |

---

## 4. 100-File / 10,000+ LOC Scale & Incremental Rebuild Stress Benchmark

| Metric | Measured Value | Target / Gate |
|---|---:|---:|
| Indexed Python Files | `100` | `100` files |
| Total Lines of Code (LOC) | `10,601` | `>= 10,000` LOC |
| Layer-1 Symbols / Classes | `1,743` / `98` | Full MRO + imports |
| Layer-2 Dataflow / Call Edges | `8,954` / `198` | Interprocedural SSA |
| Layer-3 Type & Exception Signatures | `1,545` | Worklist propagated |
| Cold 100-File `CCG-Repo` Build Time | `979.53 ms` | One-time cold import |
| Single-File Dirty Incremental Rebuild (Median / Max) | **`5.507 ms`** / `7.039 ms` | **`<= 10.0 ms`** |
| Clean No-Op `BLAKE2b-128` Hash Check | `0.0867 ms` | `< 1.0 ms` |
| 100-File Warm Interactive Cross-File Repair | **`1679.2 ms`** (solved=`True`, regressions=`0`) | **`<= 3,600 ms`** |

---

## 5. Integrity, Safety & Reproducibility Ledger

- **AST Isolation Audit (`research/ccg_repo_engineer_s29/`):** `10` files scanned, **`0` forbidden imports** (`PASS`).
- **Frozen `.dcrystal` SHA-256:** `fc5adbee3e6adf640d65b67ebcc31dc65d77d235b71de90dc1abd33795de9fbc` (`matches=True`).
- **Patch Safety (`ZeroTrustSandboxJudge.is_ast_safe`):** `270` candidates checked, `0` rejected, **`0` unsafe emitted**, **`0` syntax errors emitted**.
- **S28 `TraceFactoredCEGISSynthesizer.synthesize_angelic_hunk` Telemetry (`s29_full`):** `14` angelic specs extracted, `10` S28 CEGIS calls, `8` S28 CEGIS hits.
- **Honest Physical Limits:** `hard_multiline_rewrite` tasks (full Kahn cycle-detection, LRU doubly-linked eviction, interval sweep merge, recursive nested-dict diff) remain honestly unsolved (`0/4`), confirming that expression/hunk repair is bounded to localized single- and multi-hunk semantic defects without overfitting or task-ID shortcuts.
