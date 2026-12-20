# Mirror 7 v2 — Stage S30: Equivariant `2-WL` Double-Pushout (DPO) Causal-Delta ARC-AGI v2 Solver

- **Protocol Version:** `s30-equivariant-2wl-dpo-arc-v2`
- **Execution Mode:** `full_arc_agi_1_zero_shot` (100% Non-Neural Pure Python 3.11+ Stdlib; `0` GPU/LLM/API/numpy)
- **Verdict:** `S30_PREREGISTERED_GATES_PARTIAL_OR_FAILED` (`2/5` preregistered gates PASS; zero gate weakening)
- **Peak Memory:** `peak_process_rss_mb = 146.438 MB` | `peak_tracemalloc_mb = 39.059 MB`
- **Frozen `.dcrystal` Integrity:** `verified = True` (`SHA-256 = fc5adbee3e6adf640d65b67ebcc31dc65d77d235b71de90dc1abd33795de9fbc`)
- **AST Isolation Audit:** `passed = True` (`9` files scanned, `0` violations)

---

## 1. Architecture Summary
1. **`scene_hypergraph.py`:** 3-level attributed relational scene hypergraph (`V_panel`, `V_obj`, `V_part`, `V_tex`) with `TextureField` pixel-dust quotienting (`|V| <= 48`), $D_4$ orbit-stabilizer pose factorization, simplicial Betti homology (`beta0`, `beta1`, `chi`), $S_{10}$ color-role cosets, projective/socket hyperedges (`ray_los`, `d4_congruent`, `homothetic_scale`, `complement_socket`), and `2-WL` role refinement.
2. **`delta_alignment.py`:** Exact $O(|V|^3)$ Hungarian/Jonker-Volgenant minimum-distortion matching across training pairs -> per-object causal delta ledgers, task conservation laws (`cardinality`, `d4_shape`, `pixel_mass`, `color_multiset`), and residual MDL `H_delta` metric.
3. **`dpo_rewrite.py`:** $q \le 4$ step DPO rewrite rule search over `2-WL` conjunctive patterns, $D_4 \times S_{10}$ symmetry quotienting, strictly monotonic `H_delta` descent, `0`-pixel-error RDC validation, and top-2 distinct equivalence classes for Pass@2.
4. **`lifted_dpo_library.py` & `solver_s30.py`:** Train-only Wake-Sleep `LiftedDpoRule` + S23 `ArgumentLiftedWakeSleepLibrary` compression (`frozen = True` before eval), fused as `s30_full = DPO (+) S23`.

---

## 2. Wake-Sleep Training (`ARC-AGI-1 Train`)
- **Train Pass@2:** `160/400 (40.00%)` | **Train Pass@1:** `156/400 (39.00%)` | **Precision:** `96.39%`
- **DPO Library (`frozen = True`):** `0` lifted DPO rules, MDL `69 -> 69` bits (`ratio = 1.0`)
- **S23 Library (`frozen = True`):** `24` lifted S23 macros, MDL `9387 -> 8312` bits (`ratio = 0.8855`)

---

## 3. Zero-Shot Evaluation & Controlled Ablations (`ARC-AGI-1 Eval`)

| Variant | Pass@2 | Pass@2 95% CI | Pass@1 | Precision | DPO Solved | S23 Fallback | Mean ms/task | Wall Time |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `s30_full` | **`58/400 (14.50%)`** | `[11.00%, 18.25%]` | `56/400 (14.00%)` | `92.06%` | `0` | `63` | `1798.23` | `719.843s` |
| `dpo_only` | **`0/400 (0.00%)`** | `[0.00%, 0.00%]` | `0/400 (0.00%)` | `0.00%` | `0` | `0` | `359.67` | `144.318s` |
| `no_symmetry_quotient` | **`58/400 (14.50%)`** | `[11.00%, 18.25%]` | `56/400 (14.00%)` | `92.06%` | `1` | `62` | `309.34` | `124.096s` |
| `no_lifted_library` | **`56/400 (14.00%)`** | `[10.50%, 17.75%]` | `54/400 (13.50%)` | `91.80%` | `1` | `60` | `988.42` | `395.722s` |
| `s23_baseline` | **`58/400 (14.50%)`** | `[11.00%, 18.25%]` | `56/400 (14.00%)` | `92.06%` | `0` | `63` | `0.01` | `0.185s` |

### Paired Bootstrap 95% CIs (`s30_full - ablation`, Pass@2)

| Comparison | Delta | Paired 95% CI |
|---|---:|---|
| `s30_full_minus_dpo_only` | `+14.50pp` | `[+11.00pp, +18.00pp]` |
| `s30_full_minus_no_symmetry_quotient` | `+0.00pp` | `[+0.00pp, +0.00pp]` |
| `s30_full_minus_no_lifted_library` | `+0.50pp` | `[+0.00pp, +1.25pp]` |
| `s30_full_minus_s23_baseline` | `+0.00pp` | `[+0.00pp, +0.00pp]` |

---

## 4. Preregistered Gate Verification Ledger (Zero Gate Weakening)

| Gate | Requirement | Observed | Status |
|---|---|---|---|
| `G1_eval_pass_at_2_ge_34pct` | Zero-shot Eval Pass@2 >= 34.0% (>= 136/400) | 58/400 (14.50%) | **FAIL** |
| `G2_eval_precision_ge_90pct` | Eval Pass@2 precision >= 90.0% | 92.06% (58/63) | **PASS** |
| `G3_strictly_beats_s23_58` | Strictly beats S23 58/400 with positive bootstrap CI | 58 vs 58 (CI [+0.00pp, +0.00pp]) | **FAIL** |
| `G4_positive_ablation_deltas` | s30_full > dpo_only, no_symmetry_quotient, no_lifted_library, s23_baseline | dpo_only=0, no_symmetry_quotient=58, no_lifted_library=56, s23_baseline=58 | **FAIL** |
| `G5_integrity_and_parity` | AST clean, .dcrystal untouched, libraries frozen | ast=True, dcrystal=True, frozen=True | **PASS** |
