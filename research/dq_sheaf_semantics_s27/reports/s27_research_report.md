# Mirror 7 — Stage S27: Dual-Fiber Distributional Quotient Semantics (`DQ-RSB`) & Cellular Discourse Sheaf Engine

- **Stage / Protocol:** `S27` / `s27-dq-rsb-sheaf-v1`
- **Execution Mode:** `real_external_benchmarks` (100% CPU-Native Pure Python 3.11+ stdlib + Mirror 7 read-only organs — `0` GPU, `0` LLMs, `0` external APIs, `0` neural training/backprop, `0` numpy/scipy/sklearn)
- **Honest Verdict:** **`S27_PREREGISTERED_GATES_PARTIAL_OR_FAILED`** (`1 / 5` preregistered gates PASS; zero gate weakening)
- **Dual-Fiber Quotient Index:** `8,000` phrases $\to$ `3,842` Quotient E-Classes (`638` non-singleton, mean $L = 7.517$, effective $L^2 = 56.51\times$, `8,335` `E_rep` repulsion pairs, `74,641` Quotient Causal CSR edges)
- **Memory Telemetry (64-bit OS `GetProcessMemoryInfo`):** `peak_process_rss_mb = 1385.645 MB`, `peak_private_commit_mb = 1417.117 MB`, `peak_tracemalloc_mb = 0.033 MB`
- **Frozen `.dcrystal` Vault Integrity:** `verified = True` (`SHA-256 = fc5adbee3e6adf640d65b67ebcc31dc65d77d235b71de90dc1abd33795de9fbc`)
- **Total Wall Clock:** `1136.01 s` (`Python 3.14.4` on `Windows-11-10.0.26300-SP0`)

---

## 1. Preregistered Stage S27 Gate Ledger (100% Honest, Zero Weakening)

| Gate | Preregistered Target | Verified Measurement (`s27_full`) | Status |
|---|---|---|---|
| `G1_copa_hidden_and_mirrored` | Hidden `>= 84.0%`, `val` mirrored `>= 74.0%` (beats S22 `64.34%` / `32.89%`) | Hidden `58.96%`, `val` mirrored `26.85%` | **FAIL** |
| `G2_winogrande_1267_dev` | WinoGrande-1267 `>= 82.0%`, twin `>= 70.0%` (beats S22 `52.80%` / `21.48%`) | Overall `53.20%`, twin `18.66%` | **FAIL** |
| `G3_squad_v2_hidden_f1` | SQuAD 2.0 F1 `>= 80.0%`, unans recall `>= 78.0%` (beats S15 `48.23%`) | F1 `52.12%`, unans recall `74.29%` | **FAIL** |
| `G4_positive_ablations_and_latency` | Positive mean ablation lifts (DQ, Repulsion, Sheaf) + fast per-item inference | mean lifts: DQ `-1.10 pp`, Rep `-0.80 pp`, Sheaf `-1.36 pp`; max `251.54 ms/item` | **FAIL** |
| `G5_integrity_and_parity` | `0` AST violations, exact S11.0 SHA-256 parity, `.dcrystal` unchanged, bit-exact docs/71 | AST=`0`, parity=`True`, vault=`True` | **PASS** |

---

## 2. Dual-Fiber Distributional Quotient (`DQ-RSB`) Compilation & AUD-03 Anti-Snowball Audit

- **Corpus & KB Streaming:** `31,224` train-split sentences (`0` val/heldout/dev/hidden overlap), `59,696` OEWN 2024 relations, `113,340` ATOMIC-2020/ConceptNet 5.7 directed edges (`compile_wall_s = 52.344 s`).
- **AUD-03 Anti-Snowball Guard:** `4,158` complete-linkage E-Class merges accepted, `44` blocked by Contrastive Antonym Repulsion (`E_rep`), `0` blocked by polarity diameter guard, `0` bimodal polysemous hubs guarded (`Q_mod > 0.35`).
- **Quotient Causal CSR Pooling:** `204,464` raw directed transitions pooled into `74,641` canonical E-Class CSR edges (`effective L^2 = 56.51x`).

---

## 3. Controlled 5-Variant Ablation Results (Bootstrap 95% CIs, Zero Leakage)

### 3.1 Frozen S11.0 Balanced COPA (`hidden_eval n=502`, `val n=300`, Strictly Single-Item Stateless)

| Variant | Hidden Acc (95% CI) | Cause | Effect | Val Acc | Val Mirrored | Evidence F1 | ECE | ms/item | Paired $\Delta$ vs `s27_full` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `s27_full` | **`58.96%`** `[54.58%, 63.35%]` | `55.60%` | `62.30%` | `58.33%` | **`26.85%`** | `0.00%` | `0.0150` | `251.54` | — |
| `no_dual_fiber_quotient` | **`62.15%`** `[57.97%, 66.33%]` | `60.40%` | `63.89%` | `59.67%` | **`24.16%`** | `0.00%` | `0.0281` | `3.65` | `-3.19 pp` `[-6.97, +1.39]` |
| `no_antonym_repulsion` | **`60.16%`** `[55.78%, 64.54%]` | `57.20%` | `63.10%` | `57.00%` | **`25.50%`** | `0.00%` | `0.0320` | `7.21` | `-1.20 pp` `[-2.39, +0.00]` |
| `no_discourse_sheaf` | **`62.15%`** `[57.77%, 66.33%]` | `59.20%` | `65.08%` | `60.00%` | **`25.50%`** | `0.00%` | `0.0430` | `7.61` | `-3.19 pp` `[-6.57, +0.60]` |
| `s22_baseline` | **`65.34%`** `[61.16%, 69.32%]` | `63.60%` | `67.06%` | `60.67%` | **`27.52%`** | `0.00%` | `0.0520` | `203.54` | `-6.37 pp` `[-10.56, -1.79]` |

### 3.2 Full WinoGrande-1267 `dev` (`n=1267`, Zero `dev.jsonl` Tuning)

| Variant | Overall Acc (95% CI) | Proper-Name | Common-Noun | Twin Consistency | ms/item | Paired $\Delta$ vs `s27_full` |
|---|---:|---:|---:|---:|---:|---|
| `s27_full` | **`53.20%`** `[50.20%, 55.80%]` | `52.48%` | `54.23%` | **`18.66%`** | `27.97` | — |
| `no_dual_fiber_quotient` | **`53.91%`** `[51.30%, 56.59%]` | `52.21%` | `56.35%` | **`16.55%`** | `3.04` | `-0.71 pp` `[-2.60, +1.34]` |
| `no_antonym_repulsion` | **`53.99%`** `[51.07%, 56.67%]` | `53.15%` | `55.19%` | **`20.07%`** | `3.15` | `-0.79 pp` `[-1.82, +0.32]` |
| `no_discourse_sheaf` | **`53.59%`** `[50.99%, 56.35%]` | `51.41%` | `56.73%` | **`19.72%`** | `3.13` | `-0.39 pp` `[-1.97, +1.10]` |
| `s22_baseline` | **`52.72%`** `[49.88%, 55.56%]` | `51.27%` | `54.81%` | **`19.37%`** | `0.00` | `+0.47 pp` `[-1.89, +2.84]` |

### 3.3 Frozen S11.0 SQuAD 2.0 (`hidden_eval n=420`, MacCartney Natural Logic + `DQ-RSB`)

| Variant | Overall F1 (95% CI) | Ans F1 | Evidence F1 | Unans Recall | False Abstain | ECE | ms/item | Paired $\Delta$ vs `s27_full` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `s27_full` | **`52.12%`** `[47.48%, 56.53%]` | `29.95%` | `0.00%` | **`74.29%`** | `44.29%` | `0.1237` | `73.60` | — |
| `no_dual_fiber_quotient` | **`51.51%`** `[47.25%, 55.86%]` | `32.54%` | `0.00%` | **`70.48%`** | `38.10%` | `0.1171` | `1.54` | `+0.61 pp` `[-1.51, +2.60]` |
| `no_antonym_repulsion` | **`52.53%`** `[47.95%, 56.77%]` | `32.21%` | `0.00%` | **`72.86%`** | `40.00%` | `0.1435` | `2.74` | `-0.41 pp` `[-2.30, +1.35]` |
| `no_discourse_sheaf` | **`52.61%`** `[48.00%, 56.94%]` | `31.88%` | `0.00%` | **`73.33%`** | `40.00%` | `0.1411` | `1.66` | `-0.49 pp` `[-2.18, +1.12]` |
| `s22_baseline` | **`45.53%`** `[41.08%, 49.86%]` | `39.63%` | `0.00%` | **`51.43%`** | `22.86%` | `0.0878` | `0.00` | `+6.59 pp` `[+3.01, +10.36]` |

---

## 4. Governance, Split SHA-256 Parity & Reproducibility

- **AST Isolation Audit:** `7` Python files scanned, **`0`** forbidden imports (`passed = True`).
- **S11.0 Split SHA-256 Parity:** `balanced_copa = True`, `squad_v2 = True`.
- **WinoGrande-1267 Zero-Leakage Disjointness:** `zero_leakage_verified = True`.
- **Production `.dcrystal` Vault:** `verified = True` (`fc5adbee3e6adf640d65b67ebcc31dc65d77d235b71de90dc1abd33795de9fbc`).

### Reproduction Commands
```powershell
$env:PYTHONHASHSEED = "0"
pytest -q research/dq_sheaf_semantics_s27/tests/test_s27_dq_sheaf.py
python -m research.dq_sheaf_semantics_s27.evaluation.run_s27_experiment --offline-smoke
python -m research.dq_sheaf_semantics_s27.evaluation.run_s27_experiment
```
