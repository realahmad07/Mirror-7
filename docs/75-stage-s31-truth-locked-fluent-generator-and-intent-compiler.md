# Stage S31: Truth-Locked Reversible CCG/RST Generator & Linear-Logic HTN Intent Compiler

- **Stage / Protocol:** `S31` / `s31-truth-locked-dialogue-v1`
- **Mode:** `offline-smoke`
- **Platform:** `Windows-11-10.0.26300-SP0` (`Python 3.14.4`)
- **S26 `.cvm2` LM Loaded:** `False`
- **AST Isolation Audit:** `9` files scanned, `0` forbidden imports (`clean=True`)
- **Frozen `.dcrystal` SHA-256:** `fc5adbee3e6adf640d65b67ebcc31dc65d77d235b71de90dc1abd33795de9fbc` (`matches=True`)
- **Memory Telemetry:** Peak OS RSS `59.137 MB`, Live OS RSS `54.832 MB`, `tracemalloc` Peak `4.949 MB`

## 1. Preregistered Stage S31 Gates (Zero Weakening)

| Gate | Target | Observed (`s31_full`) | Status |
|---|---|---:|---|
| `G1_zero_ungrounded_hallucination` | `0.00%` hallucination, `100.0%` RT + totality | `0.00%` / `100.0%` RT | `PASS` |
| `G2_instruction_following` | `>= 85.0%` compound + ILL DAG | `90.00%` (`ILL=100.0%`) | `PASS` |
| `G3_epistemic_calibration` | `>= 85.0%` acc & `ECE <= 0.035` | `100.00%` (`ECE=0.0211`) | `PASS` |
| `G4_fluency_and_ablations` | `s31_full` beats ablations & `< 100 ms` | `4.6918 bpb`, `18.82 ms` | `PASS` |
| `G5_integrity_and_parity` | `0` AST violations, `.dcrystal` intact | `clean=True` | `PASS` |

## 2. Controlled Ablation Matrix

| Variant | Hallucination | RT Pass | Mean BPB | Latency (ms) | IFEval+HTN | Epistemic Acc | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| `s31_full` | `0.00%` | `100.0%` | `4.6918` | `18.82` | `90.00%` | `100.00%` | `0.0211` |
| `no_rst_planner` | `0.00%` | `100.0%` | `4.7613` | `17.97` | `90.00%` | `100.00%` | `0.0211` |
| `no_infinigram_rerank` | `0.00%` | `100.0%` | `5.0539` | `13.13` | `90.00%` | `100.00%` | `0.0211` |
| `no_voi_gate` | `0.00%` | `100.0%` | `4.6918` | `20.52` | `90.00%` | `50.00%` | `0.2829` |

## 3. Paired Bootstrap Deltas (`s31_full` vs. Ablations)

- **Fluency Gain vs `no_rst_planner` (BPB reduction):** `0.0695` bpb (95% CI `[0.0388, 0.0991]`)
- **Epistemic Gain vs `no_voi_gate`:** `+50.00pp` (95% CI `[29.17, 66.67]pp`)
