# Stage S21 — Unified Multi-Organ CPU Agent & Master Replication Report

- **Protocol:** `s21-unified-multi-organ-cpu-agent-v1`
- **Verdict:** `S21_UNIFIED_CPU_AGENT_VERIFIED__HONEST_S0_TO_S21_SCORECARD_PUBLISHED`
- **Gates Passed:** `7 / 7`
- **Python / Platform:** `3.14.4` on `Windows-11-10.0.26300-SP0`
- **Peak OS RSS / Python Tracemalloc:** `251.02 MB` / `53.488 MB` (`< 256 MB` budget: `True`)
- **Production Vault Integrity:** `True` (`fc5adbee3e6adf640d65b67ebcc31dc65d77d235b71de90dc1abd33795de9fbc`)
- **Whole-Tree S15–S21 AST Audit:** `68` files scanned, `0` banned imports, `0` Py3.11 syntax issues

## 1. Verified S15–S20 Phase Manifest Cross-Check

| Stage | Summary JSON SHA-256 (prefix) | Gates | Headline Verified Metrics |
|---|---|---:|---|
| **S15** | `eb4f96a75d0be4da` | `9/9` | SQuAD ValAUC `0.7591`, HidAUC `0.7162`, F1 `48.23%`, Hotpot-600 AnsF1 `32.15%` / SF-F1 `67.49%` |
| **S16** | `3638ae999b67d992` | `7/10` | COPA Hidden `64.74%` `[60.36%, 68.92%]`, WinoGrande-1267 `51.07%` (Common `54.62%`) |
| **S17** | `f8a1ad1f6059920e` | `11/12` | `1.7917 bpb` (beats PPM-C5 `2.0175` & KN-5 `2.1722`), `63.31%` next-byte, `1.662 ms` p95 |
| **S18** | `4bac48de7bf21e09` | `9/10` | MBPP-500 `176/500 (35.20%)`, HumanEval-164 `31/164 (18.90%)`, Stitch MDL `+14,176` bits |
| **S19** | `f27f7a6ea39ec590` | `3/4 G3` | LongMemEval-202 Primary `34.49%`, Evid F1 `75.11%`; LongMemEval-S-500 `40.71%`, Rec@K `94.78%` |
| **S20** | `48c1974e014b8315` | `7/8` | ARC-AGI-1 Eval `47/400 (11.75%)` (`5.22x` vs flat DSL `2.25%`), Train `125/400 (31.25%)` |

## 2. Fresh Untouched 12-Task Multi-Modal Holdout Results

- **Routing Accuracy:** `12/12 (100.00%)`
- **Answerable Accuracy:** `9/9 (100.00%)`
- **Unanswerable Abstention Rate:** `3/3 (100.00%)`
- **Overall Holdout Pass Rate:** `12/12 (100.00%)`

| Task ID | Routed Modality | Organ | Route OK | Unans? | Abstained | Conf | Pass | Detail |
|---|---|---|:---:|:---:|:---:|---:|:---:|---|
| `s21_holdout_01_s15_extractive_ans` | `extractive_qa` | `S15` | PASS | No | No | `0.992` | PASS | `answer='Zurich'` |
| `s21_holdout_02_s15_extractive_unans` | `extractive_qa` | `S15` | PASS | Yes | Yes | `0.953` | PASS | `abstained=True, reason=date_year_mismatch:2049!=1998` |
| `s21_holdout_03_s16_causal_effect` | `causal_choice` | `S16` | PASS | No | No | `0.957` | PASS | `answer='She became very thirsty.'` |
| `s21_holdout_04_s16_causal_cause` | `causal_choice` | `S16` | PASS | No | No | `0.980` | PASS | `answer='He studied hard all week.'` |
| `s21_holdout_05_s16_coref` | `coref` | `S16` | PASS | No | No | `0.737` | PASS | `answer='trophy', abstained=False, conf=0.737` |
| `s21_holdout_06_s17_lm_score` | `lm_score` | `S17` | PASS | No | No | `0.170` | PASS | `plausible_mean_logp=-7.086 > distractor_mean_logp=-11.992` |
| `s21_holdout_07_s18_synth_reverse` | `program_synthesis` | `S18` | PASS | No | No | `0.950` | PASS | `solved=True, hidden_pass=True, origin=oe_bottom_up` |
| `s21_holdout_08_s18_synth_sum` | `program_synthesis` | `S18` | PASS | No | No | `0.950` | PASS | `solved=True, hidden_pass=True, origin=stitch_canonical_family` |
| `s21_holdout_09_s19_longmem_update` | `long_memory_qa` | `S19` | PASS | No | No | `0.858` | PASS | `answer='in Kyoto now after relocating for my'` |
| `s21_holdout_10_s19_longmem_unans` | `long_memory_qa` | `S19` | PASS | Yes | Yes | `0.852` | PASS | `abstained=True, reason=insufficient_focal_grounding:0.00` |
| `s21_holdout_11_s20_arc_grid` | `arc_grid` | `S20` | PASS | No | No | `0.950` | PASS | `train_exact=True, program=('flip_h', 'x')` |
| `s21_holdout_12_global_unroutable_unans` | `unknown` | `NONE` | PASS | Yes | Yes | `0.000` | PASS | `abstained=True, reason=unroutable_or_empty_query` |

## 3. One-Command External Reproduction Manifest

```bash
# Stage S21 Unified Multi-Organ Agent Evaluation & Whole-Tree Audit
PYTHONHASHSEED=0 python -m research.unified_agent_s21.evaluation.run_s21_unified_eval

# Full S15-S21 Compile & Pytest Verification
python -m compileall -q research
PYTHONHASHSEED=0 python -m pytest -q research/semantic_logic_s15/tests research/event_commonsense_s16/tests research/suffix_lm_s17/tests research/synthesis_v2_s18/tests research/structured_memory_s19/tests research/arc_agi_s20/tests research/unified_agent_s21/tests
```
