# Stage S11.2 — Broader Open-World Scale (HotpotQA, WinoGrande, Full LongMemEval-S)

- **Verdict:** `S11_2_BROADER_OPEN_WORLD_SCALE_GATES_PASSED__FRONTIER_COREF_AND_OPEN_QA_GAPS_REPORTED` (`8/8` gates passed)
- **Peak RAM (including 277 MB LongMemEval-S streaming):** `99.766 MB` | **Wall Time:** `231.396s`

## 1. HotpotQA Multi-Hop QA (`CC-BY-SA-4.0`)

| System | Answer EM | Answer F1 | Supporting Title F1 | Supporting Fact F1 |
|---|---:|---:|---:|---:|
| `single_hop_bm25_baseline` | `10.67%` | `12.37%` | `58.22%` | `43.98%` |
| `s11_2_multihop_learner` | `15.67%` | `19.75%` | `78.33%` | `58.07%` |

## 2. WinoGrande Coreference (`Apache-2.0`)

| System | Accuracy | Twin-Pair Consistency | Items |
|---|---:|---:|---:|
| `surface_overlap_baseline` | `49.20%` | `0.00%` | `500` |
| `s11_2_coref_learner` | `49.80%` | `15.74%` | `500` |

## 3. Full LongMemEval-S Streaming ~45-Session Haystacks (`MIT`, 277 MB JSON)

| System | Mean Sessions/Item | Overall Acc | Answerable Acc | Abstention F1 | Session Recall@K |
|---|---:|---:|---:|---:|---:|
| `single_session_bm25_baseline` | `48.65` | `31.67%` | `39.58%` | `0.00%` | `87.78%` |
| `s11_2_streaming_solver` | `48.65` | `50.00%` | `41.67%` | `62.50%` | `96.94%` |
