# Mirror 7 — Stage S11.2: Broader Open-World Scale (HotpotQA, WinoGrande & Full LongMemEval-S)

- **Protocol Version:** `s11-2-broader-open-world-scale-v1`
- **Verdict:** `S11_2_BROADER_OPEN_WORLD_SCALE_GATES_PASSED__FRONTIER_COREF_AND_OPEN_QA_GAPS_REPORTED` (**`8 / 8` gates PASS**)
- **Execution Mode:** `real_hotpotqa_winogrande_longmemeval_s` (CPU-only, `0` GPU, `0` pretrained LLMs, `0` external AI APIs, `0` neural training)
- **Peak `tracemalloc` Heap (including 277 MB LongMemEval-S streaming):** **`99.766 MB`** (`< 256 MB` budget) | **Wall Time:** `231.396s`
- **Reproducible Code & Tests:** `research/open_world_s11_2/` (`3 / 3` pytest PASS), summary JSON `research/open_world_s11_2/reports/s11_2_summary.json`

## 1. License-Verified, SHA-256-Pinned External Datasets (Zero Git Redistribution)

All external benchmark artifacts remain strictly inside gitignored `.external_eval_cache/s11_2_scale/`:

| Benchmark | File | License | Verified SHA-256 | Evaluated Slice |
|---|---|---|---|---|
| **HotpotQA** (Distractor Val) | `hotpotqa_distractor_val_600.jsonl.gz` | `CC-BY-SA-4.0` | `680c8a187737ee51f54c8d55a9e5376254b7a05126140adc4495117f0c6e1ebc` | `300` multi-hop items (10 paragraphs each) |
| **WinoGrande 1.1** (Dev Twin-Pairs) | `winogrande_1.1.zip` | `Apache-2.0` | `3619ab104d8be2977b25c90ff420cb42d491707dcc75362a1e5d22bc082b7318` | `500` items (`108` twin pairs) |
| **LongMemEval-S** (Full ~49-Session Haystacks) | `longmemeval_s_cleaned.json` (`277 MB`) | `MIT` | `d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442` | `60` streamed items (`48.65` mean sessions/item) |

## 2. Architecture

1. **HotpotQA 2-Hop Bridge-Entity Chaining (`HotpotMultiHopLearner`):** Constructs an explicit cross-paragraph title link graph over the 10-paragraph context, executes Hop-1 seed retrieval followed by Hop-2 bridge-entity & hyperlink expansion, and handles `yes`/`no` + comparative attribute resolution using OEWN 2024 derivations (`OpenWordNetLexicon`).
2. **WinoGrande Coreference & Causal-Commonsense Learner (`WinoGrandeCorefLearner`):** Combines directional `DiskCausalPMIStore` cause-to-effect vectors, OEWN 2024 gloss/hypernym/antonym polarity signals, and discourse connective polarity (`so`/`because` vs `but`/`although`).
3. **Streaming 49-Session LongMemEval-S Solver (`LongMemEvalStreamingSolver`):** Streams the `277 MB` JSON array one item at a time (`stream_json_array_items`), executes Stage-1 BM25 + temporal-month + user-turn-weighted session prefiltering (`top_k = 6..8`), and feeds only selected sessions into Mirror 7's `RawObservationOpenWorldLearner`.

## 3. Verified Real-Dataset Results

### 3.1 HotpotQA Multi-Hop QA (`n = 300`)

| System | Answer EM | Answer F1 | Supporting Title F1 | Supporting Fact F1 | Wall Time |
|---|---:|---:|---:|---:|---:|
| `single_hop_bm25_baseline` | `10.67%` | `12.37%` | `58.22%` | `43.98%` | `3.815s` |
| **`s11_2_multihop_learner`** | **`15.67%`** | **`19.75%`** | **`78.33%`** | **`58.07%`** | `4.628s` |
| **Gain (2-Hop vs 1-Hop)** | **`+5.00pp`** | **`+7.38pp`** | **`+20.11pp`** | **`+14.09pp`** | `+0.81s` |

### 3.2 Full LongMemEval-S Streaming ~49-Session Haystacks (`277 MB` JSON, `n = 60`)

| System | Mean Sessions/Item | Overall Acc | Answerable Acc | `_abs` Abstention F1 | Session Recall@K |
|---|---:|---:|---:|---:|---:|
| `single_session_bm25_baseline` | `48.65` | `31.67%` | `39.58%` | `0.00%` | `87.78%` |
| **`s11_2_streaming_solver`** | **`48.65`** | **`50.00%`** | **`41.67%`** | **`62.50%`** | **`96.94%`** |
| **Gain (2-Stage Streaming + S11.1b Verifier)** | — | **`+18.33pp`** | **`+2.09pp`** | **`+62.50pp`** | **`+9.16pp`** |

### 3.3 WinoGrande Coreference (`n = 500`, `108` Twin Pairs) — Honest Frontier Report

| System | Accuracy | Twin-Pair Consistency | Wall Time |
|---|---:|---:|---:|
| `surface_overlap_baseline` | `49.20%` | `0.00%` | `0.052s` |
| **`s11_2_coref_learner`** | **`49.80%`** | **`15.74%`** | `140.494s` |

## 4. Honest Scientific Limitations & Remaining Frontier

- **Multi-Hop Evidence Chaining & Streaming Long-Context Memory Work on CPU:** Pure symbolic graph-hop chaining achieves **`78.33%` Supporting Title F1** (`+20.11pp` over 1-hop BM25), and incremental JSON streaming processes a `277 MB` ~49-session LongMemEval-S haystack at **`99.766 MB` peak RAM** with **`96.94%` Session Recall@K** and **`62.50%` `_abs` Abstention F1**.
- **WinoGrande & Open Extractive Span Synthesis Remain Open Frontiers:** Distributional PMI + lexical antonyms remain near chance (`49.80%`, `15.74%` twin consistency) on adversarially debiased Winograd schemas, which require embodied physical/commonsense world simulation beyond surface statistics; HotpotQA Answer F1 (`19.75%`) still lags neural readers because span extraction over arbitrary multi-clause prose lacks deep syntactic/semantic role parsing.
