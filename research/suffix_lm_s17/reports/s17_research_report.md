# Stage S17 — Corpus-Scale Disk-Backed Memory-Mapped Suffix-Array Infini-Gram + Bayesian CTW LM

- **Protocol Version:** `s17-suffix-array-infinigram-ctw-v1`
- **Mode:** `real_open_corpora_mmap`
- **Verdict:** `S17_PREREGISTERED_GATES_PARTIAL_OR_FAILED` (`11/12` gates passed)
- **Training Corpus Scale:** `74,187,686` UTF-8 bytes (`463.67x` Mirror 7's prior `160 KB` CTW limit), `14,881,976` word tokens (`vocab = 101,622`)
- **Index Disk Size (`mmap`):** `507.922 MB` (`532,594,678` bytes) in `.external_eval_cache/s17_suffix_lm/index_v1`
- **Memory Footprint:** `load()` heap = `14.904 MB` (`< 64 MB`), Eval Peak `tracemalloc` = `17.892 MB` (`< 256 MB`)
- **Query Latency (p95):** `score_conditional_logp` = `1.662 ms` (`<= 20 ms`), `next_token_logp` = `0.134 ms` (`<= 20 ms`)

## Held-Out Disjoint Compression & Next-Byte Accuracy (1,000-Resample Bootstrap 95% CIs)

| Model | Held-Out BPB | 95% Bootstrap CI | Next-Byte Top-1 Acc | 95% Bootstrap CI |
|---|---:|---|---:|---|
| Uniform Byte Floor | `8.0000` | `[8.0000, 8.0000]` | — | — |
| Interpolated Kneser-Ney 5-Gram (D=0.85) | `2.1722` | `[2.1349, 2.2152]` | `53.57%` | `[52.21%, 54.95%]` |
| PPM-C Order-5 (Full Exclusion) | `2.0175` | `[1.9779, 2.0654]` | `57.26%` | `[55.87%, 58.62%]` |
| Ablation: Bayesian CTW Byte-LM Only (Depth 0..6) | `1.9614` | `[1.9136, 2.0214]` | `59.04%` | `[57.70%, 60.39%]` |
| Ablation: Infini-Gram Longest-Match Only | `1.8901` | `[1.8320, 1.9549]` | — | — |
| Ablation: Unbounded SA-BMA Only | `1.7911` | `[1.7370, 1.8523]` | — | — |
| Ablation: S17 without CTW | `1.7914` | `[1.7369, 1.8529]` | — | — |
| Ablation: S17 without Infini-Gram | `1.7919` | `[1.7383, 1.8525]` | — | — |
| **S17 Full: Suffix-Array Infini-Gram + SA-BMA + CTW** | `1.7917` | `[1.7380, 1.8526]` | `63.31%` | `[61.78%, 64.87%]` |

### Paired Bootstrap BPB Gains (Negative = S17 Better)
- **S17 vs PPM-C Order-5:** `-0.2257` bpb (`95% CI [-0.2548, -0.1990]`)
- **S17 vs Interpolated KN-5:** `-0.3804` bpb (`95% CI [-0.4173, -0.3496]`)
- **S17 vs CTW Only:** `-0.1697` bpb (`95% CI [-0.1928, -0.1502]`)

## Held-Out Word-Token Suffix-Array Evaluation (Honest Top-1 & Top-5 Reporting)

| Word Model | Perplexity | Next-Word Top-1 Acc | Next-Word Top-5 Acc |
|---|---:|---:|---:|
| Interpolated KN-5 Word Baseline | `524.50` | `23.01%` | `40.12%` |
| **S17 Unbounded Word-Token Infini-Gram** | **`524.73`** | **`22.92%`** | **`40.12%`** |

- **Calibration Weights (Val-Only):** `w_sa_bma=0.85`, `w_infinigram=0.1`, `w_ctw=0.05`, `depth_slope=1.0`, `uk_scale=1.5`
- **Mean / Max Longest Byte Suffix Match:** `11.085` / `24` bytes
- **Normalization Verified:** `max_sum_prob_error = 0.0`, `max_consistency_error = 0.0`
