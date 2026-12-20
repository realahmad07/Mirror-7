# Mirror 7 — Stage S26: Multi-GB In-RAM Succinct Wavelet $\infty$-Gram (`sr-index`) & SIMD `H-MIH` 10,240-Bit Hypervector Engine

- **Stage / Protocol:** `S26` / `s26-cvm2-succinct-infinigram-hmih-v2`
- **Execution Mode:** `real_multi_corpus_cvm2` (Pure Python 3.11+ stdlib ONLY — `0` GPU, `0` pretrained LLMs, `0` external AI APIs, `0` neural training/backprop)
- **Verdict:** **`S26_PREREGISTERED_GATES_PARTIAL_OR_FAILED`** (`3 / 5` preregistered gates PASS; zero gate weakening)
- **Compiled `.cvm2` Container:** `.external_eval_cache/s26_cvm/mirror7_s26.cvm2` (`504.941 MB` on disk, Merkle verified = `True`, SHA-256 Merkle root `cc9efc9885b1bb10...`)
- **Multi-Corpus Training Scale:** **`145,513,728` UTF-8 bytes** (`26,027` documents, `28,935,646` tokens, `vocab = 65,534`, `0` held-out leakage verified)
- **Memory Telemetry (64-bit Windows `GetProcessMemoryInfo`):** `peak_process_rss_mb = 2189.734 MB` (`< 2500.0 MB`), `peak_tracemalloc_mb = 1041.315 MB`, post-warmup $10^5$-query RSS drift = **`0.875 MB`** (`<= 1.0 MB`)
- **Frozen `.dcrystal` Vault Integrity:** `verified = True` (`SHA-256 = fc5adbee3e6adf640d65b67ebcc31dc65d77d235b71de90dc1abd33795de9fbc`)

---

## 1. Preregistered Stage S26 Gate Ledger (100% Honest, Zero Weakening)

| Gate | Preregistered Target | Verified Measurement | Status |
|---|---|---|---|
| `G1_heldout_bpb_target` | Held-out BPB `<= 1.4800` & strictly beats S17 (`1.7917`), PPM-C5 (`2.0175`), KN-5 (`2.1722`) w/ `0` leakage | **`1.7822 bpb`** (`95% CI [1.7367, 1.8251]`), Top-1 **`64.58%`**, `0` leakage | **FAIL** |
| `G2_sr_index_query_latency` | `count(5-gram)` cold p95 `<= 0.30 ms`, warm p95 `<= 0.05 ms` | Cold p95 **`0.4629 ms`**, Warm p95 **`0.0209 ms`** | **FAIL** |
| `G3_hmih_latency_and_recall` | `H-MIH` `10,240`-bit p95 `<= 0.50 ms` (target `<= 0.20 ms`), recall `>= 99.0%` @ `mu=0.15`, speedup `>= 50x` | `M = 250,000`: p95 **`0.3604 ms`** (p50 `0.2414 ms`), recall **`100.00%`**, speedup **`2152.9x`** | **PASS** |
| `G4_zero_monotonic_rss_drift` | `>= 10^5` continuous queries: post-warmup RSS drift `<= 1.0 MB`, `cvm_merkle_verified == True` | `100,000` queries (`75,143.1 q/s`): drift **`0.875 MB`**, Merkle = `True` | **PASS** |
| `G5_ablations_and_integrity` | Controlled ablations, `0` AST forbidden imports, `.dcrystal` unchanged, exact normalization | Normalization `max_sum_err = 0.0`, AST violations = `0`, `.dcrystal` = `True` | **PASS** |

---

## 2. Exact S17 9-Corpus Held-Out Compression Benchmark & Controlled Ablations

Evaluated on the exact same **`90` disjoint held-out documents (`98,476` bytes)** as Stage S17 with **`0`** doc overlap and **`0`** 120-byte prefix hits in `.cvm2`:

| Model / Ablation | Held-Out BPB | 95% Bootstrap CI | Delta vs `s26_full` |
|---|---:|---|---:|
| Stage S17 Reference: Interpolated KN-5 | `2.1722` | `[2.1349, 2.2152]` | `-0.3899` |
| Stage S17 Reference: PPM-C Order-5 | `2.0175` | `[1.9779, 2.0654]` | `-0.2352` |
| `s17_baseline` (Stage S17 Full Mixture) | `1.7917` | `[1.7389, 1.8448]` | `-0.0095` |
| Ablation: `no_doc_cache` (Static `.cvm2` Only) | `1.8075` | `[1.7558, 1.8592]` | `-0.0253` |
| Ablation: `no_word_lex` (No Word-KN / LexiconTrie) | `1.7879` | `[1.7414, 1.8315]` | `-0.0057` |
| Ablation: `no_deeper_ctw` (No Depth-10 CTW) | `1.7859` | `[1.7408, 1.8287]` | `-0.0036` |
| Ablation: `no_bwt_kn_diversity` (No BWT-KN Diversity) | `1.7831` | `[1.7376, 1.8262]` | `-0.0009` |
| **`s26_full` (Full `.cvm2` Wavelet `sr-index` + BWT-KN + CTW-10 + Lex + Causal Cache)** | **`1.7822`** | **`[1.7367, 1.8251]`** | **`0.0000`** |

- **Next-Byte Top-1 Accuracy (`9,857` held-out positions):** **`64.58%`** (`95% CI [63.17%, 66.01%]`, vs S17 `63.31%`).
- **Mean / Max Longest Corpus Suffix Match:** `12.193` / `32` bytes; Mean Causal Doc Match: `3.072` bytes.

### Per-Source Held-Out BPB Breakdown

| Source Corpus | Held-Out Bytes | `no_bwt_kn` | `no_deeper_ctw` | `no_doc_cache` | **`s26_full`** |
|---|---:|---:|---:|---:|---:|
| `enwik8_wiki_prose` | `13,444` | `1.7183` | `1.7198` | `1.7431` | **`1.7163`** |
| `nltk_brown` | `14,400` | `1.7489` | `1.7526` | `1.7570` | **`1.7494`** |
| `nltk_gutenberg` | `4,800` | `2.1847` | `2.1771` | `2.3172` | **`2.1770`** |
| `nltk_movie_reviews` | `14,400` | `1.8039` | `1.8084` | `1.8131` | **`1.8043`** |
| `nltk_reuters` | `7,470` | `1.3783` | `1.3808` | `1.3604` | **`1.3759`** |
| `nltk_webtext` | `1,200` | `1.8701` | `1.8717` | `1.8636` | **`1.8682`** |
| `oewn_2024_texts` | `14,400` | `1.8630` | `1.8677` | `1.8688` | **`1.8632`** |
| `wikitext2_train` | `14,400` | `1.7899` | `1.7920` | `1.8536` | **`1.7891`** |
| `writingprompts_mit_4000` | `13,962` | `1.8411` | `1.8446` | `1.8643` | **`1.8406`** |

---

## 3. Wavelet `sr-index` ($s=32$) Latency, `H-MIH` 10,240-Bit Search & Zero-Drift Stress Test

### 3.1 `sr-index` Query Latencies (`G2`)

| Operation | Count | Mean (ms) | p50 (ms) | p95 (ms) | p99 (ms) | Target |
|---|---:|---:|---:|---:|---:|---|
| `count(5-gram)` Cold (CLOCK-Pro 4 KB Paged) | `250` | `0.3026` | `0.2938` | **`0.4629`** | `0.6196` | `<= 0.30 ms` |
| `count(5-gram)` Warm (In-RAM `Occ2048` BWT) | `2500` | `0.0140` | `0.0147` | **`0.0209`** | `0.0284` | `<= 0.05 ms` |
| `locate_samples(pattern, k=16)` ($s=32$) | `40` | `2.0014` | `2.1343` | `2.5902` | `2.6492` | Informational |

### 3.2 `H-MIH` `10,240`-Bit Dual-Fiber Nearest-Neighbor Engine (`G3`)

- **Phrase Bank Scale:** **`250,000`** `10,240`-bit Dual-Fiber hypervectors (`2,048` corpus-encoded anchors + isometric XOR compositions, `56 x 15-bit` tables + `64-bit` resident sketches).
- **Recall at $\mu = 0.15$ (`1536` bit flips / `10,240` bits):** **`200 / 200 (100.00%)`** (gate `>= 99.0%`).
- **Query Latency:** `mean = 0.2411 ms`, `p50 = 0.2414 ms`, **`p95 = 0.3604 ms`** (gate `<= 0.50 ms`, stretch target `<= 0.20 ms`).
- **Speedup vs Exact Linear Scan (`519.050 ms/query`):** **`2152.9x`** (gate `>= 50x`).

### 3.3 Continuous Query RSS Stability (`G4`)

- **Workload:** `5,000` warmup + **`100,000`** continuous queries (`75,143.1 queries/s`, elapsed `1.331s`).
- **OS RSS Stability:** `start_rss = 1176.000 MB` $\to$ `end_rss = 1176.875 MB` (**drift = `0.875 MB`**, `tracemalloc` drift = `0.000 MB`).
- **CLOCK-Pro Pool:** `4096` fixed 4 KB frames (`16.000 MB`), hits = `3,492`, misses = `1,538`, evictions = `0`, Merkle verified = `True`.

### 3.4 Reusable S27/S31 Conditional Plausibility & Contrastive PMI Check

- **Premise:** `"The sun was shining brightly in the clear sky,"`
- **Plausible Continuation:** `"so the children played outside in the warm afternoon."` $\to$ `cond_logp = -65.6567`, `pmi = 3.9226`
- **Implausible Continuation:** `"quadratic molybdenum bracketed seventeen perpendicular umbrellas."` $\to$ `cond_logp = -91.4614`, `pmi = -12.2205` (`plausible_ranked_higher = True`)
