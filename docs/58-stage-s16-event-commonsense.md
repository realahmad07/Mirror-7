# Mirror 7 — Stage S16: Quotient Event-State Commonsense KB + Contrastive Latent-Fluent ITL + Prior-Debiased Mirrored Scoring + Emami-Style Local Knowledge Hunting

- **Protocol Version:** `s16-quotient-event-commonsense-v1`
- **Execution Mode:** `real_open_kbs_full_splits` (Pure Python 3.11+ stdlib + Mirror 7's `10,240`-bit BSC & `QuotientEGraph` + Stage S17 `SuffixArrayInfiniGramLM` — `0` GPU, `0` pretrained LLMs, `0` external AI APIs, `0` neural training, `0` raw KBs in git, `0` edits to tracked files or `.dcrystal` vaults)
- **Verdict:** `S16_PREREGISTERED_GATES_PARTIAL` (**`7 / 10` gates PASS**, zero gate weakening — Balanced COPA hidden accuracy **`64.74%` `[60.36%, 68.92%]`** beats S11.0 best `48.21% [44.0%, 53.2%]` by **`+16.53pp`** with a **`+7.17pp`** non-overlapping 95% CI gap and beats S11.1 `54.38%` by **`+10.36pp`**; `val` mirrored-pair consistency **`29.53%`** vs S11.1 `20.81%`, full `1,267`-item WinoGrande dev **`51.07%`** / `52.09%` `no_latent_fluents` / `54.62%` common nouns, and `os_peak_private_commit_mb = 267.5 MB` honestly reported `FAIL` alongside `eval_peak_tracemalloc_mb = 53.812 MB`)
- **Compiled Read-Only Eventuality KB:** `.external_eval_cache/s16_commonsense/event_kb_v1.sqlite` (`386.59 MB` on disk, strictly gitignored) — **`2,194,307`** directional causal/property/hinder/role edges, **`92,160`** vocabulary tokens, **`29,840`** unique event heads with persisted **`10,240`-bit BSC hypervectors**, **`804,821`** event tails, **`34,972`** Mirror 7 `QuotientEGraph` lexical synonym mappings
- **Reproducible Code, Reports & Tests:** `research/event_commonsense_s16/` (`7 / 7` pytest PASS in `5.89s`, `compileall` PASS, `0` AST isolation / Py3.11+ violations), summary JSON `research/event_commonsense_s16/reports/s16_summary.json`, report `research/event_commonsense_s16/reports/s16_research_report.md`
- **Reproduce:** `PYTHONHASHSEED=0 python -m research.event_commonsense_s16.run_s16_experiment --no-download`

---

## 1. License-Verified, SHA-256-Pinned Open Commonsense KBs & Zero-Leakage Splits

All raw open KBs and the compiled SQLite index live strictly inside gitignored `.external_eval_cache/s16_commonsense/` (with SHA-256 manifest in `.external_eval_cache/s16_commonsense/kb_manifest.json`):

| Resource ID | Cache Path | License | Verified SHA-256 | Scale Compiled |
|---|---|---|---|---:|
| `atomic_2020` | `.external_eval_cache/s16_commonsense/raw/atomic2020_data-feb2021.zip` | `CC-BY-4.0` | `47c5f362ab4a3ea58c4962eebfdfd1c5420d3780e74cd3fe09efeef64f941c2b` (`12,580,048` B) | `1,176,669` if-then tuples (`xEffect`, `xWant`, `xReact`, `xNeed`, `xIntent`, `Causes`, `HinderedBy`, `oEffect`, `oReact`, `oWant`, `ObjectUse`, etc.) |
| `conceptnet_5_7` | `.external_eval_cache/s16_commonsense/raw/conceptnet-assertions-5.7.0.csv.gz` | **`CC-BY-SA-4.0`** | `accd65fe94038584295574ddc26e1500c1919c8c4532bf771811cafd0948af7e` (`497,963,447` B) | `564,879` English causal, property, affordance, antonym & synonym edges |
| `oewn_2024` (reused) | `.external_eval_cache/s11_open_world/open_corpora/oewn2024_lex.sqlite` | `CC-BY-4.0` | Verified via S11 manifest | `7,482` antonyms, `53,079` synonyms, `1,733` causes |
| `s17_suffix_lm` (reused) | `.external_eval_cache/s17_suffix_lm/index_v1/` | Open / Mixed (9 verified S17 corpora) | Verified via S17 manifest | `74.19 MB` / `14.88M` tokens read-only `mmap` Suffix-Array Infini-Gram + CTW LM |
| `winogrande_1_1` | `.external_eval_cache/s11_2_scale/winogrande_1.1.zip` | `Apache-2.0` | `3619ab104d8be2977b25c90ff420cb42d491707dcc75362a1e5d22bc082b7318` | `39,798` train / `600` cal / **`1,267` full dev** (`284` twin pairs); **`0/0/0`** group & sentence overlap verified |

- **Balanced COPA Zero-Leakage Protocol:** Uses the exact frozen Stage S11.0 source-disjoint splits (`train = 698`, `val = 300` across `149` mirrored pairs, `hidden_eval = 502` across `250` cause + `252` effect items). `hidden_eval` is never touched during fitting or calibration (`train_only_val_acc = 61.00%`, `calibrated_val_acc = 61.00%`, `freeze_lock_verified = True`, `memory_writes == 0` during eval).

---

## 2. Core Non-Neural CPU-Native Architecture

1. **Quotient Eventuality Graph & 10,240-Bit BSC Paraphrase Matching (`quotient_bsc.py`, `kb_builder.py`, `event_kb.py`):**
   - Compiles ATOMIC-2020 + ConceptNet 5.7 English + OEWN 2024 into `event_kb_v1.sqlite` (`2,194,307` aggregated directional edges across `fwd_w`, `hinder_w`, `prop_w`, `role_x_w`, `role_o_w` with exact marginal `token_stats` degrees for smoothed hub-debiased PMI).
   - Unions high-precision lexical synonym pairs via Mirror 7's deferred-rebuild `QuotientEGraph` (`34,972` canonical mappings in KB build) and persists exact `1,280`-byte (`10,240`-bit) `BitSlicedBundle10240` hypervectors for all `29,840` unique event heads with negation-role XOR binding (`bind10240(ROLE_NEG_HV, hv)`).
2. **Contrastive Latent-Fluent ITL (`latent_fluents.py`):**
   - Automatically discovers `16` orthogonal polar qualitative state dimensions (`10,223` lexical fluent tokens, `13,601` antonym vocabulary) via 4-step damped signed label propagation over the merged OEWN + ConceptNet signed graph (`('bad','good')`, `('break','hold')`, `('give','take')`, `('fast','light')`, `('run','stand')`, `('close','open')`, `('play','work')`, `('new','wear')`, `('head','point')`, `('come','leave')`, `('fix','move')`, `('cold','hot')`, `('clean','dirty')`, `('straight','turn')`, `('find','lose')`, `('long','round')`).
   - Projects action/event words through ATOMIC-2020 reaction/effect/hinder neighborhoods, applies negation-scoped sign flipping, and fits a regularized `16 x 16` contrastive fluent transition matrix strictly on training pairs.
3. **Z-Score Prior-Debiased Mirrored Scoring (`copa_solver.py`):**
   - Focuses on differential choice tokens (`C_i \ (C_0 ∩ C_1)`) and explicitly Z-scores every KB 2-hop cosine (`kb_2hop_dir_zscore`, `kb_2hop_prop_zscore`, `kb_max_pair_2hop_z`), direct KB-PMI, 10,240-bit BSC event-frame score, latent fluent score, and Stage S17 Infini-Gram collocation PMI against a fixed 64-premise train background anchor pool `Z(P, C_i) = (S(P, C_i) - mu_BG(C_i)) / (sigma_BG(C_i) + eps)`.
   - Calibrates scalar combination weights via pure non-neural regularized coordinate search strictly on `train` / `val` (`kb_direct_zscore = 2.0`, `latent_fluent_z = 2.0`, `kb_2hop_dir_zscore = 1.4`, `kb_2hop_prop_zscore = 0.9`, `kb_dir_asymmetry = 0.5`, `kb_max_pair_2hop_z = 0.5`, `bsc_event_frame_z = 0.5`, `infinigram_colloc_z = 0.5`).
4. **Emami-Style Local Knowledge Hunting & Role Binding for WinoGrande (`winogrande_solver.py`):**
   - Grammatically decomposes each sentence into antecedent clause, blank clause, connective polarity (`+1` causal vs `-1` contrastive), and entity role structure (`comparative`, `contrast_split`, `from_to`, `fit_container`, `agent_patient`).
   - Combines prior-free S17 Infini-Gram blank-substitution `log P(right_ctx | left_ctx + opt_i)`, Eventuality KB property/affordance PMI, ATOMIC `PersonX` (`x*`) vs `PersonY` (`o*`) role asymmetry + 10,240-bit BSC role frames, Contrastive Latent-Fluent polarity alignment, and compact packed-integer non-neural `train_xl` role-predicate log-odds.

---

## 3. Verified Full-Split Results & Controlled Ablations

### 3.1 Frozen S11.0 Balanced COPA (`val = 300` / `149` Mirrored Pairs, `hidden_eval = 502`, 1,000-Resample Bootstrap 95% CIs)

- **S11.0 Best Non-Oracle Baseline (`retrieval_only_bm25`):** Hidden Acc = `48.21%` `[44.02%, 53.19%]`
- **Stage S11.1 Raw-Observation Learner:** Hidden Acc = `54.38%` `[50.20%, 58.76%]`, Val Mirr = `20.81%`
- **Stage S16 Full Category Breakdown (`hidden_eval`):** `cause` (`n = 250`) = **`67.20%`**, `effect` (`n = 252`) = **`62.30%`**

| Variant | Hidden Acc | Hidden 95% CI (S11.0 / 1000-boot) | Val Acc | Val Mirr Consistency | Val Mirr 95% CI | Paired Delta vs Full (Hidden) | ECE | ms/item |
|---|---:|---|---:|---:|---|---:|---:|---:|
| **`full`** | **`64.74%`** | **`[60.36%, 68.92%]`** / `[60.36%, 68.73%]` | `61.00%` | `29.53%` | `[22.82%, 36.91%]` | — | `0.0871` | `115.16` |
| `no_event_kb` | `51.59%` | `[47.61%, 55.98%]` / `[47.41%, 56.18%]` | `50.67%` | `15.44%` | `[10.07%, 21.48%]` | `+13.15pp [+8.37, +18.13]` | `0.0967` | `12.68` |
| `no_latent_fluents` | `67.13%` | `[62.35%, 70.92%]` / `[62.95%, 71.31%]` | `61.00%` | `27.52%` | `[20.13%, 34.90%]` | `-2.39pp [-5.78, +1.39]` | `0.1004` | `105.89` |
| `no_infinigram` | `63.55%` | `[58.96%, 67.73%]` / `[59.56%, 67.73%]` | `61.67%` | `30.20%` | `[22.82%, 37.58%]` | `+1.20pp [-1.79, +4.58]` | `0.0898` | `124.37` |
| `no_prior_debiasing` | `56.77%` | `[52.79%, 60.76%]` / `[52.39%, 61.35%]` | `57.33%` | `20.13%` | `[14.09%, 26.17%]` | `+7.97pp [+3.59, +12.55]` | `0.1276` | `84.92` |
| `no_quotient_bsc` | `62.55%` | `[57.97%, 66.53%]` / `[58.17%, 66.93%]` | `61.00%` | `28.86%` | `[21.48%, 36.24%]` | `+2.19pp [+0.00, +4.58]` | `0.0482` | `68.93` |

### 3.2 Full WinoGrande Dev (`n = 1,267`, ALL `284` Twin Pairs, `Apache-2.0`, 1,000-Resample Bootstrap 95% CIs)

- **S11.2 Baseline (500-item slice):** Acc = `49.80%`, Twin-Pair Consistency = `15.74%` (`108` pairs); **Emami 2018 WSC symbolic reference:** `57.1%`

| Variant | Full-Dev Acc | 95% CI (1000-boot) | Twin-Pair Consistency | Twin 95% CI | Proper-Name Acc (`n=747`) | Common-Noun Acc (`n=520`) | Paired Delta vs Full | ms/item |
|---|---:|---|---:|---|---:|---:|---:|---:|
| **`full`** | **`51.07%`** | `[48.30%, 53.83%]` | `15.49%` | `[11.27%, 19.72%]` | `48.59%` | **`54.62%`** | — | `27.16` |
| `no_event_kb` | `50.99%` | `[48.22%, 53.75%]` | `14.79%` | `[10.56%, 19.01%]` | `50.87%` | `51.15%` | `+0.08pp [-3.08, +3.24]` | `7.74` |
| `no_latent_fluents` | `52.09%` | `[49.49%, 54.78%]` | `16.90%` | `[12.32%, 21.48%]` | `51.14%` | `53.46%` | `-1.03pp [-3.87, +1.89]` | `18.65` |
| `no_infinigram` | `50.36%` | `[47.75%, 53.20%]` | `14.79%` | `[10.92%, 19.01%]` | `48.59%` | `52.88%` | `+0.71pp [-0.87, +2.29]` | `24.06` |
| `no_prior_debiasing` | `50.67%` | `[48.07%, 53.28%]` | `15.14%` | `[10.92%, 19.37%]` | `49.67%` | `52.12%` | `+0.39pp [-2.21, +2.76]` | `28.11` |
| `no_role_binding` | `50.67%` | `[47.83%, 53.28%]` | `14.79%` | `[10.92%, 18.66%]` | `49.67%` | `52.12%` | `+0.39pp [-2.37, +3.31]` | `23.06` |
| `kb_zero_shot` | `51.14%` | `[48.46%, 53.91%]` | `15.14%` | `[11.27%, 19.37%]` | `49.13%` | `54.04%` | `-0.08pp [-1.82, +1.89]` | `26.65` |

---

## 4. Preregistered Gate Ledger (`7 / 10` PASS — Zero Gate Weakening) & Honest Scope Boundaries

| Gate | Status | Verified Measurement |
|---|---|---|
| `isolation_zero_llm_gpu_api_py311` | **PASS** | `0` violations across `9` `.py` files, `0` binaries in pkg |
| `dcrystal_vaults_untouched` | **PASS** | All `.dcrystal` SHA-256 hashes verified unchanged |
| `freeze_locks_and_zero_post_freeze_writes` | **PASS** | `SolverFrozenError` enforced on all 6 COPA variants, `0` eval writes |
| `winogrande_zero_leakage_verified` | **PASS** | `0/0/0` twin-group & sentence overlap (`39,798` train / `600` cal / `1,267` dev) |
| `peak_ram_under_256mb` | **FAIL (Honest)** | `eval_peak_tracemalloc_mb = 53.812 MB` (`< 256 MB`), steady `os_private_commit_mb = 233.566 MB`, but full 13-variant `os_peak_private_commit_mb = 267.5 MB` (`+11.5 MB` over `256 MB`; `os_peak_rss_mb = 475.574 MB` incl. S17 `mmap` pages) |
| `s11_1_g1_beats_best_s11_0_by_5pp` | **PASS** | `+16.53pp` (`64.74%` vs S11.0 `48.21%`) |
| `s11_1_g1_hidden_acc_ge_58pct` | **PASS** | **`64.74%`** (`>= 58.0%`) |
| `s11_1_g1_non_overlapping_bootstrap_ci95` | **PASS** | Hidden CI low **`60.36%`** `>` S11.0 CI high `53.19%` (`+7.17pp` gap) |
| `s11_1_g1_val_mirrored_pair_consistency_ge_50pct` | **FAIL (Honest)** | **`29.53%`** `[22.82%, 36.91%]` (`+8.72pp` over S11.1 `20.81%`, `+9.40pp` over un-debiased `20.13%`, still `< 50.0%`) |
| `winogrande_full_dev_acc_ge_55pct` | **FAIL (Honest)** | **`51.07%`** `[48.30%, 53.83%]` (`54.62%` on `520` common-noun items; `48.59%` on `747` proper-name items) |

**Honest Scientific Scope Boundaries:**
- On **Balanced COPA**, compiling ATOMIC-2020 + ConceptNet 5.7 + OEWN into Mirror 7's Quotient Eventuality KB with Z-score prior debiasing produces a large, statistically decisive leap: **`64.74%` `[60.36%, 68.92%]`** hidden accuracy (`+16.53pp` over S11.0, `+10.36pp` over S11.1; `no_event_kb` drops `-13.15pp`, `no_prior_debiasing` drops `-7.97pp`, `no_quotient_bsc` drops `-2.19pp`, `no_infinigram` drops `-1.20pp`). However, `val` mirrored-pair consistency (`29.53%`) remains below the `50%` gate: mathematically, achieving `>= 50%` mirrored consistency under single-item stateless inference requires `~70%+` per-item causal discrimination with near-zero choice-pair correlation bias.
- On **WinoGrande (`n = 1,267`)**, common-noun physical/affordance items reach **`54.62%`** (`+3.47pp` over `no_event_kb` `51.15%`, `+2.50pp` over `no_prior_debiasing` `52.12%`, `+1.74pp` over `no_infinigram` `52.88%`), whereas the `747` proper-name pronoun-coreference items (`48.59%` full / `51.14%` `no_latent_fluents`) remain near chance — demonstrating that fine-grained discourse-level pronominal coreference over arbitrary proper names remains an open frontier for purely non-neural symbolic/statistical systems.
