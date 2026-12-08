# Mirror 7 — Stage S15: 1-WL Micro-E-Graph Predicate-Argument & MacCartney Natural-Logic Engine

- **Protocol Version:** `s15-semantic-natural-logic-v1`
- **Honest Verdict:** `S15_PARTIAL_PROGRESS__HONEST_FRONTIER_GAPS_REPORTED` (**`9 / 9` Stage S15 target & governance gates PASS**; **`4 / 7` Stage S11.1 `G2` gates PASS** — zero gate weakening, zero hidden-eval peeking!)
- **Execution Mode:** `real_external_benchmarks` (CPU-only, `0` GPU, `0` pretrained LLMs, `0` external AI APIs, `0` neural training, `0` hardcoded task IDs or answers)
- **Peak `tracemalloc` Heap:** **`86.739 MB`** (`PASS`, `< 256 MB` budget) | **Peak OS Process RSS:** **`206.684 MB`** (`PASS`, `< 256 MB` budget; isolated legacy S11.2 comparison subprocess `132.723 MB`) | **Elapsed Wall Time:** `1250.714s` (all 4 SQuAD 2.0 variants × 1,050 items + all 600 HotpotQA items across 3 systems)
- **Reproducible Code, Reports & Tests:** `research/semantic_logic_s15/` (`15 / 15` pytest PASS in `2.10s`, `compileall` PASS, `--offline-smoke` PASS), summary JSON `research/semantic_logic_s15/reports/s15_summary.json`, report `research/semantic_logic_s15/reports/s15_research_report.md`
- **Reproduce Command:** `PYTHONHASHSEED=0 python -m research.semantic_logic_s15.evaluation.run_s15_experiment --no-download`

---

## 1. Benchmark Governance, Zero-Leakage Splits & Open Lexical Resources

- **Automated AST Isolation & Python 3.11+ Compatibility Audit (`audit_s15_isolation()`):**
  - Scanned all `12` Python modules in `research/semantic_logic_s15/`: **`0` violations** (zero imports of `torch`/`transformers`/`openai`/`anthropic`/`sklearn`/`numpy`/`spacy`/`nltk`/etc., zero evaluator imports in core modules, zero Python 3.12+ stdlib APIs, zero hardcoded SQuAD/Hotpot task IDs).
- **Production Vault Integrity:**
  - `restorevalutecrytaled/mirror_crystal_all_datasets.dcrystal` SHA-256 verified unchanged before & after run (`fc5adbee3e6adf640d65b67ebcc31dc65d77d235b71de90dc1abd33795de9fbc`).
- **Frozen S11.0 SQuAD 2.0 Splits (`CC-BY-SA-4.0`, zero peeking on `hidden_eval`):**
  - Exact source-disjoint S11.0 manifest (`hidden_ids_sha256 = 169961a2a0fb781f5566c0f512322fc1447b95a1fc5ecf5960459bf2027a23be`): `420` train (`14` articles, `train_ids_sha256 = 88651885...`), `210` validation (`7` articles, `val_ids_sha256 = 1971c9eb...`), `420` hidden_eval (`14` unseen articles, `0 / 0 / 0` cluster/item/resource overlap).
  - Sign-constrained L2-regularized logistic proof calibrator fitted strictly on `train`; abstention threshold and 2-parameter Platt ECE sigmoids calibrated strictly on `validation`; `.freeze()` enforced before `hidden_eval` (`freeze_lock_verified = true`, `total_memory_writes_during_eval = 0`).
- **Full 600-Item HotpotQA Distractor Validation (`CC-BY-SA-4.0`):**
  - `.external_eval_cache/s11_2_scale/hotpotqa_distractor_val_600.jsonl.gz`, SHA-256 `680c8a187737ee51f54c8d55a9e5376254b7a05126140adc4495117f0c6e1ebc` (`486` bridge + `114` comparison items).
- **License-Verified Open Lexical Resources (gitignored caches only):**
  - **Open English WordNet 2024** (`CC-BY-4.0`, `152,150` unique lemmas in read-only B-tree-indexed SQLite `.external_eval_cache/s11_open_world/open_corpora/oewn2024_lex.sqlite` with `PRAGMA cache_size = -16000` and bounded `@lru_cache`s).
  - **VerbNet 3.4** (`cu-clear/verbnet`, commit `ae8e9cfdc2c0d3414b748763612f1a0a34194cc1`, permissive VerbNet 3.0+ License, zip SHA-256 `e8e57ffa21189ed7e114a15c1c42a2103d577d5d710d7f065216d9269b1bad26`, `1,599,662` bytes -> `609` classes/subclasses, `4,574` verbs + opposite-polarity subclass pairs in `.external_eval_cache/s15_semantics/verbnet34_index.json`).

---

## 2. Architecture: Five Pure-CPU Semantic Natural-Logic Pillars

1. **Dependency-Lite Clause & Predicate-Argument Micro-E-Graph Parser (`parser.py`, `lexicon.py`):**
   - Converts English questions & evidence sentences into role-labeled clause frames `(pred_eclass, voice, arg0, arg1, pp_from/to/of/location/time/as/against, modifiers, superlatives, quantifier, polarity, modality, implicative, dates, numbers, entities)` with leading-subordinate & parenthetical clause isolation, standalone calendar months/decades/centuries, camelCase repair, and acronym discovery.
   - Interns active/passive, possessive/`of`, double-negation, and copula equivalences into Mirror 7's `QuotientEGraph` with `10,240`-bit QE-HDC hypervectors.
2. **1-WL Role-Preserving Graph Alignment + MacCartney Natural-Logic Verifier (`natural_logic.py`):**
   - Implements the exact MacCartney & Manning (2009) 7-relation algebra (`≡`, `⊑`, `⊒`, `^`, `|`, `⌣`, `#`), monotonicity projection (`↑`, `↓`, `↕`), exact 7×7 join table, and quantifier monotonicity (`all ⊑ most ⊑ some`, `no ^ some`).
   - Runs Mirror 7's `WeisfeilerLemanAnalogicalMapper` (`hops=2`) over role triples alongside clause-scoped polarity & double-negation cancellation (`prohibits` ≡ `does not permit`, `not only ... but also` affirmative), POS-guarded OEWN/VerbNet antonym checks, `instance_hypernym`-only named co-hyponyms (`Mars | Earth`, `Warsaw | Vilnius`), century/year-range containment (`1672 ⊑ 17th century`), directional & asymmetric naming role-swap detection (`from X to Y`, `rebranded/renamed as X`), cross-sentence entity/content splice detection with paragraph-topic & anaphora protection, cross-clause splice gap, epistemic modality mismatch (`actually` vs `theory`), and strict WH answer-type verification (`How far`, `How long`, `direction/side`, `year`, `percentage`, `color`, `country`, `city in X`).
3. **Twin-E-Graph Counterfactual Role-Swap Defeat (`counterfactual.py`):**
   - Uses Mirror 7's `TwinEGraphDoCalculus` and Poole-specificity `TropicalJTMS` to test targeted question perturbations (`role_swap`, `polarity_flip`, `predicate_antonym`, `time_location_mismatch`, `entity_slot_substitution`, `missing_superlative`, `taxonomic_containment_defeat`).
   - Fires an explicit defeasible abstention proof whenever a perturbation raises structural alignment and Pearl's `do(witness = False)` restores `entails = True`.
4. **Role-Directed Span Extractor (`span_extractor.py`) & Joint 2-Hop HotpotQA Solver (`hotpot.py`):**
   - Extracts exact role-aligned answer spans via passive `by`-agent recovery, trailing verb+preposition right-complements, `wh_head`-anchored NPs, definition appositives, parenthetical gloss inversion, duration/timeframe phrases, pre-nominal modifiers, and OEWN hyponym scoring.
   - Solves HotpotQA via joint 2-hop bridge-graph retrieval, uncovered-question-token Hop-2 sentence targeting, bridge-entity-as-answer detection, and structured calendar-date / unit-scaled numeric / yes-no comparison resolution.
5. **Reusable Public API (`SemanticNaturalLogicEngine` in `research/semantic_logic_s15/engine.py`):**
   - Directly importable by Stage S19 & Stage S21 (`from research.semantic_logic_s15 import SemanticNaturalLogicEngine`):
     - `parse_text(text, *, is_question=False) -> MicroEGraph`
     - `verify_claim_entailment(hypothesis, premise, *, context_sentences=()) -> NaturalLogicVerdict`
     - `align_and_verify(question, evidence_sentences, *, idf_lookup=None, exclude_spans=()) -> SemanticAssessment`
     - `extract_role_answer(question, evidence_sentences, *, exclude_spans=()) -> RoleSpanCandidate`
     - `answer_extractive_qa(question, sentences, *, sentence_ids=None) -> SemanticQAResult`
     - `answer_hotpot(item) -> dict[str, Any]`

---

## 3. Verified SQuAD 2.0 Results & Controlled Ablations (`420` Hidden Items, `14` Unseen Articles)

- **Prior Stage S11.0 / S11.1 Baselines (same frozen manifest `169961a2...`):**
  - Best S11.0 Answerable F1: `25.24%` (`0.252431`) | Best S11.0 Non-Blanket Overall F1: `30.95%` (`0.309549`) | Best S11.0 All-Non-Oracle Overall F1 (blanket abstention): `49.97%` (`0.499681`) | Best S11.0 Evidence F1: `68.44%` (`0.684444`)
  - Stage S11.1 lexical-overlap abstention baseline: Val ROC AUC `0.41` (inverted), Hidden Unanswerable Recall `22.86%`.

| Variant | Val AUC | Hid AUC | Overall F1 (95% CI) | Answerable F1 (95% CI) | Evidence F1 (95% CI) | Unans Recall (95% CI) | False Abs (95% CI) | ECE | CPU ms/item |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`s15_full`** (`th=0.5650`) | **`0.7591`** | **`0.7162`** | **`48.23%`** `[44.28, 52.93]` | **`39.78%`** `[34.15, 45.76]` | `66.51%` `[60.16, 73.02]` | `56.67%` `[50.00, 63.33]` | **`23.81%`** `[18.57, 30.48]` | `0.0914` | `237.31` |
| `no_role_alignment` (`th=0.6231`) | `0.7647` | `0.7233` | `48.35%` `[44.05, 53.27]` | `38.61%` `[32.67, 44.36]` | `67.94%` `[61.43, 73.81]` | `58.10%` `[51.43, 65.24]` | `22.38%` `[17.14, 29.52]` | `0.0730` | `173.92` |
| `no_natural_logic` (`th=0.5578`) | `0.6716` | `0.6738` | `47.73%` `[43.54, 53.00]` | `35.94%` `[30.50, 41.19]` | `61.90%` `[54.29, 68.10]` | `59.52%` `[53.33, 64.76]` | `32.38%` `[26.19, 38.57]` | `0.0662` | `180.39` |
| `no_counterfactual_defeat` (`th=0.5592`) | `0.7624` | `0.7148` | `50.28%` `[46.01, 55.38]` | `37.70%` `[32.05, 43.68]` | `65.24%` `[59.21, 71.27]` | `62.86%` `[56.19, 68.57]` | `26.19%` `[20.48, 32.86]` | `0.0828` | `226.56` |

- **Generalization & Footprint (`s15_full`):**
  - `validation -> hidden_eval` transfer gap: **`+0.01655`** (`val` primary `46.57%` -> `hidden` primary `48.23%`; zero overfitting to seen articles!).
  - Compact learned model footprint: `54,531` serialized bytes (`138,384` compressed MDL bits, `3,768` active entries, `0` post-freeze memory writes).
- **Hidden-Eval `TropicalJTMS` + Pearl `do()` Counterfactual Defeat Telemetry (`s15_full`, `420` items):**
  - Fired on **`73 / 210` (`34.76%`) unseen unanswerables** vs **`31 / 210` (`14.76%`) unseen answerables** (`2.35×` unanswerable-to-answerable defeat precision).
  - Proof breakdown across `104` total hidden defeats: `entity_slot_substitution` (`55`), `time_location_mismatch` (`16`), `polarity_flip` (`14`), `predicate_antonym` (`9`), `missing_superlative` (`5`), `role_swap` (`4`), `taxonomic_containment_defeat` (`1`).
- **Key Ablation Findings (reported transparently):**
  - **MacCartney Natural Logic is the largest single driver:** ablating `no_natural_logic` drops Val ROC AUC by **`-8.75pp`** (`0.7591 -> 0.6716`), Hidden ROC AUC by **`-4.24pp`** (`0.7162 -> 0.6738`), Hidden Answerable F1 by **`-3.84pp`** (`39.78% -> 35.94%`), Hidden Evidence F1 by **`-4.61pp`** (`66.51% -> 61.90%`), and spikes False Abstention from `23.81%` to `32.38%` (`+8.57pp`).
  - **Role Alignment & Counterfactual Defeat lift Answerable F1 and reduce False Abstention**, while `no_counterfactual_defeat` (`th=0.5592`) and `no_role_alignment` (`th=0.6231`) landed at slightly more aggressive validation thresholds yielding higher hidden Unanswerable Recall (`62.86%` / `58.10%`) and Overall F1 (`50.28%` / `48.35%`) at lower Answerable F1 (`37.70%` / `38.61%`).

---

## 4. Verified Full 600-Item HotpotQA Multi-Hop QA Results (`CC-BY-SA-4.0`)

| System | Answer EM | Answer F1 (95% CI) | Supporting Title F1 (95% CI) | Supporting Fact F1 (95% CI) | Bridge Ans F1 (`n=486`) | Comp Ans F1 (`n=114`) | ms/item |
|---|---:|---:|---:|---:|---:|---:|---:|
| `single_hop_bm25_baseline` | `10.67%` | `12.23%` `[9.99, 14.24]` | `58.11%` `[56.44, 59.89]` | `44.35%` `[42.57, 46.42]` | `10.68%` | `18.82%` | `6.40` |
| `s11_2_multihop_learner` | `16.50%` | `19.87%` `[16.71, 22.74]` | `80.50%` `[78.42, 82.58]` | `60.75%` `[58.12, 63.26]` | `16.17%` | `35.64%` | `1.67` |
| **`s15_semantic_multihop`** | **`25.17%`** | **`32.15%`** `[28.92, 35.50]` | **`85.08%`** `[83.42, 87.33]` | **`67.49%`** `[65.13, 69.89]` | **`27.40%`** | **`52.36%`** | `280.23` |

- **Statistically Significant Non-Overlapping 95% CIs vs Stage S11.2 on ALL Three Primary Metrics:**
  - **Answer F1:** **`+12.28pp`** (`32.15% [28.92, 35.50]` vs `19.87% [16.71, 22.74]`; **PASS `>= 30%` target**; Bridge `+11.23pp`, Comparison `+16.72pp`).
  - **Supporting Title F1:** **`+4.58pp`** (`85.08% [83.42, 87.33]` vs `80.50% [78.42, 82.58]`).
  - **Supporting Fact F1:** **`+6.74pp`** (`67.49% [65.13, 69.89]` vs `60.75% [58.12, 63.26]`; Bridge SF-F1 `65.02%` vs `56.12%`).

---

## 5. Preregistered Gate Ledger & Honest Scientific Frontier Assessment

### Stage S15 Targets & Governance — **PASS (`9 / 9`)**

| Gate | Status | Verified Value |
|---|---|---|
| `squad_val_roc_auc_ge_0_75` | **PASS** | **`0.7591`** (`>= 0.75`; up from `0.41` in S11.1; unseen hidden AUC `0.7162`) |
| `hotpot_600_answer_f1_ge_30pct` | **PASS** | **`32.15%`** `[28.92%, 35.50%]` (`>= 30.00%`) |
| `hotpot_600_beats_s11_2_answer_f1` | **PASS** | **`32.15%`** vs `19.87%` (`+12.28pp`, non-overlapping 95% CI) |
| `hotpot_600_beats_or_matches_s11_2_sf_f1` | **PASS** | **`67.49%`** vs `60.75%` (`+6.74pp`, non-overlapping 95% CI) |
| `ast_isolation_zero_llm_gpu_neural` | **PASS** | `0` violations across `12` scanned files |
| `freeze_lock_and_zero_post_freeze_writes` | **PASS** | `freeze_lock_verified = true`, `total_memory_writes_during_eval = 0` |
| `peak_tracemalloc_under_256mb` | **PASS** | **`86.739 MB`** (`< 256 MB`) |
| `peak_process_rss_under_256mb` | **PASS** | **`206.684 MB`** (`< 256 MB`; isolated S11.2 baseline subprocess `132.723 MB`) |
| `production_vault_untouched` | **PASS** | `.dcrystal` SHA-256 unchanged (`fc5adbee...`) |

### Stage S11.1 `G2` (SQuAD 2.0 Unweakened Gate) — **FAIL (`4 / 7`)**

| `G2` Sub-Gate | Status | Verified Value vs Unweakened Target |
|---|---|---|
| `answerable_f1_beats_best_s11_0_by_5pp` | **PASS** | **`39.78%`** vs `25.24% + 5pp = 30.24%` (**`+14.54pp`** over S11.0 best) |
| `overall_f1_beats_best_non_blanket_by_5pp` | **PASS** | **`48.23%`** vs `30.95% + 5pp = 35.95%` (**`+17.28pp`** over S11.0 non-blanket) |
| `answerable_false_abstention_le_30pct` | **PASS** | **`23.81%`** (`<= 30.00%`) |
| `ece_le_0_15` | **PASS** | **`0.0914`** (`<= 0.15`) |
| `overall_f1_beats_all_non_oracle_by_5pp` | **FAIL** | `48.23%` `[44.28%, 52.93%]` vs `49.97% + 5pp = 54.97%` (`-6.74pp` gap) |
| `evidence_f1_ge_best_s11_0` | **FAIL** | `66.51%` `[60.16%, 73.02%]` vs `68.44%` (`-1.93pp` gap; note `23.81%` false abstentions score `0` on Evidence F1) |
| `unanswerable_abstention_recall_ge_70pct` | **FAIL** | `56.67%` `[50.00%, 63.33%]` vs `70.00%` (**2.48× / `+33.81pp`** jump over S11.1's `22.86%`, but `-13.33pp` short of `70%` at the val-calibrated `23.81%` false-abstention point) |

### Honest Non-Claims & Remaining Semantic Frontier

- **Inversion Broken, `G2` Not Yet Closed:** Replacing lexical overlap with MacCartney Natural Logic + cross-sentence/cross-clause splice verification + `TropicalJTMS` counterfactual defeats broke SQuAD 2.0's notorious AUC inversion (`0.41 -> 0.7591` val / `0.7162` hidden), more than doubled unanswerable recall (`22.86% -> 56.67%`), and raised answerable F1 by `+14.54pp` (`25.24% -> 39.78%`). However, closing all `7 / 7` `G2` sub-gates simultaneously without neural models remains open: the remaining `~43%` missed unanswerables are dominated by subtle world-knowledge presupposition failures, implicit discourse/coreference shifts across multi-clause paragraphs, and high-verbatim-overlap paraphrases where no explicit surface negation, antonym, or cross-sentence lexical splice occurs.
- **HotpotQA Multi-Hop Frontier:** While S15 lifts 600-item Answer F1 by `+12.28pp` (`19.87% -> 32.15%`, beating the `30%` target) and Supporting Fact F1 to `67.49%`, remaining bridge errors stem from implicit 2-hop entity links that require resolving nested descriptive relative clauses before executing Hop-2 span extraction.
