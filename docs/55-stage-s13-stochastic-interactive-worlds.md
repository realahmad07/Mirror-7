# Mirror 7 — Stage S13: Noisy, Stochastic & Partially-Observable Interactive Worlds + Active Tool Use

- **Protocol Version:** `s13-stochastic-interactive-worlds-v1`
- **Verdict:** `S13_STOCHASTIC_INTERACTIVE_LEARNING_AND_TOOL_USE_PASSED` (**`11 / 11` gates PASS**)
- **Seeds:** `5` independent seeds (`101, 202, 303, 404, 505`), `36` unseen test episodes per domain per seed (`180` episodes/domain)
- **Peak `tracemalloc` Heap:** **`1.467 MB`** (`< 64 MB` budget) | **Wall Time:** `8.853s` | **AST Domain-Literal Isolation:** `PASS` (`0` violations)
- **Reproducible Code & Tests:** `research/stochastic_world_s13/` (`2 / 2` pytest PASS), summary JSON `research/stochastic_world_s13/reports/s13_summary.json`

## 1. Scientific Motivation: Moving Beyond Deterministic S0–S10 Worlds

Stages S0–S10 proved relational operator induction (`ITL`), refutation (`RDC`), and hyperdimensional indexing (`SHARD`) in **deterministic, fully observable** worlds where one failed transition immediately refutes an operator. Real environments violate all three assumptions simultaneously:
1. **Stochastic Transitions:** Valid actions succeed with probability `p_succ` (`0.78`–`0.90`) and stochastically slip with probability `1 - p_succ`.
2. **Partial Observability & Noisy Sensors:** Critical state predicates (e.g. `channel_clear`, `seal_intact`) are hidden behind `82%`-accurate noisy sensors (`18%` sensor flip rate).
3. **Interactive Diagnostic Tool Use:** Agents can invoke an explicit `telemetry_probe` tool (`97%` accuracy) to collapse latent belief entropy before executing risky irreversible world actions.

## 2. Core CPU-Native Algorithms Introduced

- **Probabilistic `StochasticOperatorCard` (`learner/stochastic_card.py`):** Induces lifted preconditions under stochastic noise via log-odds discriminative filtering (`+` vs `-` transitions) and Beta-Binomial posterior success-rate estimation (`alpha / (alpha + beta)`), outperforming deterministic S3 intersection which collapses whenever a valid action stochastically slips.
- **Wald Sequential Probability Ratio Test (`SPRTMonitor`):** Replaces brittle 1-shot deterministic refutation with exact sequential log-likelihood ratio monitoring (`H0: p = p_hat` vs `H1: p = 0.25 * p_hat`), distinguishing benign stochastic slips (`<= 2%` false alarm rate) from genuinely poisoned/drifted dynamics (`100%` detection in `~5.8` steps).
- **Exact Bayesian Belief Filter + Information-Gain Tool Policy (`learner/belief_tracker.py`):** Maintains posterior beliefs over hidden latent predicates across noisy observations and action outcomes, invoking `telemetry_probe` whenever latent Shannon entropy exceeds threshold and executing belief-optimal plans toward unseen goals.

## 3. Verified 5-Seed Results (Primary + 100%-Alien Domain)

### 3.1 Probabilistic Schema Induction & Wald SPRT Noise Robustness

| Domain | S13 Schema F1 (95% CI) | Det S3 Baseline F1 | Prob MAE | SPRT Healthy False Alarm | SPRT Poison Detection | Mean Steps to Detect |
|---|---:|---:|---:|---:|---:|---:|
| `s13_relay_ops` (Primary) | **`98.46% [94.2, 100.0]`** | `44.76%` | `0.0807` | **`1.00%`** | **`100.00%`** | `5.82` |
| `s13_alien_hydro` (100% Alien) | **`98.18% [93.1, 100.0]`** | `55.95%` | `0.1001` | **`2.00%`** | **`100.00%`** | `4.77` |

### 3.2 Interactive Planning, Belief Tracking & Active Tool-Use Ablations (`180` Episodes/Domain)

| Domain | Policy | Goal Success (95% CI) | Mean Failed Actions | Mean Tool Calls |
|---|---|---:|---:|---:|
| `s13_relay_ops` | **`s13_stochastic_shard_itl_rdc`** | **`100.00% [100.0, 100.0]`** | **`0.23`** | `1.00` |
| `s13_relay_ops` | `ablation_no_tool_use` | `66.67% [66.7, 66.7]` | `2.62` | `0.00` |
| `s13_relay_ops` | `ablation_no_belief_no_tools` | `33.33% [33.3, 33.3]` | `5.07` | `0.00` |
| `s13_relay_ops` | `deterministic_itl_s3_baseline` | `33.33% [33.3, 33.3]` | `5.70` | `0.00` |
| `s13_relay_ops` | `random_interactive_policy` | `0.56% [-1.0, 2.1]` | `5.48` | `0.00` |
| `s13_relay_ops` | `isolated_bayesian_oracle` | `100.00% [100.0, 100.0]` | `0.24` | `0.67` |
| `s13_alien_hydro` | **`s13_stochastic_shard_itl_rdc`** | **`100.00% [100.0, 100.0]`** | **`0.27`** | `1.00` |
| `s13_alien_hydro` | `ablation_no_tool_use` | `66.67% [66.7, 66.7]` | `2.90` | `0.00` |
| `s13_alien_hydro` | `ablation_no_belief_no_tools` | `33.33% [33.3, 33.3]` | `5.42` | `0.00` |
| `s13_alien_hydro` | `deterministic_itl_s3_baseline` | `33.33% [33.3, 33.3]` | `5.72` | `0.00` |
| `s13_alien_hydro` | `random_interactive_policy` | `2.22% [0.7, 3.8]` | `5.80` | `0.00` |
| `s13_alien_hydro` | `isolated_bayesian_oracle` | `100.00% [100.0, 100.0]` | `0.27` | `0.67` |

## 4. Honest Conclusions

- **Massive Noise-Robust Generalization:** Probabilistic `StochasticOperatorCard` + Bayesian belief tracking + active tool use lifts goal success from `33.33%` (deterministic S3 baseline) to **`100.00%`** across BOTH primary and 100%-alien unseen domains (`+66.67pp`), matching the isolated Bayesian oracle in `< 1.5 MB` peak RAM.
- **Scope Boundary:** Stage S13 operates on discrete symbolic POMDPs with parameterized binary predicates; continuous control / high-dimensional raw visual POMDPs remain outside the scope of this discrete CPU-native study.
