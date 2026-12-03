# Stage S13 — Noisy, Stochastic & Partially-Observable Interactive Worlds (5-Seed Report)

- **Verdict:** `S13_STOCHASTIC_INTERACTIVE_LEARNING_AND_TOOL_USE_PASSED` (`11/11` gates passed)
- **Wall Time:** `8.853s` | **Peak RAM:** `1.467 MB`

| Domain | Policy | Goal Success (95% CI) | Failed Actions | Tool Calls |
|---|---|---:|---:|---:|
| `s13_relay_ops` | `s13_stochastic_shard_itl_rdc` | `100.00% [100.0,100.0]` | `0.23` | `1.00` |
| `s13_relay_ops` | `ablation_no_tool_use` | `66.67% [66.7,66.7]` | `2.62` | `0.00` |
| `s13_relay_ops` | `ablation_no_belief_no_tools` | `33.33% [33.3,33.3]` | `5.07` | `0.00` |
| `s13_relay_ops` | `deterministic_itl_s3_baseline` | `33.33% [33.3,33.3]` | `5.70` | `0.00` |
| `s13_relay_ops` | `random_interactive_policy` | `0.56% [-1.0,2.1]` | `5.48` | `0.00` |
| `s13_relay_ops` | `isolated_bayesian_oracle` | `100.00% [100.0,100.0]` | `0.24` | `0.67` |
| `s13_alien_hydro` | `s13_stochastic_shard_itl_rdc` | `100.00% [100.0,100.0]` | `0.27` | `1.00` |
| `s13_alien_hydro` | `ablation_no_tool_use` | `66.67% [66.7,66.7]` | `2.90` | `0.00` |
| `s13_alien_hydro` | `ablation_no_belief_no_tools` | `33.33% [33.3,33.3]` | `5.42` | `0.00` |
| `s13_alien_hydro` | `deterministic_itl_s3_baseline` | `33.33% [33.3,33.3]` | `5.72` | `0.00` |
| `s13_alien_hydro` | `random_interactive_policy` | `2.22% [0.7,3.8]` | `5.80` | `0.00` |
| `s13_alien_hydro` | `isolated_bayesian_oracle` | `100.00% [100.0,100.0]` | `0.27` | `0.67` |
