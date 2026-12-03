# Stage S12 — Open-Ended Compositional Program Synthesis & Library Invention (MBPP + HumanEval)

- **Verdict:** `S12_OPEN_SYNTHESIS_NONZERO_FOUNDATION_PASSED__FULL_GPT_CODING_PARITY_NOT_CLAIMED` (`8/8` gates passed)
- **Prior Mirror 7 MBPP Baseline:** `0 / 20 (0.00%)` | **Peak RAM:** `16.682 MB`
- **Train Library Mined (MBPP train `task_id >= 601`):** `355` AST templates (`456` total skills)

| Variant | MBPP Held-Out Pass@1 | MBPP Mean Evals | HumanEval Zero-Shot Pass@1 | MDL Bits |
|---|---:|---:|---:|---:|
| `s12_shard_itl_rdc_full` | `30/120 (25.00%)` | `53.73` | `13/164 (7.93%)` | `121,624` |
| `ablation_no_train_library` | `20/120 (16.67%)` | `47.32` | `13/164 (7.93%)` | `15,320` |
| `ablation_no_cegis_repairs` | `28/120 (23.33%)` | `48.92` | `12/164 (7.32%)` | `121,624` |
| `ablation_no_shard_ranking` | `23/120 (19.17%)` | `69.62` | `14/164 (8.54%)` | `121,624` |
