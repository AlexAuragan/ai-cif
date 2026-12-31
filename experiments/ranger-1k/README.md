# Ranger 1K runs (V3)

Exported from W&B project `ai-cif` by
`scripts/training_v3/experiments/export_wandb_ranger.py`.

## Training runs

| File | W&B run | Config |
|---|---|---|
| `ranger-1__yi1p0b7n.csv` | `ranger-1` | rollout 512, HP-only terminal reward, 1000 steps (1000→2000), 8.85 h |
| `ranger-256-1__byb7lb9s.csv` | `ranger-256-1` | rollout 256, HP-only terminal reward, 1000 steps, 5.00 h |
| `ranger-shaping-1__d9q44yhb.csv` | `ranger-shaping-1` (config prefix `ranger-shaping-fixed`) | rollout 256, shaping-only reward (`hp_shaping_weight=1`, other weights 0), 1000 steps, 5.13 h |
| `legacy/ranger-1__aijzt25n.csv` | old `ranger-1` | Sept 2026 DTPO run with the same name; separate, not part of the V3 comparison |

Each per-run CSV contains the full W&B history (all 296 scalar columns for V3
runs, deduplicated by `population/step`). `combined_training.csv` concatenates
the three V3 runs with a leading `run` column. `run_metadata.csv` summarizes
identity/config/step ranges; `run_configs.json` contains the full W&B configs.

## Evaluation

`eval-ranger-1k-eval_summary.csv`, `eval-ranger-1k-eval_config.json` and
`eval-ranger-1k-eval_details.csv` are from the latest `ranger-1k-eval` run
(`c2kez3q3`): 4 checkpoints evaluated at iteration 2000, 14,000 battles each,
across built-in policies and pairwise neural matchups.

Note: the `ranger-1k-eval` summary/config still uses the old member names
(`ranger-shaping-fixed-1` = current `ranger-shaping-1`, plus the deleted
pre-fix `ranger-shaping1-1`). Only currently existing W&B runs could be
exported: `ranger-1`, `ranger-256-1`, `ranger-shaping-1`, `ranger-1k-eval`, and
the legacy Sept 2026 `ranger-1`.
