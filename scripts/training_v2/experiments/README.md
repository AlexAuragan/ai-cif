# Population RL experiment snapshot (Dec 2026)

This folder contains a CSV export of the relevant W&B runs from the
`alexauragan/ai-cif` project and a write-up of what happened during the
reward / PPO early-stop investigation. It is meant to be self-contained so the
data can be shared without W&B access.

All timeseries use `population/step` as the x-axis (one step = one population
iteration = one rollout of `rollout_battles` battles followed by one PPO
update per active member).

---

## Files

| File | Rows | Contents |
|---|---|---|
| `run-1000-1.csv` … `run-1000-4.csv` | 2000 / 2000 / 1500 / 1500 | Batch 1 training histories, steps 1001–3000 (members 3–4 joined at step 1500) |
| `run-2000-1.csv` … `run-2000-4.csv` | 450–460 | Batch 2 training histories, steps 3001–~3450 |
| `run-3000-1.csv` … `run-3000-4.csv` | ~490 | Retuned re-run from step 3300, steps 3301–~3790 |
| `combined_training.csv` | ~10 760 | All 12 training runs concatenated, with a leading `run` column |
| `run_metadata.csv` | 12 | Per-run identity, resume point, PPO/reward/training config, step range, notes |
| `eval-run-1000_summary.csv` | ~80 | `eval-run-1000` aggregate metrics (`metric,value`) |
| `eval-run-1000_details.csv` | 314 | `eval-run-1000` per-matchup table (member × iteration × opponent, battle count, winrate, standard error) |
| `export_wandb_csv.py` | — | Script used to pull these CSVs from W&B (see bottom) |

The per-run training CSVs contain a curated ~49-column subset (see the metric
dictionary). `run-1000-*.csv` lacks `ppo/kl_ratio` because that metric was
added later, with the early-stop fix.

---

## Run identity and timeline

The population run identity is `run-1000` (checkpoint dir
`<checkpoint_dir>/run-1000-{1..4}/`). New W&B run series were forked with
different `--wandb-run-prefix` values while keeping the same population
prefix/checkpoints:

| W&B series | Created | Steps logged | Population | PPO / reward config |
|---|---|---|---|---|
| `run-1000-1..4` | 2026-12-22 | 1001–3000 | batch 1 | lr=5e-5, epochs=1, entropy_coef=0.01, rollout_battles=96, minibatch=352, kl_target=0.02, kl_ratio_threshold=2. Reward: outcome 0.4 / own_hp 0.3 / enemy_hp 0.3 |
| `run-2000-1..4` | 2026-12-26 | 3001–~3450 | batch 2 | lr=1e-4, epochs=4, entropy_coef=0.001, rollout_battles=512, minibatch=352, kl_target=0.02, kl_ratio_threshold=2. Per-model reward weights (below) |
| `eval-run-1000` | 2026-12-25 | eval at steps 1500/2000/2500/3000 | — | separate evaluation of the batch-1 members |
| `run-3000-1..4` | 2026-12-27 | 3301–~3790 | rewind to 3300, retuned | epochs=2, kl_target=0.02, kl_ratio_threshold=1.5, minibatch=352; lr varied over time: **5e-5** (3301–3400), **1e-4** (3401–3460), **7.5e-5** (3461–3790). Same per-model reward weights |

Batch-2 per-member reward weights (`outcome / own_hp / enemy_hp`):

| member | outcome | own_hp | enemy_hp | character |
|---|---|---|---|---|
| 1 | 0 | 0.5 | 0.5 | HP only (no win/loss term) |
| 2 | 0.25 | 0.375 | 0.375 | mostly HP |
| 3 | 0.5 | 0.25 | 0.25 | balanced |
| 4 | 1 | 0 | 0 | outcome only (sparse ±1) |

Chronology of events:

1. **Batch 1 (`run-1000`)** trained steps 1001–3000.
2. **Batch 2 (`run-2000`)** started from step 3001 with the per-model reward
   sweep and PPO config lr=1e-4 / epochs=4 / threshold=2.
3. Steps 3001–3300 of `run-2000` ran with the **original** early-stop logic.
4. Commit `cc9ef6a` ("FIX: Early stop firing too much issue") changed the
   early-stop criterion and was applied at **step 3300**; `run-2000` continued
   3301–3450 with the fix but the old aggressive hyperparameters and
   **degraded badly** (loss/policy-metrics collapse described below).
5. The checkpoint pointers were rewound to step 3300 and the run retuned
   (commit `8d39bc1`: lr=5e-5, epochs=2, kl_ratio_threshold=1.5); this became
   **`run-3000`**. It restarted steps 3301–3400 at lr=5e-5, then tried lr=1e-4
   for 3401–3460 (showed mild warning signs), then settled on **lr=7.5e-5**
   from 3461 onward, which is stable and slowly improving.

> **Important overlap:** `run-2000` and `run-3000` both cover steps 3301–3450.
> They are *different attempts* from the same step-3300 checkpoint: `run-2000`
> used the old aggressive hyperparameters (degraded), `run-3000` the retuned
> ones. Do not blindly concatenate them; use `run-3000` for the current run.

---

## What went wrong, and the fix

### The early-stop bug

`ai_cif/training/ppo.py` stops an update early when the policy has drifted too
far from the rollout (behaviour) policy, measured by an approximate KL. The
original implementation computed a per-minibatch KL estimate and stopped the
entire update as soon as **any single minibatch** exceeded
`kl_target * kl_ratio_threshold` (0.02 × 2 = 0.04). Because an epoch has ~37
minibatches (≈13k decisions / 352) and each minibatch estimate is noisy, this
"max over minibatches" fired on essentially every update
(`ppo/early_stop == 1` on 100% of updates) even though the update's
decision-weighted mean KL was only ~0.010.

**Fix (commit `cc9ef6a`):** stop on the decision-weighted mean KL over the
minibatches evaluated so far in the update, and added a
`ppo/kl_ratio = approx_kl / kl_target` metric directly comparable to
`kl_ratio_threshold` (a test in `tests/test_ppo_updates.py` covers the
mean-vs-minibatch behaviour). This matches the usual PPO "mean KL exceeds
target" early-stop design.

**Consequence:** updates are now allowed to run much longer / take bigger
steps. That exposed that the batch-2 hyperparameters (lr=1e-4, epochs=4,
threshold=2 → stop at mean KL 0.04) were too aggressive:

- `ppo/approx_kl` jumped ~0.010 → ~0.04, `kl_ratio` pinned at ~2.0,
- `clip_fraction` ~0.055 → ~0.11,
- `ppo/entropy` rose steadily (0.3 → 0.5–0.7),
- `ppo/explained_variance` collapsed (e.g. 0.39 → ~0.25 on member 1, 0.10 → ~0),
- training win rate and reward dropped on all four members.

### The retune

Commit `8d39bc1` reduced the update budget: **epochs 4→2**,
**kl_ratio_threshold 2→1.5** (stop at mean KL 0.03), **lr 1e-4→5e-5**, and the
run was rewound to the last healthy checkpoint (step 3300) as `run-3000`.
The lr was then adjusted twice more during `run-3000`:

- **lr=5e-5** (3301–3400): immediately healthy — `kl_ratio` ≈ 0.31,
  `clip_fraction` ≈ 0.035, `early_stop` ~0, entropy declining,
  `explained_variance` recovering, win rate/reward slightly up.
- **lr=1e-4** (3401–3460): guardrails held (`kl_ratio` ≈ 0.78, `clip` ≈ 0.07)
  but entropy started climbing again and members 2–4 win rate/reward dipped.
- **lr=7.5e-5** (3461–3790): the sweet spot — `kl_ratio` ≈ 0.48–0.59,
  `clip` ≈ 0.05, `early_stop` = 0, `explained_variance` stable/recovered,
  entropy stabilizing, win rate/reward stable-to-slowly-improving.

---

## Key findings

1. **Loss magnitude is not comparable across reward functions.** `total_loss`
   is dominated by the value-head MSE, which scales with the reward variance.
   In batch 2, around step 3240, member 1 (HP-only, reward std ≈ 0.009) had
   total loss ≈ 0.008 (value_loss ≈ 0.0065) while member 4 (outcome-only ±1,
   reward std ≈ 0.047) had total loss ≈ 0.33 (value_loss ≈ 0.225) — a ~40×
   difference almost entirely explained by reward scale, not by learning.
   Comparing loss across members with different reward configs is misleading.

2. **A "very low loss" does not mean the policy stopped learning.** Under the
   healthy retune, `ppo/explained_variance` was still only ~0.1–0.4 (well
   below 1.0), `ppo/approx_kl` was non-zero, and behaviour kept changing.

3. **Learning is happening, but it is hidden by self-play win rate.**
   `train/win_rate` hovers around 0.5 by construction: 85% of training battles
   are against the current/historical population members (which improve
   alongside the agent). The fixed benchmark opponent
   `train/simple_heuristics/win_rate` is the meaningful absolute-strength
   signal, and it rose significantly for every member over steps 1000–3800:

   | member | first window* | ~3601–3800 |
   |---|---|---|
   | 1 (HP-only) | 0.477 | 0.605 |
   | 2 (mostly HP) | 0.465 | 0.576 |
   | 3 (balanced) | 0.497 | 0.576 |
   | 4 (outcome-only) | 0.511 | 0.568 |

   \* first window is steps 1001–1200 for members 1–2 and 1501–1700 for
   members 3–4 (they join the population at step 1500).

   Behaviour also changed in a sensible direction: for member 1, end-of-battle
   `own_hp_fraction` rose 0.134 (1401–1600) → 0.172 (3601–3800) while
   `enemy_hp_fraction` fell 0.141 → 0.131, and battles became longer
   (mean moves 19.5 → 21.9).

4. **Progress is slow**, especially for the outcome-heavy members 3–4, and the
   recent safe retune deliberately reduced per-update size (this is the cost of
   fixing the instability). The HP-only member is the strongest vs the fixed
   opponent, consistent with the dense HP reward providing a better signal.

---

## Metric dictionary (CSV columns)

- `population/step` — population iteration index. `_step` — W&B internal step.
- `population/model_index` — member number 1–4.
- `population/ppo_updates_total` — cumulative PPO updates for the member.
- `population/recovery_updates_total` — cumulative "recovery" PPO updates
  (extra updates after a benchmark regression; 0 for these runs).
- `optimizer/learning_rate` — actual lr used at that step. **Use this, not the
  run config**, because `run-3000` changed lr mid-run while W&B kept the
  original config.
- Training performance:
  - `train/win_rate` — win rate over the training opponent mix
    (current 42.5%, historical 42.5%, simple_heuristics 15%).
  - `train/current/win_rate`, `train/historical/win_rate` — vs the population
    itself / its past snapshots (near 0.5 in self-play).
  - `train/simple_heuristics/win_rate` — vs a **fixed** heuristic bot
    (absolute-strength proxy; ~15% of battles per rollout, so noisy at single
    steps — aggregate over windows).
  - `train/mean_reward` — mean per-battle reward (scale depends on the member's
    reward config; not comparable across members/config changes).
  - `train/battles`, `train/wins`, `train/losses`, `train/ties`,
    `train/decisions`, `train/mean_decisions_per_battle`.
- Reward components: `reward/total`, `reward/outcome`, `reward/own_hp`,
  `reward/enemy_damage`, `reward/speed` (each is the corresponding weighted
  contribution, averaged over the rollout's battles).
- Battle behaviour: `battle/own_hp_fraction`, `battle/enemy_hp_fraction` —
  end-of-battle HP fractions averaged over the team(s); `battle/mean_moves`.
- PPO:
  - `ppo/policy_loss`, `ppo/value_loss`, `ppo/public_value_loss`,
    `ppo/total_loss` (= policy + 0.5·value + 0.5·public_value − entropy_coef·entropy).
  - `ppo/entropy` — mean policy entropy (nats) over masked legal actions.
  - `ppo/approx_kl` — decision-weighted mean of the k3 estimator
    `((r−1) − log r)` over the minibatches evaluated in the update.
  - `ppo/kl_ratio` — `approx_kl / kl_target`; early-stop triggers when it
    exceeds `kl_ratio_threshold`.
  - `ppo/max_approx_kl` — worst per-minibatch KL estimate (diagnostic only).
  - `ppo/clip_fraction` — fraction of ratios outside `1 ± clip_epsilon`.
  - `ppo/early_stop` — 1 if the KL brake stopped the update early.
  - `ppo/explained_variance` — 1 − Var(target−value)/Var(target).
  - `ppo/mean_value`, `ppo/mean_return`, `ppo/seconds`.
- Timing: `train/rollout_seconds`, `train/ppo_seconds`,
  `train/overhead_seconds`, `train/step_seconds`.

W&B also logs duplicate `train/*` aliases for the PPO metrics
(e.g. `train/approx_kl == ppo/approx_kl`); the CSVs keep the canonical
`ppo/*` versions plus `train/*` for win-rate/reward/battle/rollout fields.

---

## Caveats

- **Overlapping attempts:** `run-2000` (steps 3301–3450, old aggressive config)
  and `run-3000` (3301+, retuned) overlap from the same step-3300 checkpoint.
  They are not the same trajectory.
- **Run config vs actual lr:** `run-3000`'s W&B config still shows
  `learning_rate=5e-5` (set when the run was first created) but the actual lr
  changed to 1e-4 then 7.5e-5; see `optimizer/learning_rate`.
- **Reward config changed between batches:** `train/mean_reward` and
  `reward/*` are not comparable across the step-3000 boundary (batch 1 used
  outcome 0.4 / hp 0.3 / 0.3; batch 2 used per-model weights). Win rates are
  comparable.
- **Self-play equilibrium:** overall `train/win_rate` ≈ 0.5 is expected; use
  `train/simple_heuristics/win_rate` or the eval results for absolute strength.
- **No batch-2 evaluation yet:** `eval-run-1000` evaluates only batch-1 members
  (`run-1000-1..4`, checkpoint iterations 1500/2000/2500/3000 vs fixed and
  peer opponents). The in-loop evaluation results for later steps are stored in
  the checkpoint tree (`<checkpoint_dir>/run-1000/eval_results/iteration_*.json`)
  and are not included here.
- **Noise:** single-step win rates from 512 battles have ~±0.02 standard error;
  aggregate over rolling windows before drawing conclusions.
- **Export quirks:** these CSVs were pulled from the W&B server
  (`https://forge.coreweave.com/api/wandb`) via `run.history(keys=None,
  samples=10000)`. Requesting an explicit key list (or `scan_history`) on this
  server silently sampled/dropped rows for some runs, so the full history is
  fetched and filtered locally. Duplicate identical history rows were
  de-duplicated by `population/step`.

---

## Reproducing the export

```bash
export WANDB_BASE_URL=https://forge.coreweave.com/api/wandb
export WANDB_API_KEY=<your key>
python scripts/training_v2/experiments/export_wandb_csv.py
```

The script looks up `run-1000-*`, `run-2000-*`, `run-3000-*`, and
`eval-run-1000` in project `ai-cif` and rewrites the CSVs in this directory.
