# Standalone training workflow (V3 generation)

This is a copy of the training-v2 workflow for the next training generation.
It keeps the same numbered stages and adapter style while changing the default
configuration and model encoding:

- **Architecture:** `transformer_v3` with a shared per-move scoring head, and
  tensorizer schema 4 with public prospective features (type effectiveness,
  STAB, estimated damage fraction, KO probability, speed advantage, switch
  incoming damage, entry-hazard damage).
- **Population defaults (review Phase 1/2):** population size 1, historical
  pool 3, evaluation interval 100, evaluation history limit 3, learning rate
  `7.5e-5`, and HP-only terminal reward (`outcome=0, own_hp=0.5, enemy_hp=0.5`).
- **Potential-based HP shaping:** `RewardConfig.hp_shaping_weight` enables
  HP potential shaping (`Phi=(own_hp-enemy_hp)/2`). It shares the reward
  budget with the other weights (all five must sum to <= 1), logged as
  `reward/hp_shaping`. Compare profiles with e.g.
  `--set-reward outcome_weight=0 own_hp_weight=0.25 enemy_hp_weight=0.25
  speed_weight=0 hp_shaping_weight=0.5` or per-member `--member-reward`
  overrides. `hp_shaping_weight=0` reproduces the old terminal-only reward
  exactly.

V3 checkpoints are schema-4/`transformer_v3` and are not compatible with
V2/schema-3 checkpoints in `training_v2`. Start from a fresh V3 dataset
(stage 01) and BC/warmup run (stages 02–03).

Run **one numbered script at a time** from the repository root. These are small
adapters around the existing implementations, not a second training framework.
They do not start a server, generate synthetic battles, or select an untested
checkpoint automatically.

```bash
cd /home/alex/Projects/ai-cif
uv run --no-sync scripts/training_v3/01_generate_data.py --help
```

After the environment setup below, `--no-sync` preserves the CPU/ROCm extra or
custom CUDA environment you selected. The scripts also work from another
current directory: relative input/output paths are resolved from this
repository root. Argument lists and subprocesses are used directly; no shell
command construction is involved.

## What each improvement means

1. **Data first:** build a dataset and a manifest before training. The existing
   collector plays a semi-random mixture, records decisions from both players,
   resolves labels to legal actions, and keeps train and validation shards
   separate. Stage 2 rejects an incomplete or incompatible manifest.
2. **Behavior cloning (BC):** first teach the policy to imitate those recorded
   actions. Validation chooses `best.pt`, rather than assuming the last epoch is
   best. This is supervised policy learning; this dataset has no value targets.
3. **Privileged-critic warm start:** hold the BC actor and every non-critic
   parameter fixed. Train only the privileged critic on outcomes collected from
   live games, and save the result as a new checkpoint. The upstream warmup
   verifies that non-critic weights are bit-for-bit unchanged.
4. **PPO population self-play:** start every member from the same warmed model,
   then train against the simple-heuristics, current-population, and bounded
   historical-opponent mixtures configured by the existing trainer.
5. **Bounded pools and evaluated checkpoints:** snapshots mark round
   boundaries; `latest.pt` supports resume. Training history defaults to at most
   10 references. Evaluation history defaults to at most 8 recent ages and one
   competitor per age, plus the fixed baseline/heuristic opponents. Those are
   bounds on model/history counts, not a promise that evaluation is quick.
   Evaluation battles are split 50/50 between a fixed local-engine seed/team
   pool (independent of the population step, derived from `team_seed`, opponent
   group and fixed slot) and per-step random seeds. Use
   `--eval-fixed-fraction 0.5` to adjust the split. Evaluation JSON includes
   `by_mode` and W&B logs separate `{log_prefix}/fixed/win_rate` and
   `{log_prefix}/random/win_rate` (plus wins/losses/ties/battles) so fixed
   benchmark progress is readable separately from random-match variance.
6. **A public value signal:** with oracle observations, PPO trains the selected
   privileged value estimate for advantage estimation and also applies
   `public_value_loss` to the public value head. The public signal remains
   available when evaluation has no privileged state. The existing PPO default
   `public_value_coef` is `0.5`; stage 4 exposes it through
   `--set-ppo public_value_coef=...`.
7. **Reproducibility with honest limits:** the existing code seeds workers and
   phases, uses team seeds, and saves/restores RNG state where implemented. A
   external server (in WebSocket mode), asynchronous battle completion, retries, and hardware kernels
   still prevent a promise of bit-identical runs. Record the full command,
   seed, dependency lock, source revision, backend, and engine/server revision. Always reuse
   the same settings and prefix for a resume.

## Prerequisites

- Python **3.14 or newer**, as required by `pyproject.toml`.
- `uv` or an equivalent Python environment with the locked dependencies.
- The repository and its `showdown-sdk` dependency. The SDK source is declared
  in `pyproject.toml`; these wrappers do not vendor or replace it.
- Enough disk space for the selected dataset, checkpoint count, and optimizer
  state. Check the actual sizes during the smoke run before scaling up.

### CPU, CUDA, and ROCm

The repository defines two mutually exclusive PyTorch extras:

```bash
# CPU build for data generation, BC, and CPU-only inspection
uv sync --extra cpu

# AMD ROCm build, using the ROCm 7.2 wheel index declared in pyproject.toml
uv sync --extra rocm
```

Do not request both extras together. They have different wheel indexes and are
explicitly marked as conflicting.

There is **no separate CUDA/NVIDIA or `cuda` extra** in this repository.
Stages 3 and 4 simply require `torch.cuda.is_available()` and then use PyTorch's
`"cuda"` device API, which is also how the ROCm build is addressed. To run them
on NVIDIA, supply a compatible CUDA-enabled PyTorch environment yourself and
verify it with the same check; this guide does not claim an unconfigured CUDA
wheel setup.

```bash
uv run --no-sync python -c "import torch; print(torch.__version__); \
print(torch.version.cuda, torch.version.hip, torch.cuda.is_available())"
```

| Stage | CPU | CUDA/ROCm device |
| --- | --- | --- |
| 01 data generation | Supported; most collection work is Python/SDK/server work | Not required |
| 02 BC | Supported automatically | Optional; choose with `--device auto` or `--device cuda` |
| 03 critic warmup | Not accepted by the upstream trainer | Required |
| 04 population PPO | Not accepted by the upstream trainer | Required |
| 05 selected evaluation | The selected GPU evaluator does not run neural models on CPU | Required |

For CPU-only evaluation, the older `scripts/eval.py` exists, but it hardcodes
`data/models` and `experiments/scores.csv` and does not resume a partially
completed matchup. Stage 5 deliberately uses `scripts/eval_gpu.py`, which has
explicit paths and resumable matchups, rather than hiding those limitations.

The lockfile contains CPU Torch/Torchvision wheels for Linux AArch64 and macOS
ARM64. That does **not** establish ROCm or CUDA support on ARM, and stages 3–5
still enforce their accelerator requirement. No ARM-specific server or GPU
setup is supplied by this repository.

### Battle backend

Training V2 stages 01, 03, 04 and 05 default to **local simulation** using
the upstream battle engine bundled as a pinned npm dependency by Showdown-SDK.
After syncing the Python environment, install Node.js 22.18+ and npm, then run
once (repeat after an SDK engine upgrade):

```bash
uv run --no-sync python -c "from showdown_sdk.local_simulator.runner import NODE_DIRECTORY; print(NODE_DIRECTORY)"
npm --prefix "$(uv run --no-sync python -c 'from showdown_sdk.local_simulator.runner import NODE_DIRECTORY; print(NODE_DIRECTORY)')" ci --omit=optional
```

No external server, unlocked fork, account or WebSocket is required for local
training. Each data-collection process retains one Node worker across its
shards; each rollout/evaluation worker shares one Node engine across its active
lanes. The Python inference broker, action handlers, tensorizer and reward
calculation are unchanged. Stage 1 remains configured for `gen4randombattle`.

For the old server-backed behavior, pass `--backend websocket` to any
battle-running V2 stage; optionally also set `--url` (stage 4 uses
`--set-running url=...`) or `DEFAULT_WEBSOCKET_URL`. Existing direct/legacy
scripts retain their WebSocket default unless `AI_CIF_BATTLE_BACKEND=local`
is explicitly set for the migrated population/evaluation scripts.

Stages 3 and 4 need privileged oracle observations. Locally, only the learner
receives oracle state; opponents and evaluation receive public observations.
For WebSocket mode, use a server that implements oracle/request-state delivery.
Stage 3 fails if collected rollouts contain no oracle observations.

Use distinct dataset directories, population prefixes and result CSVs for the
two backends. Manifests and backend marker files reject incompatible resumes;
complete old datasets and model checkpoints are still valid for offline
training and as initial weights. Leave the marker files alongside outputs.
Local engine seeding removes server-side random team/turn randomness, but
asynchronous inference and GPU kernels can still prevent bit-identical runs.
Choose worker counts according to available CPU and RAM; a Node process adds
memory overhead per worker, so benchmark before scaling to the defaults.

## Start with a small validation

The examples below use separate `*-smoke` paths so they do not mix with a full
run. They exercise plumbing and checkpoint compatibility; they are **not**
expected to produce a strong policy or useful performance estimates.

Install the local SDK engine first, then wait for each command to finish successfully before
starting the next. For stages 3–5, verify the accelerator check first.

### 00 — Benchmark a few stage-4 training iterations

```bash
uv run --no-sync scripts/training_v3/00_benchmark.py \
  --trials 20 \
  --iterations 2 \
  --objective battles_per_second
```

This runs the real stage-4 adapter with population size 2 and a bounded number
of PPO updates per member (default 2), parses the per-iteration timings the
trainer prints, and appends one row per configuration to
`benchmarks/bench_<timestamp>/trials.csv`. The same directory receives per-trial
logs, `summary.txt`, `search_space.json` and `run_info.json`. Trials run
sequentially, one at a time, so timings are not contaminated by contention.

By default a deterministic random search samples the built-in search space
(`running.workers`, `running.threads`, `running.battle_lanes`,
`running.gpu_batch_size`, `running.gpu_batch_wait_ms`,
`training.rollout_battles`, `ppo.epochs`, `ppo.minibatch_size`). The bounds are
chosen to straddle both the current stage-4 defaults (20 workers x 7 lanes,
`gpu_batch_size` 96, `gpu_batch_wait_ms` 1.0, `rollout_battles` 512) and the
older diamond-era settings
(25 workers x 10 lanes, `gpu_batch_size` 32, `gpu_batch_wait_ms` 0.5,
`rollout_battles` 1000, `epochs` 6), so one sweep can say whether higher
concurrency or smaller batches beat the current configuration. Use `--fixed
KEY=VALUE` to pin parameters (for example `--fixed ppo.epochs=4
--fixed ppo.minibatch_size=1024`), or `--search-space path.json` to supply a
different space. Sampled `training.rollout_battles` is raised to at least
`running.workers * running.battle_lanes` so extra concurrent slots are not left
idle (a pinned `--fixed training.rollout_battles=...` is honoured). When a
configuration looks good, refine around its best rows:

```bash
uv run --no-sync scripts/training_v3/00_benchmark.py \
  --refine-from benchmarks/bench_<timestamp>/trials.csv \
  --trials 20 \
  --refine-top 5 \
  --refine-jitter 0.3
```

The objective defaults to `battles_per_second` (higher is better);
`rollout_battles_per_second` and `median_step_seconds` (lower is better) are
also available. The first timed update per member is excluded from the timing
aggregates when a later update exists, because it includes worker/engine
warm-up. Timings come from the trainer's one-decimal-second printout.

If `checkpoints/critic-warmup/critic.pt` does not exist, the benchmark creates
a random V2 checkpoint in its output directory so it can run before stages
01–03. Absolute battle timings depend somewhat on the policy, so pass
`--initial-weights <best.pt>` to measure the real checkpoint. This stage needs
a CUDA/ROCm PyTorch device and the local SDK engine like stages 03–05.

### 00b — Profile every step of a bounded stage-4 run

```bash
uv run --no-sync scripts/training_v3/00_profile.py
```

This runs one tiny stage-4 training pass (population size 2, two PPO updates
per member) with the real trainer in-process and records timings for loader
calls, opponent/model setup, rollout collection, PPO internals, checkpoint
saves, and evaluation. Outputs in `benchmarks/profile_<timestamp>/`:

- `events.csv` — every instrumented call with phase/member/step context and
  per-event CPU/GPU usage
- `worker_events.csv` — worker-side timings inside
  `collect_trajectories_multiprocess` (state vectorization, oracle features,
  Node RPC, protocol parsing/state updates, inference serialization/wait,
  action masking, worker/simulator startup, battle/rollout totals), aggregated
  per collect call across workers
- `steps.csv` — one row per PPO update with rollout, PPO, overhead, GPU broker
  wait/gather/inference/dispatch split, training metrics, and per-step CPU/GPU
  usage
- `summary.txt` — aggregated event timings, a worker-side timing table, and
  per-step breakdown, including mean CPU cores and GPU busy percentages per
  event
- `run_info.json` — hardware/runtime metadata

CPU/GPU usage is sampled around each event and step: process-tree CPU (including
worker and Node children), system CPU from `/proc/stat`, AMD GPU busy/VRAM from
`/sys/class/drm/card*/device/gpu_busy_percent` and `mem_info_vram_*` (auto-found,
or pass `--gpu-sysfs`), and PyTorch CUDA memory per step. Use
`--usage-sample-ms` to change the GPU sampling interval (default 100ms). If no
GPU sysfs device is found, GPU utilization columns stay blank while CPU and
torch memory metrics still work.

Use `--iterations 3 --keep-checkpoints` to profile more updates or retain
checkpoints. Add `--cprofile` for a Python function-level profile
(`cprofile.pstats` + `cprofile.txt`). Extra stage-4 options can be passed with
`--set-training`, `--set-ppo`, `--set-running`, `--set-model`, `--set-reward`.

### 01 — Generate a tiny complete dataset

```bash
uv run --no-sync scripts/training_v3/01_generate_data.py \
  --data-dir data/bc-smoke \
  --train-battles-per-share 1 \
  --validation-battles-per-share 1 \
  --shard-battles 1 \
  --workers 1 \
  --seed 42
```

There are 11 semi-random shares, so this requests 11 train + 11 validation
battles. Upstream collection uses one PyTorch thread per worker. Outputs:

```text
data/bc-smoke/manifest.json
data/bc-smoke/train_*.pt
data/bc-smoke/validation_*.pt
```

**Prerequisite:** installed local SDK engine (or a compatible server in WebSocket mode). **Resume:** rerun the identical
command. Completed manifest shards are skipped, completed orphan shards are
recovered, and incomplete work is retried. Keep all count/path/seed options
unchanged; an incompatible existing manifest is rejected, so use a new data
directory for a different configuration.

The default is instead a large 10,000 train + 1,000 validation battles **per
share** (121,000 total), with 24 workers. Do not launch that accidentally on a
small VM.

### 02 — Train and validate BC

```bash
uv run --no-sync scripts/training_v3/02_train_behavior_cloning.py \
  --data-dir data/bc-smoke \
  --output-dir checkpoints/bc-smoke \
  --epochs 1 \
  --patience 1 \
  --batch-size 64 \
  --train-battles-per-share 1 \
  --validation-battles-per-share 1 \
  --shard-battles 1 \
  --device auto \
  --seed 42
```

**Prerequisite:** a complete manifest from stage 1 with the same format,
vectorization schema, seed, battle counts and shard size. Reuse stage 1's
`--train-battles-per-share`, `--validation-battles-per-share` and
`--shard-battles` values here whenever you changed them. No Showdown server is
needed for this stage. Outputs:

```text
checkpoints/bc-smoke/best.pt
checkpoints/bc-smoke/metrics.jsonl
```

Epoch 0 records the initialization baseline. Checkpoint selection maximizes
held-out `choice_agreement`, then minimizes held-out `choice_ce`.
`best.pt` intentionally contains model weights but no BC optimizer state.

**Resume:** there is no epoch/optimizer resume. Rerunning starts again, truncates
`metrics.jsonl`, and replaces `best.pt` according to the new run's validation.
Use another output directory to preserve earlier results. `--starting-weights`
initializes a new BC run; it is not a resume.

### 03 — Warm only the oracle critic

```bash
uv run --no-sync scripts/training_v3/03_warm_oracle_critic.py \
  --input checkpoints/bc-smoke/best.pt \
  --output checkpoints/critic-smoke/critic.pt \
  --battles 2 \
  --batch-battles 1 \
  --epochs 1 \
  --minibatch-size 64 \
  --workers 1 \
  --threads 1 \
  --battle-lanes 1 \
  --gpu-batch-size 2 \
  --team-seed 42
```

**Prerequisites:** stage-2 `best.pt` (or another compatible V2 actor), a
CUDA/ROCm device, and an oracle-capable battle backend. The default input is
`checkpoints/bc-semi-random-gen4/best.pt`; the default output is
`checkpoints/critic-warmup/critic.pt`. Unlike the upstream default, this adapter
refuses to use the same file for input and output.

The output is the path passed to `--output`. The underlying critic trainer has
fixed model/tensorizer settings, format, reward, and PPO-population imports;
this wrapper changes only its supported arguments and existing `RunningConfig`
fields. It is not a general architecture converter.

**Resume:** warmup saves only at the end. An interruption loses that invocation's
progress; restart it from the BC input. Rerunning writes the selected output, so
use a new output path if the previous warmed model must be preserved.

### 04 — Run tiny bounded population PPO

```bash
uv run --no-sync scripts/training_v3/04_train_population.py \
  --population-prefix smoke-population \
  --initial-weights checkpoints/critic-smoke/critic.pt \
  --population-size 2 \
  --steps-per-round 1 \
  --last-step 1001 \
  --historical-pool-size 2 \
  --max-recovery-blocks 0 \
  --eval-history-limit 0 \
  --eval-battles-per-opponent 1 \
  --no-wandb \
  --set-training rollout_battles=1 eval_interval=1 team_seed=42 \
  --set-ppo epochs=1 minibatch_size=64 public_value_coef=0.5 \
  --set-running workers=1 threads=1 battle_lanes=1 eval_battle_lanes=1 gpu_batch_size=2
```

This runs one PPO update per member (step 1000 to 1001), then a small bounded
evaluation. It disables history-heavy evaluation and recovery only for this
plumbing check. The normal upstream target is step 10,000, with four members,
10 steps per round, and recovery enabled. `TrainingConfig.iterations` does not
control this population loop; `--last-step` is the explicit stopping boundary.

A population of one is supported: the single member trains against a frozen
snapshot of itself plus its own historical snapshot pool. To start smaller and
grow later, pass a round-aligned schedule such as
`--population-schedule 1000:1,3000:4`. At each growth boundary, new members are
cloned from an existing member's round snapshot and begin training from that
frontier. Keep the same schedule and prefix when resuming.

**Prerequisites:** the same warmed checkpoint for every member, accelerator,
and oracle-capable battle backend. The prefix must be one filename, not a relative or
absolute path. Use a fresh prefix for any change to population size, round
timeline, initial weights, checkpoint directory, or other run-defining
settings.

With the default checkpoint directory, outputs are:

```text
checkpoints/smoke-population/population_state.json
checkpoints/smoke-population/eval_results/iteration_01001.json
checkpoints/smoke-population-1/latest.pt
checkpoints/smoke-population-1/iteration_01001.pt
checkpoints/smoke-population-2/latest.pt
checkpoints/smoke-population-2/iteration_01001.pt
```

Each PPO update writes `latest.pt`; round boundaries write
`iteration_NNNNN.pt`. Recovery can intentionally replace a logical-step
checkpoint. Population evaluation JSON is saved during evaluation/recovery and
marked complete at the end. Full runs can create additional member directories
and evaluation checkpoints.

**Resume:** rerun the exact same command. The existing trainer consumes
`population_state.json`, member progress, and evaluation JSON; it can also infer
some lost coordinator state from checkpoints. It does not turn a different
configuration into a compatible resume. There is no automatic “best member”
checkpoint. Use completed evaluation JSON and stage-5 results to choose one.

The `--set-*` values use **`key=value`**, not separate key/value arguments.
Useful `--set-running` fields include `url=...`, `checkpoint_dir=...`,
`workers=...`, `threads=...`, `battle_lanes=...`, `eval_battle_lanes=...`, and
`gpu_batch_size=...`. Keep the same team seed and opponent/reward/PPO settings
for an uninterrupted run.

**Per-member reward profiles:** pass one `--member-reward` per member in the
form `INDEX:KEY=VALUE[,KEY=VALUE...]`, where `INDEX` is the 1-based population
member index and keys are `RewardConfig` fields (`outcome_weight`,
`own_hp_weight`, `enemy_hp_weight`, `speed_weight`, `speed_scale`; short
aliases `outcome`, `own_hp`, `enemy_hp` and `speed` also work). Members without
an override fall back to the shared reward config (including `--set-reward`
overrides). Example:

```bash
uv run --no-sync scripts/training_v3/04_train_population.py \
  --population-prefix run-1000 \
  --wandb-run-prefix run-2000 \
  --member-reward 1:outcome_weight=0,own_hp_weight=0.5,enemy_hp_weight=0.5 \
  --member-reward 2:outcome_weight=0.25,own_hp_weight=0.375,enemy_hp_weight=0.375 \
  --member-reward 3:outcome_weight=0.5,own_hp_weight=0.25,enemy_hp_weight=0.25 \
  --member-reward 4:outcome_weight=1,own_hp_weight=0,enemy_hp_weight=0
```

**Fork W&B runs:** `--wandb-run-prefix run-2000` creates new W&B runs named
`run-2000-<member>` while checkpoints/state stay under the
`--population-prefix` (`run-1000` here). The fork stores its own run IDs in
`wandb_run_id_<prefix>.txt`, so the original runs/IDs are untouched and both
can be resumed independently. The new runs get a fresh config (including the
per-member reward), which a plain resume of the original runs would not.

### 05 — Evaluate selected population checkpoints

This command evaluates both explicit round checkpoints against each other and
the evaluator's four built-in policies:

```bash
uv run --no-sync scripts/training_v3/05_evaluate_population.py \
  --checkpoint checkpoints/smoke-population-1/iteration_01001.pt \
  --checkpoint checkpoints/smoke-population-2/iteration_01001.pt \
  --scores experiments/smoke-population/scores.csv \
  --battles 1 \
  --workers 1 \
  --battle-lanes 1 \
  --worker-torch-threads 1 \
  --gpu-batch-size 2 \
  --team-seed 42 \
  --format gen4randombattle
```

**Prerequisites:** existing selected checkpoints, compatible accelerator and
battle backend. Outputs are appended/updated in the chosen CSV after every completed
matchup. Prefer completed round checkpoints over a changing `latest.pt` when
publishing or comparing results.

Explicit `--checkpoint` options are placed in numbered subdirectories of an
isolated temporary symlink view, so the evaluator cannot accidentally discover
every `.pt` under `checkpoints/`. Same-named checkpoints from different
population members are supported. Alternatively, `--models-dir` selects a
prepared directory; the upstream evaluator includes **all** `*.pt` files
recursively below it.

For `N` explicit checkpoints there are `N + 4` participants including
`random`, `MaxBasePower`, `SimpleHeuristics`, and `BetterHeuristics`.
Combinations with replacement, including self-play, give
`(N + 4)(N + 5) / 2` matchups. Thus the two-checkpoint smoke command has 21
matchups, not one match. Scale `--battles` only after checking this count.

**Resume:** rerun with the same checkpoint selection, format, score path, and
battle target. A row already at the target is skipped; a lower count is extended
by the remaining battles. An unfinished current matchup is not committed.
Neural labels include stable relative paths and a file-hash prefix, so modified
weights do not silently reuse old rows. Keep score files separate when a
different comparison is clearer.

Evaluation itself does not write to W&B; it only writes the score CSV. Use the
optional sidecar below if you want the results in W&B.

### 06 — Log a finished evaluation to W&B (optional sidecar)

`scripts/eval_gpu.py` and `05_evaluate_population.py` stay W&B-free and
resumable. Once a score CSV is complete, publish it to W&B with:

```bash
uv run --no-sync scripts/training_v3/06_log_evaluation_to_wandb.py \
  --scores experiments/run-1000/scores.csv
```

This reads the CSV, aggregates each checkpoint against the four built-in
policies and against the other checkpoints, and logs one series per population
member with `iteration` as the x-axis, so snapshots taken every 500 iterations
compare directly. The logged metrics include:

- `win_rate_vs_<policy>` for `random`, `MaxBasePower`, `SimpleHeuristics`,
  `BetterHeuristics`, plus `win_rate_vs_heuristics` (all four combined).
- `win_rate_vs_checkpoints` (all neural opponents combined), split by
  relationship: `win_rate_vs_own_history` (same member, other iteration),
  `win_rate_vs_own_older`, `win_rate_vs_own_newer`, and
  `win_rate_vs_other_members` (other population members).
- A detail table (`evaluation/details`) with one row per checkpoint matchup,
  including the opponent's member, iteration, and checkpoint path, so you can
  inspect agent-vs-agent results directly.

The logger logs with the population iteration as the W&B step and registers
every metric explicitly against `iteration` (`define_metric`), because the
self-hosted server does not expand metric globs. Use `--dry-run` to print the
summary without logging, and `--wandb-name`, `--wandb-group`,
`--wandb-project`/`--wandb-entity` to control the run. The logger never runs
battles and does not need a GPU.

## Checkpoint compatibility and clean handoffs

- Use the stage-1 generator in this directory, not the older JSONL recorder,
  when training through `ai_cif.rl` BC.
- Use `best.pt`, not an arbitrary last epoch, as the normal stage-3 input.
- Use the warmed critic output as one shared stage-4 `--initial-weights` value;
  do not resume members from different initial models.
- `gpu_inference` per-iteration stats are printed as a `population_stats`
    JSON line (overall plus per-model-class training/current/historical
    requests, batches, mean/max batch sizes and timings) and the benchmark
    records them as `median_gpu_*` columns in `trials.csv`.
- Only mix compatible V3 architecture/tensorizer checkpoints. Population member
  snapshots enforce `transformer-v3+tensorizer-v4`. Schema-3 datasets and V2
  checkpoints belong to `training_v2`; they are not silently converted.
- Do not delete in-use warmup inputs, member snapshots referenced by historical
  schedules, score CSVs, or `population_state.json` during a resume.
- `--no-wandb` is convenient for local validation. Without it, configure W&B;
  the population prefix also forms member run identities.
- Keep smoke and real output paths separate. These adapters intentionally do
  not delete old runs or globally optimize training parameters.

## Upstream surfaces adapted here

These constraints are reported rather than fixed in the upstream files:

- `scripts/train_rl.py` combines generation and BC and has no CLI. Stages 1 and
  2 call `ai_cif.rl.generate_battles()` and `train_model("transformer")`
  separately and bridge the code-based configuration in their own processes.
- The critic and population scripts expose only part of their runtime/topology
  configuration through argparse. The wrappers adapt existing config objects or
  constants before delegating to their `main()` functions.
- `PPOConfig` contains `public_value_coef`, but the upstream override type map
  omits it. Stage 4 registers that existing field in its own process so the
  normal `--set-ppo` parser can consume it.
- The population stopping timeline is code-based; `--last-step` and the other
  bounded topology options adapt it without duplicating training logic.
- The evaluated result and resume behavior differs between `eval.py` and
  `eval_gpu.py` as described above.

## Static validation only

These checks do not connect to Showdown and do not run training:

```bash
uv run --no-sync python -m unittest tests.test_training_v3_scripts
uv run --no-sync python -m compileall -q scripts/training_v3
uv run --no-sync ruff check scripts/training_v3 tests/test_training_v3_scripts.py
```

After installing the SDK's Node dependencies as above, also run the complete
regression suite (including live local-engine integration tests):

```bash
uv run --no-sync python -m unittest discover -s tests
```

The unit tests compile each wrapper, run every `--help`, exercise BC option
propagation with a complete small-manifest layout, verify same-named evaluation
checkpoint selection, and check nested `ai_cif` package discovery. A wheel
build/package-content inspection is also useful before publishing a dist.

### Ranger overnight ablation

From the repository root, run four independent single-member experiments
from the same newly warmed critic (default: 300 PPO updates each):

```bash
bash scripts/training_v3/experiments/run_ranger_ablation.sh ranger-overnight
```

The four combinations are rollout battles 256/128 and PPO epochs 2/4.
All use the same actor checkpoint, reward, team seed, opponents and optimiser
settings apart from the two tested parameters. Recovery updates are disabled
to keep the nominal number of PPO iterations comparable. The script runs
stage 5 on the initial actor and four final checkpoints, writing a score CSV
to `experiments/ranger-overnight/scores.csv`. Use a new prefix for a new
experiment; rerun the identical invocation after an interruption to resume.

By default, stage 3 and stage 4 both use the V3 HP-only terminal reward.
Any reward fields supported by stage 4 can also be passed to stage 3 with
`--set-reward`. The ablation passes the same overrides to both stages.
For example, to test shaping only instead:

```bash
bash scripts/training_v3/experiments/run_ranger_ablation.sh ranger-shaping-ablation \
  outcome_weight=0 own_hp_weight=0 enemy_hp_weight=0 speed_weight=0 hp_shaping_weight=1
```

Environment overrides: `RANGER_STEPS` (multiple of 10, default 300),
`RANGER_INPUT` (default `checkpoints/bc-v3/best.pt`),
`RANGER_WARMUP_BATTLES` (default 5000) and `RANGER_EVAL_BATTLES`
(default 1000 per matchup).

Export the training histories and optionally publish the final evaluation:

```bash
uv run --no-sync scripts/training_v3/06_log_evaluation_to_wandb.py \
  --scores experiments/ranger-overnight/scores.csv --wandb-name ranger-overnight-eval
uv run --no-sync scripts/training_v3/experiments/export_wandb_ranger.py \
  --prefix ranger-overnight --output experiments/ranger-overnight
```

Compare win rates against the initial model and fixed baselines at equal
PPO steps, equal environment battle counts, and per hour of training.
