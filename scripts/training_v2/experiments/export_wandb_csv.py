"""Export the W&B run histories for the reward/early-stop investigation to CSV.

Run from the repository root with WANDB_BASE_URL and WANDB_API_KEY set:

    python scripts/training_v2/experiments/export_wandb_csv.py

Outputs (next to this script):
  run-1000-*.csv, run-2000-*.csv, run-3000-*.csv  per-run training histories
  combined_training.csv                            all training runs concatenated
  run_metadata.csv                                 config/identity per run
  eval-run-1000_summary.csv                        eval-run-1000 summary metrics
  eval-run-1000_details.csv                        eval-run-1000 per-matchup table
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import wandb

OUT = Path(__file__).resolve().parent
ARTIFACT_TABLE = (
    OUT.parents[2]
    / "artifacts"
    / "run-7zibbmzo-evaluationdetails-DHPM3Q:v0"
    / "evaluation"
    / "details.table.json"
)

PROJECT = "ai-cif"

# Curated, ordered columns for the per-run training histories. Keys absent from
# a given run (older runs predate some metrics) are simply omitted for that run.
COLUMN_ORDER = [
    "population/step",
    "_step",
    "population/model_index",
    "population/ppo_updates_total",
    "population/recovery_updates_total",
    "optimizer/learning_rate",
    "train/battles",
    "train/decisions",
    "train/wins",
    "train/losses",
    "train/ties",
    "train/win_rate",
    "train/mean_reward",
    "train/mean_decisions_per_battle",
    "train/current/battles",
    "train/current/win_rate",
    "train/current/mean_reward",
    "train/historical/battles",
    "train/historical/win_rate",
    "train/historical/mean_reward",
    "train/simple_heuristics/battles",
    "train/simple_heuristics/win_rate",
    "train/simple_heuristics/mean_reward",
    "reward/total",
    "reward/outcome",
    "reward/own_hp",
    "reward/enemy_damage",
    "reward/speed",
    "battle/own_hp_fraction",
    "battle/enemy_hp_fraction",
    "battle/mean_moves",
    "ppo/policy_loss",
    "ppo/value_loss",
    "ppo/public_value_loss",
    "ppo/entropy",
    "ppo/total_loss",
    "ppo/approx_kl",
    "ppo/kl_ratio",
    "ppo/max_approx_kl",
    "ppo/clip_fraction",
    "ppo/early_stop",
    "ppo/mean_value",
    "ppo/mean_return",
    "ppo/explained_variance",
    "ppo/seconds",
    "train/rollout_seconds",
    "train/rollout_battles_per_second",
    "train/rollout_decisions_per_second",
    "train/ppo_seconds",
    "train/overhead_seconds",
    "train/step_seconds",
    "gpu_inference/requests",
    "gpu_inference/batches",
    "gpu_inference/mean_batch_size",
    "gpu_inference/max_batch_size",
    "gpu_inference/seconds",
    "gpu_inference/requests_per_inference_second",
    "gpu_inference/batch_wait_seconds",
    "gpu_inference/gather_seconds",
    "gpu_inference/dispatch_seconds",
    "gpu_inference/by_model_class/training/requests",
    "gpu_inference/by_model_class/training/batches",
    "gpu_inference/by_model_class/training/mean_batch_size",
    "gpu_inference/by_model_class/training/max_batch_size",
    "gpu_inference/by_model_class/training/seconds",
    "gpu_inference/by_model_class/current/requests",
    "gpu_inference/by_model_class/current/batches",
    "gpu_inference/by_model_class/current/mean_batch_size",
    "gpu_inference/by_model_class/current/max_batch_size",
    "gpu_inference/by_model_class/current/seconds",
    "gpu_inference/by_model_class/historical/requests",
    "gpu_inference/by_model_class/historical/batches",
    "gpu_inference/by_model_class/historical/mean_batch_size",
    "gpu_inference/by_model_class/historical/max_batch_size",
    "gpu_inference/by_model_class/historical/seconds",
]

NOTES = {
    "run-1000-": (
        "Batch 1 (reward outcome=0.4/hp=0.3/0.3; lr=5e-5, epochs=1, "
        "entropy_coef=0.01, rollout_battles=96). Original max-KL early stop. "
        "Training history available 1001-2280 in W&B."
    ),
    "run-2000-": (
        "Batch 2 (per-model reward sweep; lr=1e-4, epochs=4, "
        "kl_ratio_threshold=2, rollout_battles=512). Steps 3001-3300 used the "
        "original max-KL early stop; steps 3301-3450 used the mean-KL fix but "
        "the old aggressive hyperparameters, which caused the collapse."
    ),
    "run-3000-": (
        "Rewound to step 3300 with the retuned config (epochs=2, "
        "kl_ratio_threshold=1.5). learning_rate: 5e-5 for 3301-3400, "
        "1e-4 for 3401-3460, 7.5e-5 for 3461 onward (see "
        "optimizer/learning_rate column). Steps 3301-3450 re-do run-2000's "
        "failed segment with the retuned settings."
    ),
}


def _run_group(name: str) -> str:
    for prefix in ("run-1000-", "run-2000-", "run-3000-"):
        if name.startswith(prefix):
            return prefix
    return ""


def _clean(value):
    if isinstance(value, float) and math.isnan(value):
        return ""
    if hasattr(value, "items"):
        return json.dumps(dict(value))
    if isinstance(value, (int, float, str)) or value is None:
        return "" if value is None else value
    return json.dumps(value)


def export_training_run(run) -> tuple[str, list[dict]]:
    # Fetch the full history with keys=None. Passing an explicit key list (or
    # using scan_history) was observed to silently drop/sample rows on this
    # server; we filter to the curated columns locally instead.
    rows = list(run.history(keys=None, pandas=False, samples=10000))
    rows = [{c: row.get(c) for c in COLUMN_ORDER if c in row} for row in rows]

    # W&B sometimes returns identical duplicate history rows; de-dupe by step,
    # keeping the row with the most populated columns.
    by_step: dict[float, dict] = {}
    for row in rows:
        step = row.get("population/step")
        if step is None:
            continue
        existing = by_step.get(step)
        if existing is None:
            by_step[step] = row
            continue
        count_new = sum(v is not None for v in row.values())
        count_old = sum(v is not None for v in existing.values())
        if count_new > count_old:
            by_step[step] = row

    ordered = [by_step[s] for s in sorted(by_step)]
    present = [
        c
        for c in COLUMN_ORDER
        if any(c in r and r[c] is not None for r in ordered)
    ]
    if not present:
        present = list(COLUMN_ORDER)

    path = OUT / f"{run.name}.csv"
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(present)
        for r in ordered:
            writer.writerow([_clean(r.get(c)) for c in present])
    print(f"wrote {path.name}: {len(ordered)} rows")
    return run.name, ordered


def metadata_row(run, history: list[dict]) -> dict:
    cfg = dict(run.config)
    ppo = cfg.get("ppo", {}) or {}
    reward = cfg.get("reward", {}) or {}
    training = cfg.get("training", {}) or {}

    def get(d, key):
        return d.get(key) if isinstance(d, dict) else None

    steps = [
        r.get("population/step")
        for r in history
        if r.get("population/step") is not None
    ]
    return {
        "run": run.name,
        "wandb_run_id": run.id,
        "wandb_run_prefix": cfg.get("wandb_run_prefix"),
        "population_prefix": cfg.get("population_prefix"),
        "historical_pool_size": cfg.get("historical_pool_size"),
        "state": run.state,
        "created_at": str(run.created_at),
        "model_index": cfg.get("model_index"),
        "resumed_from_population_step": cfg.get("resumed_from_population_step"),
        "resumed_from_ppo_updates": cfg.get("resumed_from_ppo_updates"),
        "initial_step": cfg.get("initial_step"),
        "last_step": cfg.get("last_step"),
        "steps_per_round": cfg.get("steps_per_round"),
        "ppo_learning_rate_config": get(ppo, "learning_rate"),
        "ppo_epochs": get(ppo, "epochs"),
        "ppo_kl_target": get(ppo, "kl_target"),
        "ppo_kl_ratio_threshold": get(ppo, "kl_ratio_threshold"),
        "ppo_clip_epsilon": get(ppo, "clip_epsilon"),
        "ppo_entropy_coef": get(ppo, "entropy_coef"),
        "ppo_gae_lambda": get(ppo, "gae_lambda"),
        "ppo_gamma": get(ppo, "gamma"),
        "ppo_minibatch_size": get(ppo, "minibatch_size"),
        "ppo_value_coef": get(ppo, "value_coef"),
        "ppo_public_value_coef": get(ppo, "public_value_coef"),
        "reward_outcome_weight": get(reward, "outcome_weight"),
        "reward_own_hp_weight": get(reward, "own_hp_weight"),
        "reward_enemy_hp_weight": get(reward, "enemy_hp_weight"),
        "reward_speed_weight": get(reward, "speed_weight"),
        "reward_speed_scale": get(reward, "speed_scale"),
        "training_rollout_battles": get(training, "rollout_battles"),
        "training_eval_interval": get(training, "eval_interval"),
        "training_team_seed": get(training, "team_seed"),
        "steps_min": min(steps) if steps else None,
        "steps_max": max(steps) if steps else None,
        "history_rows": len(history),
        "notes": NOTES.get(_run_group(run.name), ""),
    }


def export_eval(app) -> None:
    eval_run = next(
        (r for r in app.runs(PROJECT) if r.name == "eval-run-1000"), None
    )
    if eval_run is None:
        print("eval-run-1000 not found; skipping eval export")
        return

    summary_path = OUT / "eval-run-1000_summary.csv"
    with summary_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["metric", "value"])
        for key in sorted(eval_run.summary.keys()):
            writer.writerow([key, _clean(eval_run.summary[key])])
    print(f"wrote {summary_path.name}")

    if ARTIFACT_TABLE.is_file():
        table = json.loads(ARTIFACT_TABLE.read_text())
        cols = table["columns"]
        details_path = OUT / "eval-run-1000_details.csv"
        with details_path.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(cols)
            for row in table["data"]:
                writer.writerow([_clean(v) for v in row])
        print(f"wrote {details_path.name}: {len(table['data'])} rows")
    else:
        print(f"artifact table not found at {ARTIFACT_TABLE}; skipping details")


def main() -> None:
    app = wandb.Api(timeout=60)
    runs = sorted(app.runs(PROJECT), key=lambda r: r.name)
    training_runs = [
        r
        for r in runs
        if any(
            r.name.startswith(p)
            for p in ("run-1000-", "run-2000-", "run-3000-")
        )
    ]

    meta_rows: list[dict] = []
    for run in training_runs:
        _, history = export_training_run(run)
        meta_rows.append(metadata_row(run, history))

    present_cols: set[str] = set()
    for run in training_runs:
        with (OUT / f"{run.name}.csv").open(newline="") as handle:
            present_cols.update(next(csv.reader(handle)))
    combined_cols = ["run"] + [c for c in COLUMN_ORDER if c in present_cols]

    with (OUT / "combined_training.csv").open("w", newline="") as out_handle:
        writer = csv.writer(out_handle)
        writer.writerow(combined_cols)
        for run in training_runs:
            with (OUT / f"{run.name}.csv").open(newline="") as in_handle:
                reader = csv.DictReader(in_handle)
                for row in reader:
                    writer.writerow(
                        [run.name] + [row.get(c, "") for c in combined_cols[1:]]
                    )
    print("wrote combined_training.csv")

    if meta_rows:
        fieldnames = list(meta_rows[0].keys())
        with (OUT / "run_metadata.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for row in meta_rows:
                writer.writerow({k: _clean(v) for k, v in row.items()})
        print("wrote run_metadata.csv")

    export_eval(app)


if __name__ == "__main__":
    main()
