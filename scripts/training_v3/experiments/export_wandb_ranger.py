"""Export every ranger* W&B run/eval into experiments/.

Run from the repository root with WANDB_BASE_URL and WANDB_API_KEY set:

    python scripts/training_v3/experiments/export_wandb_ranger.py

Runs are routed to experiments/<wandb-group>/ when they belong to a ranger
ablation group (e.g. ranger-overnight, ranger-shaping-v2). Core/legacy ranger
runs (no group) go to experiments/ranger-1k/.

Outputs per experiment directory:
  <run-name>__<run-id>.csv       full per-step history for each training run
  combined_training.csv          V3 training runs concatenated (with run column)
  run_metadata.csv               identity/config/step-range summary per run
  run_configs.json               full W&B config per run id
  eval-<eval-name>_summary.csv   eval run summary (metric,value)
  eval-<eval-name>_details.csv   eval artifact table (per-matchup rows)
  eval-<eval-name>_config.json   eval run config
  legacy/<run-name>__<id>.csv    older ranger-named runs with a different setup
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import tempfile
import urllib.request
from pathlib import Path

import wandb

PROJECT = "ai-cif"
DEFAULT_DIR = "ranger-1k"
BASE = Path(__file__).resolve().parents[3] / "experiments"
OUT = BASE / DEFAULT_DIR


def _clean(value):
    if isinstance(value, float) and math.isnan(value):
        return ""
    if hasattr(value, "items"):
        return json.dumps(dict(value), default=str)
    if isinstance(value, (int, float, str)) or value is None:
        return "" if value is None else value
    return json.dumps(value, default=str)


def _step_of(row: dict) -> float | None:
    if isinstance(row.get("population/step"), (int, float)):
        return float(row["population/step"])
    if isinstance(row.get("iteration/index"), (int, float)):
        return float(row["iteration/index"])
    if isinstance(row.get("_step"), (int, float)):
        return float(row["_step"])
    return None


def _history(api_run) -> list[dict]:
    by_step: dict[float, dict] = {}
    # W&B writes training and evaluation as separate rows at one population
    # step. Merge their non-null fields in logging order (latest value wins).
    for row in api_run.scan_history():
        step = _step_of(row)
        if step is None:
            continue
        existing = by_step.setdefault(step, {})
        for key, value in row.items():
            if value is not None and not (
                isinstance(value, float) and math.isnan(value)
            ):
                existing[key] = value
    return [by_step[step] for step in sorted(by_step)]


def _export_history(api_run, path: Path) -> tuple[list[str], list[dict]]:
    rows = _history(api_run)
    keys: list[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    preferred = ["population/step", "iteration/index", "_step", "_timestamp"]
    ordered = [k for k in preferred if k in keys] + [
        k for k in sorted(keys) if k not in preferred
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(ordered)
        for row in rows:
            writer.writerow([_clean(row.get(key)) for key in ordered])
    print(f"wrote {path}: {len(rows)} rows x {len(ordered)} cols")
    return ordered, rows


def _metadata_row(api_run, rows: list[dict], *, legacy: bool) -> dict:
    cfg = dict(api_run.config)
    ppo = cfg.get("ppo", {}) or {}
    reward = cfg.get("reward", {}) or {}
    training = cfg.get("training", {}) or {}
    steps = [s for r in rows if (s := _step_of(r)) is not None]
    return {
        "run": api_run.name,
        "run_id": api_run.id,
        "state": api_run.state,
        "created_at": str(api_run.created_at),
        "runtime_hours": round(
            float(api_run.summary.get("_runtime", 0.0)) / 3600.0, 3
        ),
        "legacy_non_v3": legacy,
        "wandb_group": api_run.group,
        "population_prefix": cfg.get("population_prefix"),
        "wandb_run_prefix": cfg.get("wandb_run_prefix"),
        "initial_weights": cfg.get("initial_weights"),
        "population_checkpoint_schema": cfg.get(
            "population_checkpoint_schema"
        ),
        "population_size": cfg.get("population_size"),
        "historical_pool_size": cfg.get("historical_pool_size"),
        "initial_step": cfg.get("initial_step"),
        "last_step": cfg.get("last_step"),
        "steps_per_round": cfg.get("steps_per_round"),
        "eval_history_snapshot_limit": cfg.get("eval_history_snapshot_limit"),
        "eval_battles_per_opponent": cfg.get("eval_battles_per_opponent"),
        "ppo_learning_rate": ppo.get("learning_rate"),
        "ppo_epochs": ppo.get("epochs"),
        "ppo_minibatch_size": ppo.get("minibatch_size"),
        "ppo_gae_lambda": ppo.get("gae_lambda"),
        "ppo_gamma": ppo.get("gamma"),
        "ppo_kl_target": ppo.get("kl_target"),
        "ppo_kl_ratio_threshold": ppo.get("kl_ratio_threshold"),
        "reward_outcome_weight": reward.get("outcome_weight"),
        "reward_own_hp_weight": reward.get("own_hp_weight"),
        "reward_enemy_hp_weight": reward.get("enemy_hp_weight"),
        "reward_speed_weight": reward.get("speed_weight"),
        "reward_hp_shaping_weight": reward.get("hp_shaping_weight"),
        "training_rollout_battles": training.get("rollout_battles"),
        "training_eval_interval": training.get("eval_interval"),
        "training_team_seed": training.get("team_seed"),
        "history_rows": len(rows),
        "steps_min": min(steps) if steps else None,
        "steps_max": max(steps) if steps else None,
        "notes": (
            "Legacy Sept 2026 DTPO run that also used the name ranger-1; "
            "kept separate from the V3 exports."
            if legacy
            else ""
        ),
    }


def _download_artifact_table(api_run, out_csv: Path) -> None:
    for artifact in api_run.logged_artifacts():
        for entry in artifact.manifest.entries.values():
            if not entry.path.endswith(".table.json"):
                continue
            connection = artifact._fetch_file_urls(None)
            direct_url = None
            for edge in connection.edges:
                node = edge.node
                if getattr(node, "name", None) == entry.path:
                    direct_url = getattr(node, "direct_url", None)
                    break
            if direct_url is None:
                print(f"no direct URL for artifact file {entry.path}")
                continue
            with tempfile.TemporaryDirectory() as directory:
                target = Path(directory) / "table.json"
                urllib.request.urlretrieve(direct_url, target)
                table = json.loads(target.read_text())
            columns = table.get("columns") or []
            data = table.get("data") or []
            with out_csv.open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(columns)
                for row in data:
                    writer.writerow([_clean(value) for value in row])
            print(
                f"wrote {out_csv}: {len(data)} rows x {len(columns)} cols"
            )
            return
    print(f"no artifact table found for {api_run.name}")


def _target_dir(api_run, base: Path, prefix: str) -> Path:
    group = api_run.group or ""
    # Ablation runs carry a ranger-<experiment> W&B group matching the folder
    # created by run_ranger_ablation.sh; core/legacy runs fall back to 1k.
    if group.startswith(f"{prefix}-"):
        return base / group
    return base / DEFAULT_DIR


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", default="ranger")
    parser.add_argument("--output", type=Path, default=BASE)
    args = parser.parse_args()
    base = args.output
    app = wandb.Api(timeout=120)
    all_runs = list(app.runs(PROJECT))
    by_name: dict[str, list] = {}
    for run in all_runs:
        by_name.setdefault(run.name, []).append(run)

    base.mkdir(parents=True, exist_ok=True)

    # Per-directory accumulators for aggregate files.
    dir_state: dict[Path, dict] = {}

    def state_for(directory: Path) -> dict:
        return dir_state.setdefault(
            directory,
            {
                "metadata": [],
                "configs": {},
                "combined_columns": [],
                "combined_rows": [],
            },
        )

    exported_ids: set[str] = set()
    for name in sorted(by_name):
        if not name.startswith(args.prefix) or name.endswith("-eval"):
            continue
        candidates = [
            run
            for run in by_name.get(name, [])
            if run.config.get("population_checkpoint_schema")
            == "transformer-v3+tensorizer-v4"
        ]
        for api_run in candidates:
            exported_ids.add(api_run.id)
            out = _target_dir(api_run, base, args.prefix)
            out.mkdir(parents=True, exist_ok=True)
            columns, rows = _export_history(
                api_run, out / f"{name}__{api_run.id}.csv"
            )
            state = state_for(out)
            state["metadata"].append(
                _metadata_row(api_run, rows, legacy=False)
            )
            state["configs"][api_run.id] = dict(api_run.config)
            for column in columns:
                if column not in state["combined_columns"]:
                    state["combined_columns"].append(column)
            state["combined_rows"].extend((api_run.name, row) for row in rows)

    for name, runs in sorted(by_name.items()):
        if not name.startswith(args.prefix) or name.endswith("-eval"):
            continue
        for api_run in runs:
            if api_run.id in exported_ids:
                continue
            out = _target_dir(api_run, base, args.prefix)
            legacy_dir = out / "legacy"
            legacy_dir.mkdir(parents=True, exist_ok=True)
            _, rows = _export_history(
                api_run, legacy_dir / f"{name}__{api_run.id}.csv"
            )
            state = state_for(out)
            state["metadata"].append(_metadata_row(api_run, rows, legacy=True))
            state["configs"][api_run.id] = dict(api_run.config)

    for name, runs in sorted(by_name.items()):
        if not name.startswith(args.prefix) or not name.endswith("-eval"):
            continue
        for api_run in runs:
            out = _target_dir(api_run, base, args.prefix)
            out.mkdir(parents=True, exist_ok=True)
            state = state_for(out)
            tag = name if len(runs) == 1 else f"{name}-{api_run.id}"
            summary_path = out / f"eval-{tag}_summary.csv"
            config_path = out / f"eval-{tag}_config.json"
            details_path = out / f"eval-{tag}_details.csv"
            with summary_path.open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["metric", "value"])
                for key in sorted(api_run.summary.keys()):
                    writer.writerow([key, _clean(api_run.summary[key])])
            print(f"wrote {summary_path}")
            config_path.write_text(
                json.dumps(
                    dict(api_run.config),
                    indent=2,
                    sort_keys=True,
                    default=str,
                )
                + "\n"
            )
            print(f"wrote {config_path}")
            _download_artifact_table(api_run, details_path)
            state["configs"][f"eval:{api_run.id}"] = dict(api_run.config)

    for out, state in dir_state.items():
        combined_columns = state["combined_columns"]
        if combined_columns:
            preferred = [
                "population/step",
                "iteration/index",
                "_step",
                "_timestamp",
            ]
            ordered = [k for k in preferred if k in combined_columns] + [
                k for k in sorted(combined_columns) if k not in preferred
            ]
            combined_path = out / "combined_training.csv"
            with combined_path.open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["run", *ordered])
                for run_name, row in state["combined_rows"]:
                    writer.writerow(
                        [run_name, *[_clean(row.get(key)) for key in ordered]]
                    )
            print(
                f"wrote {combined_path}: {len(state['combined_rows'])} rows x "
                f"{len(ordered) + 1} cols"
            )

        metadata_rows = state["metadata"]
        if metadata_rows:
            fieldnames = list(metadata_rows[0].keys())
            metadata_path = out / "run_metadata.csv"
            with metadata_path.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()
                for row in metadata_rows:
                    writer.writerow({k: _clean(v) for k, v in row.items()})
            print(f"wrote {metadata_path}: {len(metadata_rows)} rows")

        configs_path = out / "run_configs.json"
        configs_path.write_text(
            json.dumps(
                state["configs"], indent=2, sort_keys=True, default=str
            )
            + "\n"
        )
        print(f"wrote {configs_path}")

    print(f"Outputs in {base}")


if __name__ == "__main__":
    main()
