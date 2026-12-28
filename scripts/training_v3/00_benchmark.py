"""Stage 00: benchmark a few stage-4 population PPO training iterations.

Run this before the numbered training stages to estimate how long stage-4
population PPO iterations take on the current hardware. Each trial invokes the
real stage-4 adapter with a tiny bounded workload and records the per-iteration
timings printed by the trainer. A deterministic random search samples
parameters by default; --refine-from samples around the best rows of a
previous trials.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import random
import re
import shlex
import shutil
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

STAGE4_SCRIPT = ROOT / "scripts" / "training_v3" / "04_train_population.py"
DEFAULT_INITIAL_WEIGHTS = Path("checkpoints/critic-warmup-v3/critic.pt")
INITIAL_STEP = 1000
POPULATION_SIZE = 2
BENCHMARK_EVAL_INTERVAL = 1_000_000_000
BENCHMARK_TEAM_SEED = 42

ITERATION_RE = re.compile(
    r"model=(?P<member>\d+)\s+"
    r"population_step=(?P<step>\d+)\s+"
    r"ppo_updates=(?P<updates>\d+)\s+"
    r"round_opponents=(?P<round>\d+)\s+"
    r"time=(?P<step_seconds>[\d.]+)s\s+"
    r"\(rollout=(?P<rollout_seconds>[\d.]+)s,\s+"
    r"ppo=(?P<ppo_seconds>[\d.]+)s,\s+"
    r"overhead=(?P<overhead_seconds>-?[\d.]+)s\)"
)

STATS_PREFIX = "population_stats "

# Per-iteration GPU inference stats printed by the trainer after each update.
GPU_STAT_FIELDS = (
    "gpu_requests",
    "gpu_batches",
    "gpu_mean_batch_size",
    "gpu_max_batch_size",
    "gpu_seconds",
    "gpu_batch_wait_seconds",
    "gpu_gather_seconds",
    "gpu_dispatch_seconds",
    "gpu_training_requests",
    "gpu_training_batches",
    "gpu_training_mean_batch_size",
    "gpu_current_requests",
    "gpu_current_batches",
    "gpu_current_mean_batch_size",
    "gpu_historical_requests",
    "gpu_historical_batches",
    "gpu_historical_mean_batch_size",
)
GPU_MEDIAN_FIELDS = tuple(f"median_{field}" for field in GPU_STAT_FIELDS)

# Diamond-era config that reached ~30 battles/s: 25 workers x 10 lanes = 250
# concurrent slots, gpu_batch_size 32, gpu_batch_wait_ms 0.5, rollout_battles
# 1000, epochs 6, minibatch 256. The stage-4 defaults after the runtime sweep
# are 20 workers x 7 lanes = 140 slots, gpu_batch_size 96, wait 1.0 ms,
# rollout_battles 512; that measured ~13% more rollout throughput than the
# previous 16 x 3 defaults. The bounds below deliberately straddle both so a
# sweep can tell whether either end is leaving throughput on the table.
DEFAULT_SEARCH_SPACE: dict[str, dict[str, Any]] = {
    "running.workers": {"type": "int", "min": 10, "max": 25},
    "running.threads": {"type": "int", "min": 1, "max": 3},
    "running.battle_lanes": {"type": "int", "min": 3, "max": 12},
    "running.gpu_batch_size": {
        "type": "int",
        "min": 32,
        "max": 256,
        "step": 16,
    },
    "running.gpu_batch_wait_ms": {"type": "float", "min": 0.25, "max": 4.5},
    "training.rollout_battles": {
        "type": "int",
        "min": 96,
        "max": 1024,
        "step": 32,
    },
    "ppo.epochs": {"type": "int", "min": 1, "max": 6},
    "ppo.minibatch_size": {"type": "int", "min": 128, "max": 384, "step": 32},
}

SECTION_DEFAULTS: dict[str, dict[str, Any]] = {
    "running": {
        "workers": 20,
        "threads": 2,
        "battle_lanes": 7,
        "gpu_batch_size": 96,
        "gpu_batch_wait_ms": 1.0,
    },
    "training": {"rollout_battles": 512},
    "ppo": {"epochs": 4, "minibatch_size": 352},
}

# Parameters that would break the bounded benchmark or per-trial isolation.
RESERVED_KEYS = {
    "running.checkpoint_dir",
    "running.eval_battle_lanes",
    "running.format",
    "running.url",
    "training.eval_interval",
    "training.team_seed",
}

OBJECTIVES: dict[str, bool] = {
    # objective name -> higher is better
    "battles_per_second": True,
    "rollout_battles_per_second": True,
    "median_step_seconds": False,
}

ROW_FIELDS = [
    "status",
    "returncode",
    "wall_seconds",
    "iteration_count",
    "steady_iteration_count",
    "median_step_seconds",
    "mean_step_seconds",
    "median_rollout_seconds",
    "mean_rollout_seconds",
    "median_ppo_seconds",
    "mean_ppo_seconds",
    "median_overhead_seconds",
    "mean_overhead_seconds",
    "battles_per_second",
    "rollout_battles_per_second",
    *GPU_MEDIAN_FIELDS,
    "error",
]


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def positive_float(value: str) -> float:
    parsed = float(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def root_path(value: Path) -> Path:
    return (
        (ROOT / value).resolve() if not value.is_absolute() else value.resolve()
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark a few stage-4 population PPO iterations on this "
            "machine and optionally search or refine training parameters. "
            "Each trial runs the real stage-4 adapter with population size 2, "
            "bounded updates and a minimal evaluation."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help=(
            "Directory for trials.csv, logs, search_space.json and "
            "summary.txt (default: benchmarks/bench_<timestamp> under the "
            "repository root)"
        ),
    )
    parser.add_argument(
        "--trials",
        type=positive_int,
        default=20,
        help="Number of configurations to benchmark",
    )
    parser.add_argument(
        "--iterations",
        type=positive_int,
        default=2,
        help=(
            "PPO updates per population member per trial (population size is "
            "fixed at 2; default: 2)"
        ),
    )
    parser.add_argument(
        "--initial-weights",
        type=Path,
        help=(
            "Optional compatible V2 checkpoint. Default: "
            f"{DEFAULT_INITIAL_WEIGHTS} if present; otherwise a random "
            "checkpoint is created in the output directory"
        ),
    )
    parser.add_argument(
        "--search-space",
        type=Path,
        help=(
            "JSON file describing the parameter search space. "
            "Defaults to a broad built-in space over running/training/ppo keys"
        ),
    )
    parser.add_argument(
        "--fixed",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help=(
            "Pin a parameter, e.g. --fixed running.workers=8 or "
            "--fixed ppo.epochs=4. May be repeated"
        ),
    )
    parser.add_argument(
        "--refine-from",
        type=Path,
        help=(
            "trials.csv from a previous run. Samples around that run's best "
            "successful rows instead of sampling the whole search space"
        ),
    )
    parser.add_argument(
        "--refine-top",
        type=positive_int,
        default=5,
        help="Number of best rows used as refinement parents",
    )
    parser.add_argument(
        "--refine-jitter",
        type=positive_float,
        default=0.3,
        help="Relative jitter around parent numeric values (default: 0.3)",
    )
    parser.add_argument(
        "--configs-file",
        type=Path,
        help=(
            "JSON file containing a list of explicit configuration objects "
            "to run instead of sampling or refining"
        ),
    )
    parser.add_argument(
        "--repeats",
        type=positive_int,
        default=1,
        help=(
            "Repeat each explicit configuration this many times (with "
            "--configs-file; default: 1)"
        ),
    )
    parser.add_argument(
        "--objective",
        choices=sorted(OBJECTIVES),
        default="battles_per_second",
        help="Metric used to rank rows (default: battles_per_second)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--trial-timeout",
        type=positive_float,
        default=1800.0,
        help="Seconds allowed per trial before it is killed",
    )
    parser.add_argument(
        "--backend",
        choices=("local", "websocket"),
        default="local",
        help="Battle backend (default: local)",
    )
    parser.add_argument(
        "--url", help="Showdown websocket URL (requires --backend websocket)"
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Append to an existing --output-dir/trials.csv and skip trial "
            "indices already present"
        ),
    )
    parser.add_argument(
        "--keep-checkpoints",
        action="store_true",
        help="Keep per-trial model checkpoints after parsing (default: remove)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print sampled configurations without running any trial",
    )
    args = parser.parse_args()
    if args.url is not None and args.backend != "websocket":
        parser.error("--url requires --backend websocket")
    if args.configs_file is not None and args.refine_from is not None:
        parser.error("--configs-file cannot be combined with --refine-from")
    return args


def _section_type_maps() -> dict[str, dict[str, type]]:
    from scripts.utils.config import (
        PPO_TYPES,
        REWARD_TYPES,
        RUNNING_TYPES,
        TRAINING_TYPES,
    )

    return {
        "running": RUNNING_TYPES,
        "training": TRAINING_TYPES,
        "ppo": {**PPO_TYPES, "public_value_coef": float},
        "reward": REWARD_TYPES,
    }


def _validate_param_key(
    key: str, type_maps: dict[str, dict[str, type]]
) -> None:
    if "." not in key:
        raise ValueError(f"Parameter must be section.key: {key!r}")
    section, name = key.split(".", 1)
    if section not in type_maps:
        raise ValueError(
            f"Unknown parameter section {section!r} in {key!r}; use running, "
            "training, ppo or reward"
        )
    if key in RESERVED_KEYS:
        raise ValueError(f"Parameter {key!r} is reserved by the benchmark")
    if name not in type_maps[section]:
        raise ValueError(f"Unknown {section} parameter: {key!r}")


def _load_search_space(path: Path | None) -> dict[str, dict[str, Any]]:
    if path is None:
        return json.loads(json.dumps(DEFAULT_SEARCH_SPACE))
    candidate = root_path(path)
    try:
        data = json.loads(candidate.read_text(encoding="utf-8"))
    except OSError as exc:
        raise SystemExit(f"Cannot read search space {path}: {exc}")
    except json.JSONDecodeError as exc:
        raise SystemExit(f"Invalid JSON in search space {path}: {exc}")
    if not isinstance(data, dict) or not data:
        raise SystemExit("Search space must be a non-empty JSON object")
    type_maps = _section_type_maps()
    for key, spec in data.items():
        try:
            _validate_param_key(key, type_maps)
        except ValueError as exc:
            raise SystemExit(str(exc))
        if not isinstance(spec, dict):
            raise SystemExit(f"Search space entry {key!r} must be an object")
        if "choices" in spec:
            choices = spec["choices"]
            if not isinstance(choices, list) or not choices:
                raise SystemExit(f"{key!r} choices must be a non-empty list")
            continue
        if "min" not in spec or "max" not in spec:
            raise SystemExit(
                f"Search space entry {key!r} needs min/max or choices"
            )
        kind = spec.get("type", "int")
        if kind not in ("int", "float"):
            raise SystemExit(
                f"Search space entry {key!r} has unknown type {kind!r}"
            )
        if spec["min"] > spec["max"]:
            raise SystemExit(f"Search space entry {key!r} has min > max")
        step = spec.get("step")
        if step is not None and step <= 0:
            raise SystemExit(f"Search space entry {key!r} has nonpositive step")
    return data


def _parse_cli_value(raw: str, spec: dict[str, Any] | None, key: str) -> Any:
    if spec is not None and "choices" in spec:
        for choice in spec["choices"]:
            if str(choice) == raw:
                return choice
        raise SystemExit(f"Value {raw!r} is not a choice for {key!r}")
    if spec is not None:
        kind = spec.get("type", "int")
        try:
            return int(raw) if kind == "int" else float(raw)
        except ValueError:
            raise SystemExit(f"Invalid {kind} value for {key!r}: {raw!r}")
    for parser in (int, float):
        try:
            return parser(raw)
        except ValueError:
            continue
    return raw


def _parse_fixed(
    values: list[str], space: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    type_maps = _section_type_maps()
    fixed: dict[str, Any] = {}
    for item in values:
        if "=" not in item:
            raise SystemExit(f"--fixed expects KEY=VALUE, got {item!r}")
        key, raw = item.split("=", 1)
        try:
            _validate_param_key(key, type_maps)
        except ValueError as exc:
            raise SystemExit(str(exc))
        fixed[key] = _parse_cli_value(raw, space.get(key), key)
    return fixed


def _param_keys(
    space: dict[str, dict[str, Any]], fixed: dict[str, Any]
) -> list[str]:
    keys = list(space)
    keys.extend(key for key in fixed if key not in space)
    return keys


def _int_choices(spec: dict[str, Any]) -> list[int]:
    low = int(spec["min"])
    high = int(spec["max"])
    step = int(spec.get("step", 1))
    values = list(range(low, high + 1, step))
    if not values:
        raise ValueError(f"Empty integer choices for {spec!r}")
    return values


def _sample_spec(spec: dict[str, Any], rng: random.Random) -> Any:
    if "choices" in spec:
        return rng.choice(spec["choices"])
    kind = spec.get("type", "int")
    if kind == "int":
        return rng.choice(_int_choices(spec))
    low = float(spec["min"])
    high = float(spec["max"])
    value = rng.uniform(low, high)
    step = spec.get("step")
    if step:
        step = float(step)
        value = low + round((value - low) / step) * step
        value = min(high, max(low, value))
    return round(value, 6)


def _jitter_spec(
    spec: dict[str, Any], current: float, jitter: float, rng: random.Random
) -> Any:
    if "choices" in spec:
        return rng.choice(spec["choices"])
    kind = spec.get("type", "int")
    if kind == "int":
        low = int(spec["min"])
        high = int(spec["max"])
        current_int = round(current)
        span = max(1, round(abs(current_int) * jitter))
        lo = max(low, current_int - span)
        hi = min(high, current_int + span)
        if "step" in spec:
            aligned = [v for v in _int_choices(spec) if lo <= v <= hi]
            if not aligned:
                all_values = _int_choices(spec)
                target = min(max(current_int, low), high)
                aligned = [min(all_values, key=lambda v: abs(v - target))]
            return rng.choice(aligned)
        return rng.randint(lo, hi)
    low_f = float(spec["min"])
    high_f = float(spec["max"])
    current_f = float(current)
    span_f = abs(current_f) * jitter
    if span_f <= 0.0:
        span_f = (high_f - low_f) * jitter * 0.1
    lo_f = max(low_f, current_f - span_f)
    hi_f = min(high_f, current_f + span_f)
    if lo_f > hi_f:
        lo_f = hi_f = min(max(current_f, low_f), high_f)
    value = rng.uniform(lo_f, hi_f)
    step = spec.get("step")
    if step:
        step_f = float(step)
        value = low_f + round((value - low_f) / step_f) * step_f
        value = min(high_f, max(low_f, value))
    return round(value, 6)


def _sample_config(
    space: dict[str, dict[str, Any]], fixed: dict[str, Any], rng: random.Random
) -> dict[str, Any]:
    config = dict(fixed)
    for key, spec in space.items():
        if key in config:
            continue
        config[key] = _sample_spec(spec, rng)
    return config


def _config_key(config: dict[str, Any], param_keys: list[str]) -> str:
    return json.dumps(
        [config.get(key) for key in param_keys], sort_keys=True, default=str
    )


def _load_refine_parents(
    path: Path, objective: str, top_n: int
) -> list[dict[str, str]]:
    candidate = root_path(path)
    try:
        handle = candidate.open(newline="", encoding="utf-8")
    except OSError as exc:
        raise SystemExit(f"Cannot read refine source {path}: {exc}")
    with handle:
        reader = csv.DictReader(handle)
        if objective not in (reader.fieldnames or []):
            raise SystemExit(
                f"Refine source {path} has no {objective!r} column"
            )
        scored: list[tuple[float, dict[str, str]]] = []
        for row in reader:
            if row.get("status") != "success":
                continue
            try:
                score = float(row.get(objective, ""))
            except TypeError, ValueError:
                continue
            if not math.isfinite(score):
                continue
            scored.append((score, row))
    if not scored:
        raise SystemExit(f"Refine source {path} has no successful rows")
    scored.sort(key=lambda item: item[0], reverse=OBJECTIVES[objective])
    return [row for _, row in scored[:top_n]]


def _default_for_key(key: str) -> Any:
    section, name = key.split(".", 1)
    defaults = SECTION_DEFAULTS.get(section, {})
    if name in defaults:
        return defaults[name]
    raise SystemExit(f"Configuration is missing {key!r} and it has no default")


def _load_explicit_configs(
    path: Path, fixed: dict[str, Any], param_keys: list[str]
) -> list[dict[str, Any]]:
    candidate = root_path(path)
    try:
        data = json.loads(candidate.read_text(encoding="utf-8"))
    except OSError as exc:
        raise SystemExit(f"Cannot read configs file {path}: {exc}")
    except json.JSONDecodeError as exc:
        raise SystemExit(f"Invalid JSON in configs file {path}: {exc}")
    if not isinstance(data, list) or not data:
        raise SystemExit("Configs file must be a non-empty JSON list")
    type_maps = _section_type_maps()
    allowed_keys = set(param_keys)
    configs: list[dict[str, Any]] = []
    for index, item in enumerate(data, start=1):
        if not isinstance(item, dict):
            raise SystemExit(f"Configuration {index} must be a JSON object")
        for key in item:
            try:
                _validate_param_key(key, type_maps)
            except ValueError as exc:
                raise SystemExit(f"Configuration {index}: {exc}")
            if key not in allowed_keys:
                raise SystemExit(
                    f"Configuration {index} has key {key!r} not present in "
                    "the search space or --fixed"
                )
        config: dict[str, Any] = {}
        for key in param_keys:
            if key in fixed:
                config[key] = fixed[key]
            elif key in item:
                config[key] = item[key]
            else:
                config[key] = _default_for_key(key)
        configs.append(config)
    return configs


def _enforce_rollout_concurrency(
    config: dict[str, Any],
    space: dict[str, dict[str, Any]],
    fixed: dict[str, Any],
) -> None:
    """Keep a sampled rollout at least as large as the concurrent slots.

    One update runs ``training.rollout_battles`` battles across
    ``running.workers * running.battle_lanes`` slots. If the rollout is
    smaller than the slot count, the extra slots sit idle and the measured
    battles/s under-reports that configuration; the sweep would then reject
    high-concurrency settings for the wrong reason. Pinned values are left
    alone.
    """
    if "training.rollout_battles" in fixed:
        return
    spec = space.get("training.rollout_battles")
    workers = config.get("running.workers")
    lanes = config.get("running.battle_lanes")
    rollout = config.get("training.rollout_battles")
    if spec is None or workers is None or lanes is None or rollout is None:
        return
    required = int(workers) * int(lanes)
    step = spec.get("step")
    if step:
        required = math.ceil(required / int(step)) * int(step)
    high = spec.get("max")
    if high is not None:
        required = min(required, int(high))
    if int(rollout) < required:
        config["training.rollout_battles"] = int(required)


def _generate_configs(
    args: argparse.Namespace,
    space: dict[str, dict[str, Any]],
    fixed: dict[str, Any],
    param_keys: list[str],
) -> list[dict[str, Any]]:
    configs_file = getattr(args, "configs_file", None)
    if configs_file is not None:
        configs = _load_explicit_configs(configs_file, fixed, param_keys)
        repeats = getattr(args, "repeats", 1)
        return [dict(config) for config in configs for _ in range(repeats)]
    rng = random.Random(args.seed)
    parents: list[dict[str, str]] | None = None
    if args.refine_from is not None:
        parents = _load_refine_parents(
            args.refine_from, args.objective, args.refine_top
        )
    configs: list[dict[str, Any]] = []
    seen: set[str] = set()
    attempts = 0
    max_attempts = max(100, args.trials * 100)
    while len(configs) < args.trials and attempts < max_attempts:
        attempts += 1
        if parents is None:
            config = _sample_config(space, fixed, rng)
        else:
            parent = rng.choice(parents)
            config = dict(fixed)
            for key, spec in space.items():
                if key in config:
                    continue
                raw = parent.get(key)
                if raw is None or raw == "":
                    config[key] = _sample_spec(spec, rng)
                    continue
                try:
                    current = float(raw)
                except TypeError, ValueError:
                    config[key] = _sample_spec(spec, rng)
                    continue
                config[key] = _jitter_spec(
                    spec, current, args.refine_jitter, rng
                )
        _enforce_rollout_concurrency(config, space, fixed)
        key = _config_key(config, param_keys)
        if key in seen:
            continue
        seen.add(key)
        configs.append(config)
    if len(configs) < args.trials:
        raise SystemExit(
            f"Could only generate {len(configs)} distinct configurations out "
            f"of {args.trials}; relax --fixed or widen the search space"
        )
    return configs


def _format_value(value: Any) -> str:
    return str(value)


def _build_stage4_command(
    config: dict[str, Any],
    *,
    prefix: str,
    checkpoint_dir: Path,
    initial_weights: Path,
    iterations: int,
    backend: str,
    url: str | None,
) -> list[str]:
    type_maps = _section_type_maps()
    for key in config:
        _validate_param_key(key, type_maps)
    sections: dict[str, dict[str, Any]] = {
        name: dict(defaults) for name, defaults in SECTION_DEFAULTS.items()
    }
    sections.setdefault("reward", {})
    for key, value in config.items():
        section, name = key.split(".", 1)
        sections.setdefault(section, {})[name] = value
    sections["running"]["eval_battle_lanes"] = 1
    sections["running"]["checkpoint_dir"] = str(checkpoint_dir)
    if url is not None:
        sections["running"]["url"] = url
    sections["training"]["eval_interval"] = BENCHMARK_EVAL_INTERVAL
    sections["training"]["team_seed"] = BENCHMARK_TEAM_SEED

    command = [
        sys.executable,
        str(STAGE4_SCRIPT),
        "--population-prefix",
        prefix,
        "--initial-weights",
        str(initial_weights),
        "--population-size",
        str(POPULATION_SIZE),
        "--steps-per-round",
        str(iterations),
        "--last-step",
        str(INITIAL_STEP + iterations),
        "--historical-pool-size",
        "1",
        "--max-recovery-blocks",
        "0",
        "--eval-history-limit",
        "0",
        "--eval-battles-per-opponent",
        "1",
        "--no-wandb",
        "--backend",
        backend,
    ]
    for section in ("training", "ppo", "running", "reward"):
        values = sections.get(section)
        if not values:
            continue
        command.append(f"--set-{section}")
        for key in sorted(values):
            command.append(f"{key}={_format_value(values[key])}")
    return command


def _create_random_checkpoint(path: Path) -> None:
    try:
        import torch

        from ai_cif.vectorization.tensorizer import BattleTensorizer
        from scripts.train_population import MODEL_CONFIG
        from scripts.utils.model import create_model, save_checkpoint
    except ImportError as exc:  # pragma: no cover - environment failure
        raise SystemExit(f"Cannot create a random benchmark checkpoint: {exc}")
    from dataclasses import replace

    tensorizer = BattleTensorizer(max_history=32, vocab_gen=4, schema_version=4)
    model_config = replace(MODEL_CONFIG, transformer_version=3)
    model = create_model(
        torch.device("cpu"),
        model_config,
        "transfomer",
        tensorizer=tensorizer,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=7.5e-5)
    save_checkpoint(
        path=path,
        model=model,
        optimizer=optimizer,
        iteration=0,
        tensorizer=tensorizer,
    )


def _preflight_local_engine() -> None:
    try:
        from showdown_sdk.local_simulator.runner import NODE_DIRECTORY
    except ImportError as exc:  # pragma: no cover - environment failure
        raise SystemExit(
            "The local battle backend requires showdown_sdk.local_simulator. "
            "Sync the environment with the matching extra (for example "
            f"`uv sync --extra rocm`). Import error: {exc}"
        )
    if shutil.which("node") is None:
        raise SystemExit(
            "The local battle backend requires Node.js 22.18+ and npm on "
            "PATH. Install Node.js, then install the SDK engine."
        )
    node_dir = Path(NODE_DIRECTORY)
    if not (node_dir / "node_modules" / "pokemon-showdown").is_dir():
        raise SystemExit(
            "The local SDK engine is not installed. From the repository root "
            "run:\n"
            f"  npm --prefix {shlex.quote(str(node_dir))} ci --omit=optional"
        )


def _preflight(args: argparse.Namespace, output_dir: Path) -> tuple[Path, bool]:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - environment failure
        raise SystemExit(f"PyTorch is not importable: {exc}")
    if not torch.cuda.is_available():
        raise SystemExit(
            "Stage 4 requires a CUDA/ROCm PyTorch device, but "
            "torch.cuda.is_available() is False. Run this benchmark on the "
            "training machine with the ROCm/CUDA build."
        )
    if args.backend == "local":
        _preflight_local_engine()
    if args.initial_weights is not None:
        path = root_path(args.initial_weights)
        if not path.is_file():
            raise SystemExit(
                f"Initial weights checkpoint does not exist: "
                f"{args.initial_weights}"
            )
        return path, False
    candidate = root_path(DEFAULT_INITIAL_WEIGHTS)
    if candidate.is_file():
        return candidate, False
    random_path = output_dir / "initial_weights_random.pt"
    if not random_path.is_file():
        print(
            "No stage-2/3 checkpoint found at "
            f"{DEFAULT_INITIAL_WEIGHTS}; creating a random V2 checkpoint at "
            f"{random_path} for timing only."
        )
        _create_random_checkpoint(random_path)
    return random_path, True


def _collect_run_info(
    args: argparse.Namespace, initial_weights: Path, random_initial: bool
) -> dict[str, Any]:
    import torch

    info: dict[str, Any] = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "torch": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "torch_hip_version": getattr(torch.version, "hip", None),
        "cuda_available": torch.cuda.is_available(),
        "device_name": None,
        "initial_weights": str(initial_weights),
        "random_initial_weights": random_initial,
        "population_size": POPULATION_SIZE,
        "iterations_per_member": args.iterations,
        "objective": args.objective,
        "seed": args.seed,
        "backend": args.backend,
        "trials": args.trials,
        "argv": sys.argv,
    }
    if torch.cuda.is_available():
        info["device_name"] = torch.cuda.get_device_name(0)
    return info


def _terminate_process_group(process: subprocess.Popen) -> None:
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError, PermissionError:
        pass
    try:
        process.wait(timeout=10)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError, PermissionError:
        pass
    process.wait()


def _run_trial(
    command: list[str], log_path: Path, timeout: float
) -> tuple[int | None, float, bool]:
    start = time.perf_counter()
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    with log_path.open("w", encoding="utf-8") as log:
        log.write("$ " + " ".join(shlex.quote(part) for part in command))
        log.write("\n")
        log.flush()
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
        timed_out = False
        try:
            returncode = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            _terminate_process_group(process)
            returncode = process.returncode
        except KeyboardInterrupt:
            _terminate_process_group(process)
            raise
    return returncode, time.perf_counter() - start, timed_out


GPU_OVERALL_FIELDS = {
    "requests": "gpu_requests",
    "batches": "gpu_batches",
    "mean_batch_size": "gpu_mean_batch_size",
    "max_batch_size": "gpu_max_batch_size",
    "seconds": "gpu_seconds",
    "batch_wait_seconds": "gpu_batch_wait_seconds",
    "gather_seconds": "gpu_gather_seconds",
    "dispatch_seconds": "gpu_dispatch_seconds",
}


def _parse_stats_lines(text: str) -> dict[tuple[int, int], dict[str, float]]:
    by_key: dict[tuple[int, int], dict[str, float]] = {}

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped.startswith(STATS_PREFIX):
            continue
        try:
            payload = json.loads(stripped[len(STATS_PREFIX) :])
        except json.JSONDecodeError:
            continue
        if not isinstance(payload, dict):
            continue
        try:
            key = (int(payload["model"]), int(payload["population_step"]))
        except (KeyError, TypeError, ValueError):
            continue
        gpu = payload.get("gpu_inference")
        if not isinstance(gpu, dict):
            continue

        flat: dict[str, float] = {}
        for source, field in GPU_OVERALL_FIELDS.items():
            value = gpu.get(source)
            if isinstance(value, (int, float)):
                flat[field] = float(value)

        by_class = gpu.get("by_model_class")
        if isinstance(by_class, dict):
            for model_class in ("training", "current", "historical"):
                class_stats = by_class.get(model_class)
                if not isinstance(class_stats, dict):
                    continue
                for source in ("requests", "batches", "mean_batch_size"):
                    value = class_stats.get(source)
                    if isinstance(value, (int, float)):
                        flat[f"gpu_{model_class}_{source}"] = float(value)

        by_key[key] = flat

    return by_key


def _parse_iterations(text: str) -> list[dict[str, float | int]]:
    stats_by_key = _parse_stats_lines(text)
    iterations: list[dict[str, float | int]] = []
    for match in ITERATION_RE.finditer(text):
        member = int(match.group("member"))
        step = int(match.group("step"))
        iterations.append(
            {
                "member": member,
                "step": step,
                "updates": int(match.group("updates")),
                "round": int(match.group("round")),
                "step_seconds": float(match.group("step_seconds")),
                "rollout_seconds": float(match.group("rollout_seconds")),
                "ppo_seconds": float(match.group("ppo_seconds")),
                "overhead_seconds": float(match.group("overhead_seconds")),
                **stats_by_key.get((member, step), {}),
            }
        )
    return iterations


def _steady_iterations(
    iterations: list[dict[str, float | int]],
) -> list[dict[str, float | int]]:
    """Drop the first measured update per member when later updates exist.

    The first update after each member's worker-pool creation includes lazy
    engine/JIT warm-up; later updates better represent steady-state cost.
    """
    by_member: dict[int, list[dict[str, float | int]]] = {}
    for item in iterations:
        member = int(item["member"])
        by_member.setdefault(member, []).append(item)
    steady: list[dict[str, float | int]] = []
    for items in by_member.values():
        if len(items) > 1:
            first = min(items, key=lambda item: int(item["step"]))
            steady.extend(item for item in items if item is not first)
        else:
            steady.extend(items)
    return steady or iterations


def _metrics(
    iterations: list[dict[str, float | int]],
    steady: list[dict[str, float | int]],
    rollout_battles: int,
) -> dict[str, Any]:
    if not steady:
        return {
            "iteration_count": 0,
            "steady_iteration_count": 0,
            "median_step_seconds": "",
            "mean_step_seconds": "",
            "median_rollout_seconds": "",
            "mean_rollout_seconds": "",
            "median_ppo_seconds": "",
            "mean_ppo_seconds": "",
            "median_overhead_seconds": "",
            "mean_overhead_seconds": "",
            "battles_per_second": "",
            "rollout_battles_per_second": "",
            **{field: "" for field in GPU_MEDIAN_FIELDS},
        }

    def aggregate(field: str) -> tuple[float, float]:
        values = [float(item[field]) for item in steady]
        return statistics.median(values), statistics.fmean(values)

    med_step, mean_step = aggregate("step_seconds")
    med_rollout, mean_rollout = aggregate("rollout_seconds")
    med_ppo, mean_ppo = aggregate("ppo_seconds")
    med_overhead, mean_overhead = aggregate("overhead_seconds")
    battles_per_second = (
        round(rollout_battles / med_step, 4) if med_step > 0 else ""
    )
    rollout_bps = (
        round(rollout_battles / med_rollout, 4) if med_rollout > 0 else ""
    )
    metrics: dict[str, Any] = {
        "iteration_count": len(iterations),
        "steady_iteration_count": len(steady),
        "median_step_seconds": round(med_step, 4),
        "mean_step_seconds": round(mean_step, 4),
        "median_rollout_seconds": round(med_rollout, 4),
        "mean_rollout_seconds": round(mean_rollout, 4),
        "median_ppo_seconds": round(med_ppo, 4),
        "mean_ppo_seconds": round(mean_ppo, 4),
        "median_overhead_seconds": round(med_overhead, 4),
        "mean_overhead_seconds": round(mean_overhead, 4),
        "battles_per_second": battles_per_second,
        "rollout_battles_per_second": rollout_bps,
    }
    for field in GPU_STAT_FIELDS:
        values = [
            float(item[field]) for item in steady if field in item
        ]
        metrics[f"median_{field}"] = (
            round(statistics.median(values), 4) if values else ""
        )
    return metrics


def _tail(path: Path, limit: int = 8) -> str:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return " | ".join(lines[-limit:])[-1000:]


def _write_summary(
    output_dir: Path,
    rows: list[dict[str, Any]],
    objective: str,
    param_keys: list[str],
) -> None:
    higher = OBJECTIVES[objective]
    scored: list[tuple[float, dict[str, Any]]] = []
    for row in rows:
        if row.get("status") != "success":
            continue
        raw = row.get(objective)
        try:
            score = float(raw)  # type: ignore[arg-type]
        except TypeError, ValueError:
            continue
        if not math.isfinite(score):
            continue
        scored.append((score, row))
    scored.sort(key=lambda item: item[0], reverse=higher)
    lines = [
        f"objective={objective} ({'higher' if higher else 'lower'} is better)",
        f"trials={len(rows)} successful={len(scored)}",
    ]
    print()
    print(f"Top trials by {objective}:")
    for rank, (_, row) in enumerate(scored[:10], start=1):
        params = " ".join(f"{key}={row.get(key)}" for key in param_keys)
        line = (
            f"{rank}. trial={row.get('trial')} {objective}={row.get(objective)} "
            f"median_step_seconds={row.get('median_step_seconds')} "
            f"battles_per_second={row.get('battles_per_second')} {params}"
        )
        lines.append(line)
        print(line)
    if not scored:
        print("(no successful trials)")
    (output_dir / "summary.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main() -> None:
    args = parse_args()
    space = _load_search_space(args.search_space)
    fixed = _parse_fixed(args.fixed, space)
    param_keys = _param_keys(space, fixed)
    configs = _generate_configs(args, space, fixed, param_keys)
    if args.dry_run:
        for index, config in enumerate(configs, start=1):
            print(
                f"trial {index}: "
                + json.dumps(config, sort_keys=True, default=str)
            )
        return

    if args.output_dir is None:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        output_dir = ROOT / "benchmarks" / f"bench_{stamp}"
    else:
        output_dir = root_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = output_dir / "logs"
    logs_dir.mkdir(exist_ok=True)
    work_dir = output_dir / "work"
    work_dir.mkdir(exist_ok=True)
    trials_csv = output_dir / "trials.csv"

    if trials_csv.exists() and not args.resume:
        raise SystemExit(
            f"{trials_csv} already exists; pass --resume to continue or "
            "choose another --output-dir"
        )

    initial_weights, random_initial = _preflight(args, output_dir)
    (output_dir / "search_space.json").write_text(
        json.dumps(space, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output_dir / "run_info.json").write_text(
        json.dumps(
            _collect_run_info(args, initial_weights, random_initial),
            indent=2,
            default=str,
        )
        + "\n",
        encoding="utf-8",
    )

    fieldnames = ["trial", *param_keys, *ROW_FIELDS]
    existing_rows: list[dict[str, Any]] = []
    completed_trials: set[int] = set()
    if args.resume and trials_csv.exists():
        with trials_csv.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames != fieldnames:
                raise SystemExit(
                    f"Existing {trials_csv} has different columns; use a "
                    "new --output-dir"
                )
            for row in reader:
                existing_rows.append(row)
                try:
                    completed_trials.add(int(row["trial"]))
                except TypeError, ValueError:
                    pass
        print(
            f"Resuming {trials_csv}: {len(completed_trials)} completed trials"
        )

    write_mode = "a" if existing_rows else "w"
    all_rows = list(existing_rows)
    with trials_csv.open(write_mode, newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if write_mode == "w":
            writer.writeheader()
            handle.flush()
        for index, config in enumerate(configs, start=1):
            if index in completed_trials:
                continue
            print(f"[trial {index}/{len(configs)}] {config}")
            trial_dir = work_dir / f"trial_{index:04d}"
            if trial_dir.exists():
                shutil.rmtree(trial_dir)
            checkpoint_dir = trial_dir / "checkpoints"
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            log_path = logs_dir / f"trial_{index:04d}.log"
            prefix = f"bench-{index:04d}"
            command = _build_stage4_command(
                config,
                prefix=prefix,
                checkpoint_dir=checkpoint_dir,
                initial_weights=initial_weights,
                iterations=args.iterations,
                backend=args.backend,
                url=args.url,
            )
            returncode, wall_seconds, timed_out = _run_trial(
                command, log_path, args.trial_timeout
            )
            try:
                log_text = log_path.read_text(
                    encoding="utf-8", errors="replace"
                )
            except OSError:
                log_text = ""
            iterations = _parse_iterations(log_text)
            steady = _steady_iterations(iterations)
            rollout_battles = int(
                config.get(
                    "training.rollout_battles",
                    SECTION_DEFAULTS["training"]["rollout_battles"],
                )
            )
            expected = POPULATION_SIZE * args.iterations
            if timed_out:
                status = "timeout"
            elif returncode != 0:
                status = "failed"
            elif len(iterations) < expected:
                status = "incomplete"
            else:
                status = "success"
            row: dict[str, Any] = {"trial": index, **config}
            row["status"] = status
            row["returncode"] = "" if returncode is None else returncode
            row["wall_seconds"] = round(wall_seconds, 4)
            row.update(_metrics(iterations, steady, rollout_battles))
            row["error"] = "" if status == "success" else _tail(log_path)
            writer.writerow(row)
            handle.flush()
            all_rows.append(row)
            if status == "success":
                print(
                    f"    median_step="
                    f"{row['median_step_seconds']}s "
                    f"battles/s={row['battles_per_second']} "
                    f"wall={row['wall_seconds']}s"
                )
            else:
                print(f"    {status}: full log at {log_path}")
                if log_text:
                    print(log_text.rstrip())
            if not args.keep_checkpoints:
                shutil.rmtree(trial_dir, ignore_errors=True)

    _write_summary(output_dir, all_rows, args.objective, param_keys)
    print(f"Results: {trials_csv}")


if __name__ == "__main__":
    main()
