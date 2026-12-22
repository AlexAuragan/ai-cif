"""Test the two best benchmark configurations plus sensible configs between.

Runs both endpoint configurations (the previous sweep's best CONFIG_A and the
narrowed sweep's best CONFIG_B), rounded intermediate configurations, and two
runtime-only hybrids. Each configuration is repeated to reduce noise. Extra
arguments are forwarded to 00_benchmark.py.
"""

from __future__ import annotations

import argparse
import csv
import json
import shlex
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
BENCHMARK_SCRIPT = ROOT / "scripts" / "training_v2" / "00_benchmark.py"

CONFIG_A: dict[str, Any] = {
    "running.workers": 16,
    "running.threads": 3,
    "running.battle_lanes": 3,
    "running.gpu_batch_size": 192,
    "running.gpu_batch_wait_ms": 1.776354,
    "training.rollout_battles": 96,
    "ppo.epochs": 1,
    "ppo.minibatch_size": 352,
}

CONFIG_B: dict[str, Any] = {
    "running.workers": 11,
    "running.threads": 2,
    "running.battle_lanes": 7,
    "running.gpu_batch_size": 240,
    "running.gpu_batch_wait_ms": 3.042738,
    "training.rollout_battles": 96,
    "ppo.epochs": 1,
    "ppo.minibatch_size": 288,
}

PARAM_KEYS = list(CONFIG_A)
SUMMARY_FIELDS = [
    "config",
    "label",
    *PARAM_KEYS,
    "trial_count",
    "success_count",
    "mean_of_battles_per_second",
    "median_of_battles_per_second",
    "min_battles_per_second",
    "max_battles_per_second",
    "mean_of_rollout_battles_per_second",
    "median_of_rollout_battles_per_second",
    "mean_of_median_step_seconds",
    "median_of_median_step_seconds",
]


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def root_path(value: Path) -> Path:
    return (
        (ROOT / value).resolve() if not value.is_absolute() else value.resolve()
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repeats",
        type=positive_int,
        default=2,
        help="Repeats per candidate configuration (default: 2)",
    )
    parser.add_argument(
        "--iterations",
        type=positive_int,
        default=3,
        help=(
            "PPO updates per population member per trial (default: 3, which "
            "gives four steady samples per trial)"
        ),
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--initial-weights", type=Path)
    parser.add_argument(
        "--backend",
        choices=("local", "websocket"),
        default="local",
        help="Battle backend (default: local)",
    )
    args, extra = parser.parse_known_args()
    args.extra = extra
    return args


def _candidate_configs() -> list[tuple[str, dict[str, Any]]]:
    """Both endpoints, rounded midpoints, and two runtime-only hybrids."""

    mid_25: dict[str, Any] = {
        "running.workers": 15,
        "running.threads": 3,
        "running.battle_lanes": 4,
        "running.gpu_batch_size": 208,
        "running.gpu_batch_wait_ms": 2.09,
        "training.rollout_battles": 96,
        "ppo.epochs": 1,
        "ppo.minibatch_size": 336,
    }
    mid_50: dict[str, Any] = {
        "running.workers": 14,
        "running.threads": 3,
        "running.battle_lanes": 5,
        "running.gpu_batch_size": 216,
        "running.gpu_batch_wait_ms": 2.41,
        "training.rollout_battles": 96,
        "ppo.epochs": 1,
        "ppo.minibatch_size": 320,
    }
    mid_75: dict[str, Any] = {
        "running.workers": 12,
        "running.threads": 2,
        "running.battle_lanes": 6,
        "running.gpu_batch_size": 232,
        "running.gpu_batch_wait_ms": 2.73,
        "training.rollout_battles": 96,
        "ppo.epochs": 1,
        "ppo.minibatch_size": 304,
    }
    hybrid_a_runtime: dict[str, Any] = {
        "running.workers": 16,
        "running.threads": 3,
        "running.battle_lanes": 7,
        "running.gpu_batch_size": 240,
        "running.gpu_batch_wait_ms": 3.042738,
        "training.rollout_battles": 96,
        "ppo.epochs": 1,
        "ppo.minibatch_size": 288,
    }
    hybrid_b_runtime: dict[str, Any] = {
        "running.workers": 11,
        "running.threads": 2,
        "running.battle_lanes": 3,
        "running.gpu_batch_size": 192,
        "running.gpu_batch_wait_ms": 1.776354,
        "training.rollout_battles": 96,
        "ppo.epochs": 1,
        "ppo.minibatch_size": 352,
    }
    return [
        ("A", dict(CONFIG_A)),
        ("B", dict(CONFIG_B)),
        ("mid-25", mid_25),
        ("mid-50", mid_50),
        ("mid-75", mid_75),
        ("hybrid-A-runtime", hybrid_a_runtime),
        ("hybrid-B-runtime", hybrid_b_runtime),
    ]


def _build_command(
    args: argparse.Namespace, output_dir: Path, configs_path: Path
) -> list[str]:
    command = [
        sys.executable,
        str(BENCHMARK_SCRIPT),
        "--output-dir",
        str(output_dir),
        "--configs-file",
        str(configs_path),
        "--repeats",
        str(args.repeats),
        "--iterations",
        str(args.iterations),
        "--seed",
        str(args.seed),
        "--backend",
        args.backend,
    ]
    if args.initial_weights is not None:
        command.extend(["--initial-weights", str(args.initial_weights)])
    command.extend(args.extra)
    return command


def _float_or_none(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except TypeError, ValueError:
        return None


def _aggregate(
    output_dir: Path,
    labels: list[str],
    configs: list[dict[str, Any]],
    repeats: int,
) -> None:
    trials_csv = output_dir / "trials.csv"
    if not trials_csv.is_file():
        print(f"No {trials_csv} produced; skipping aggregation")
        return
    with trials_csv.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    groups: dict[int, list[dict[str, str]]] = {}
    for row in rows:
        try:
            trial = int(row["trial"])
        except KeyError, TypeError, ValueError:
            continue
        config_index = (trial - 1) // repeats
        if 0 <= config_index < len(configs):
            groups.setdefault(config_index, []).append(row)

    summaries: list[dict[str, Any]] = []
    for index, config in enumerate(configs):
        group = groups.get(index, [])
        successes = [row for row in group if row.get("status") == "success"]
        summary: dict[str, Any] = {
            "config": index + 1,
            "label": labels[index],
            **config,
            "trial_count": len(group),
            "success_count": len(successes),
        }
        for metric in (
            "battles_per_second",
            "rollout_battles_per_second",
            "median_step_seconds",
        ):
            values = [
                value
                for row in successes
                if (value := _float_or_none(row.get(metric))) is not None
            ]
            if values:
                summary[f"mean_of_{metric}"] = round(
                    statistics.fmean(values), 4
                )
                summary[f"median_of_{metric}"] = round(
                    statistics.median(values), 4
                )
            else:
                summary[f"mean_of_{metric}"] = ""
                summary[f"median_of_{metric}"] = ""
        bps = [
            value
            for row in successes
            if (value := _float_or_none(row.get("battles_per_second")))
            is not None
        ]
        summary["min_battles_per_second"] = round(min(bps), 4) if bps else ""
        summary["max_battles_per_second"] = round(max(bps), 4) if bps else ""
        summaries.append(summary)

    summary_path = output_dir / "interpolation_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(summaries)

    def sort_key(summary: dict[str, Any]) -> float:
        value = _float_or_none(str(summary["mean_of_battles_per_second"]))
        return float("-inf") if value is None else value

    print("\nCandidate summary (sorted by mean battles/s):")
    for summary in sorted(summaries, key=sort_key, reverse=True):
        print(
            f"config {summary['config']}/{len(configs)} "
            f"label={summary['label']} "
            f"mean_bps={summary['mean_of_battles_per_second']} "
            f"median_bps={summary['median_of_battles_per_second']} "
            f"min={summary['min_battles_per_second']} "
            f"max={summary['max_battles_per_second']} "
            f"step={summary['mean_of_median_step_seconds']}s "
            f"ok={summary['success_count']}/{summary['trial_count']} "
            f"workers={summary['running.workers']} "
            f"threads={summary['running.threads']} "
            f"lanes={summary['running.battle_lanes']} "
            f"batch={summary['running.gpu_batch_size']} "
            f"wait={summary['running.gpu_batch_wait_ms']} "
            f"rollout={summary['training.rollout_battles']} "
            f"epochs={summary['ppo.epochs']} "
            f"minibatch={summary['ppo.minibatch_size']}"
        )
    print(f"Summary CSV: {summary_path}")


def main() -> None:
    args = parse_args()
    candidates = _candidate_configs()
    labels = [label for label, _ in candidates]
    configs = [config for _, config in candidates]
    if args.output_dir is None:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        output_dir = ROOT / "benchmarks" / f"interpolate_{stamp}"
    else:
        output_dir = root_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    configs_path = output_dir / "interpolation_configs.json"
    configs_path.write_text(
        json.dumps(configs, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "interpolation_info.json").write_text(
        json.dumps(
            {
                "config_a": CONFIG_A,
                "config_b": CONFIG_B,
                "repeats": args.repeats,
                "iterations": args.iterations,
                "candidates": [
                    {"label": label, "config": config}
                    for label, config in candidates
                ],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        f"Running {len(configs)} candidate configs x {args.repeats} "
        f"repeats, {args.iterations} iterations per member"
    )
    command = _build_command(args, output_dir, configs_path)
    print("Command:", " ".join(shlex.quote(part) for part in command))
    result = subprocess.run(command, cwd=ROOT, check=False)
    if result.returncode != 0:
        raise SystemExit(result.returncode)
    _aggregate(output_dir, labels, configs, args.repeats)


if __name__ == "__main__":
    main()
