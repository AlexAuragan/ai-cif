"""Stage 4 (v3): run bounded, resumable PPO with the next-generation defaults.

V3 defaults follow the review's Phase-1 exploitation and Phase-2 throughput
recommendations: single active model, historical pool 3, evaluation every 100
steps with 3 history snapshots, HP-only terminal reward, the new transformer-v3
architecture (shared move-scoring head) and schema-4 prospective features.
"""

import argparse
import asyncio
import json
import os
import sys
import traceback
import urllib.request
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be a nonnegative integer")
    return parsed


def population_schedule(value: str) -> list[tuple[int, int]]:
    schedule: list[tuple[int, int]] = []
    for item in value.split(","):
        if ":" not in item:
            raise argparse.ArgumentTypeError(
                "schedule entries must be step:size pairs"
            )
        step_text, size_text = item.split(":", 1)
        try:
            step = int(step_text)
            size = int(size_text)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(
                "schedule steps and sizes must be integers"
            ) from exc
        if step < 0 or size <= 0:
            raise argparse.ArgumentTypeError(
                "schedule steps must be nonnegative and sizes positive"
            )
        schedule.append((step, size))
    if not schedule:
        raise argparse.ArgumentTypeError("schedule must not be empty")
    return schedule


def fraction(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a number") from exc
    if not 0.0 <= parsed <= 1.0:
        raise argparse.ArgumentTypeError("must be between 0 and 1")
    return parsed


def root_path(value: Path) -> Path:
    return (
        (ROOT / value).resolve() if not value.is_absolute() else value.resolve()
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Delegate to scripts.train_population.main(). Keep exactly the "
            "same population settings and prefix when resuming. CUDA/ROCm and "
            "a compatible battle backend are required."
        )
    )
    parser.add_argument(
        "--population-prefix",
        "--wandb-name",
        dest="wandb_name",
        required=True,
        help="Run identity; outputs use <checkpoint_dir>/<prefix>* paths",
    )
    parser.add_argument(
        "--initial-weights",
        type=Path,
        default=Path("checkpoints/critic-warmup-v3/critic.pt"),
        help="Shared warmed V3 checkpoint from stage 3",
    )
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--wandb-group", default=None)
    parser.add_argument(
        "--wandb-run-prefix",
        default=None,
        help=(
            "Optional W&B run-name prefix for a forked run series "
            "(e.g. run-2000). Checkpoint paths stay on --population-prefix."
        ),
    )
    parser.add_argument(
        "--member-reward",
        action="append",
        default=[],
        metavar="INDEX:KEY=VALUE[,KEY=VALUE...]",
        help=(
            "Per-member reward weight override, e.g. "
            "--member-reward 1:outcome_weight=0,own_hp_weight=0.5,enemy_hp_weight=0.5"
        ),
    )
    parser.add_argument("--eval-history-limit", type=nonnegative_int)
    parser.add_argument("--eval-battles-per-opponent", type=positive_int)
    parser.add_argument(
        "--eval-fixed-fraction",
        type=fraction,
        help=(
            "Fraction of evaluation battles using fixed seeds/teams (default: 0.5)"
        ),
    )

    bounded = parser.add_argument_group("bounded population settings")
    bounded.add_argument("--population-size", type=positive_int)
    bounded.add_argument(
        "--population-schedule",
        type=population_schedule,
        help=(
            "Population growth schedule as comma-separated step:size pairs, "
            "for example 1000:1,3000:4. Steps align with --steps-per-round "
            "from 1000"
        ),
    )
    bounded.add_argument("--steps-per-round", type=positive_int)
    bounded.add_argument(
        "--last-step",
        type=positive_int,
        help="Final population step; the upstream default is 10000",
    )
    bounded.add_argument("--historical-pool-size", type=positive_int)
    bounded.add_argument("--max-recovery-blocks", type=nonnegative_int)

    parser.add_argument(
        "--set-training",
        nargs="*",
        default=[],
        metavar="KEY=VALUE",
        help="Upstream overrides, e.g. rollout_battles=1 team_seed=42",
    )
    parser.add_argument("--set-ppo", nargs="*", default=[], metavar="KEY=VALUE")
    parser.add_argument(
        "--set-reward", nargs="*", default=[], metavar="KEY=VALUE"
    )
    parser.add_argument(
        "--set-running",
        nargs="*",
        default=[],
        metavar="KEY=VALUE",
        help="Includes url, checkpoint_dir, workers and battle_lanes",
    )
    parser.add_argument(
        "--set-model", nargs="*", default=[], metavar="KEY=VALUE"
    )
    parser.add_argument(
        "--backend",
        choices=("local", "websocket"),
        default="local",
        help="Battle backend (default: local)",
    )
    args = parser.parse_args()
    if args.backend == "local" and any(
        value.startswith("url=") for value in args.set_running
    ):
        parser.error("url= requires --backend websocket")
    if (
        not args.wandb_name
        or args.wandb_name in {".", ".."}
        or Path(args.wandb_name).name != args.wandb_name
    ):
        parser.error("--population-prefix must be one filename, not a path")
    if args.wandb_run_prefix is not None and (
        not args.wandb_run_prefix
        or args.wandb_run_prefix in {".", ".."}
        or Path(args.wandb_run_prefix).name != args.wandb_run_prefix
    ):
        parser.error("--wandb-run-prefix must be one filename, not a path")
    if args.last_step is not None and args.last_step < 1000:
        parser.error("--last-step must be >= 1000 (the upstream initial step)")
    if (
        args.last_step is not None
        and args.steps_per_round is not None
        and (args.last_step - 1000) % args.steps_per_round != 0
    ):
        parser.error("--last-step must align with --steps-per-round from 1000")
    if not root_path(args.initial_weights).is_file():
        parser.error(
            f"initial checkpoint does not exist: {args.initial_weights}"
        )
    return args


def _load_dotenv() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(ROOT / ".env")


def _notify_discord(message: str) -> None:
    webhook_url = os.environ.get("DISCORD_WEBHOOK_URL", "").strip()
    if not webhook_url:
        return

    payload = json.dumps({"content": message[:2000]}).encode()
    try:
        request = urllib.request.Request(
            webhook_url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=10):
            pass
    except (OSError, ValueError) as error:
        print(f"Discord notification failed: {error!r}", file=sys.stderr)


def _failure_message(*, prefix: str, error: BaseException) -> str:
    detail = "".join(
        traceback.format_exception(type(error), error, error.__traceback__)
    )
    error_text = f"{type(error).__name__}: {error}"[:400]
    header = f"Training population {prefix!r} failed: {error_text}\n"
    fence = "```"
    room = max(0, 2000 - len(header) - 8)
    excerpt = detail[-room:].strip() if room else ""
    return f"{header}{fence}\n{excerpt}\n{fence}"


def main() -> None:
    args = parse_args()

    _load_dotenv()

    try:
        _run(args)
    except KeyboardInterrupt:
        print("Interrupted; skipping Discord notification.", file=sys.stderr)
        raise
    except BaseException as error:
        _notify_discord(_failure_message(prefix=args.wandb_name, error=error))
        raise
    else:
        _notify_discord(f"Training population {args.wandb_name!r} completed.")


def _run(args: argparse.Namespace) -> None:
    os.environ["AI_CIF_BATTLE_BACKEND"] = args.backend
    os.chdir(ROOT)

    from ai_cif.vectorization.tensorizer import BattleTensorizer
    from scripts import train_population as upstream
    from scripts.utils.config import PPO_TYPES

    # PPOConfig supports this loss term, but the older override table omits it.
    # Register only this in-process adapter; do not modify the upstream script.
    PPO_TYPES.setdefault("public_value_coef", float)

    # --- V3 generation defaults -------------------------------------------
    # New architecture + schema are opt-in here so training_v2 remains able
    # to load existing V2/schema-3 checkpoints unchanged.
    upstream.TENSORIZER = BattleTensorizer(
        max_history=32, vocab_gen=4, schema_version=4
    )
    upstream.MODEL_CONFIG = replace(
        upstream.MODEL_CONFIG, transformer_version=3
    )
    upstream.POPULATION_CHECKPOINT_SCHEMA = "transformer-v3+tensorizer-v4"

    # Phase 1 / Phase 2 review defaults. CLI --set-* overrides still win.
    if args.population_size is None and args.population_schedule is None:
        args.population_size = 1
    if args.historical_pool_size is None:
        args.historical_pool_size = 3
    if args.eval_history_limit is None:
        args.eval_history_limit = 3
    upstream.TRAINING_CONFIG = replace(
        upstream.TRAINING_CONFIG, eval_interval=100
    )
    upstream.PPO_CONFIG = replace(
        upstream.PPO_CONFIG, learning_rate=7.5e-5
    )
    # Default profile: HP-only terminal reward (no outcome, no speed). Compare
    # shaped vs terminal-only profiles via --set-reward/--member-reward, e.g.
    # --set-reward outcome_weight=0 own_hp_weight=0.25 enemy_hp_weight=0.25 \
    #   hp_shaping_weight=0.5
    # All reward weights including hp_shaping_weight must sum to <= 1.
    upstream.REWARD_CONFIG = replace(
        upstream.REWARD_CONFIG,
        outcome_weight=0.0,
        own_hp_weight=0.5,
        enemy_hp_weight=0.5,
        speed_weight=0.0,
    )

    bounded_settings = {
        "POPULATION_SIZE": args.population_size,
        "STEPS_PER_ROUND": args.steps_per_round,
        "LAST_STEP": args.last_step,
        "HISTORICAL_POOL_SIZE": args.historical_pool_size,
        "MAX_RECOVERY_BLOCKS": args.max_recovery_blocks,
    }
    for name, value in bounded_settings.items():
        if value is not None:
            setattr(upstream, name, value)
    if args.population_schedule is not None:
        upstream.POPULATION_GROWTH_SCHEDULE = args.population_schedule
        if args.population_size is None:
            upstream.POPULATION_SIZE = max(
                size for _, size in args.population_schedule
            )

    if (
        upstream.LAST_STEP - upstream.INITIAL_STEP
    ) % upstream.STEPS_PER_ROUND != 0:
        raise ValueError(
            "The final population step must align with steps-per-round from "
            + str(upstream.INITIAL_STEP)
        )

    upstream_argv = [
        str(ROOT / "scripts/train_population.py"),
        "--population-prefix",
        args.wandb_name,
        "--initial-weights",
        str(root_path(args.initial_weights)),
    ]
    if args.no_wandb:
        upstream_argv.append("--no-wandb")
    if args.wandb_group is not None:
        upstream_argv.extend(("--wandb-group", args.wandb_group))
    if getattr(args, "wandb_run_prefix", None) is not None:
        upstream_argv.extend(("--wandb-run-prefix", args.wandb_run_prefix))
    for entry in getattr(args, "member_reward", []):
        upstream_argv.extend(("--member-reward", entry))
    if args.eval_history_limit is not None:
        upstream_argv.extend(
            ("--eval-history-limit", str(args.eval_history_limit))
        )
    if args.eval_battles_per_opponent is not None:
        upstream_argv.extend(
            ("--eval-battles-per-opponent", str(args.eval_battles_per_opponent))
        )
    if args.eval_fixed_fraction is not None:
        upstream_argv.extend(
            ("--eval-fixed-fraction", str(args.eval_fixed_fraction))
        )
    for name in ("training", "ppo", "reward", "running", "model"):
        upstream_argv.append(f"--set-{name}")
        upstream_argv.extend(getattr(args, f"set_{name}"))

    sys.argv = upstream_argv
    asyncio.run(upstream.main())


if __name__ == "__main__":
    main()
