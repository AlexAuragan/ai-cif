"""Stage 4: run bounded, resumable PPO population self-play."""

import argparse
import asyncio
import os
import sys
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
        default=Path("checkpoints/critic-warmup/critic.pt"),
        help="Shared warmed V2 checkpoint from stage 3",
    )
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--wandb-group")
    parser.add_argument("--eval-history-limit", type=nonnegative_int)
    parser.add_argument("--eval-battles-per-opponent", type=positive_int)

    bounded = parser.add_argument_group("bounded population settings")
    bounded.add_argument("--population-size", type=positive_int)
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
    if args.population_size is not None and args.population_size < 2:
        parser.error("--population-size must be at least 2")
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


def main() -> None:
    args = parse_args()
    os.environ["AI_CIF_BATTLE_BACKEND"] = args.backend
    os.chdir(ROOT)

    from scripts import train_population as upstream
    from scripts.utils.config import PPO_TYPES

    # PPOConfig supports this loss term, but the older override table omits it.
    # Register only this in-process adapter; do not modify the upstream script.
    PPO_TYPES.setdefault("public_value_coef", float)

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
    if args.eval_history_limit is not None:
        upstream_argv.extend(
            ("--eval-history-limit", str(args.eval_history_limit))
        )
    if args.eval_battles_per_opponent is not None:
        upstream_argv.extend(
            ("--eval-battles-per-opponent", str(args.eval_battles_per_opponent))
        )
    for name in ("training", "ppo", "reward", "running", "model"):
        upstream_argv.append(f"--set-{name}")
        upstream_argv.extend(getattr(args, f"set_{name}"))

    sys.argv = upstream_argv
    asyncio.run(upstream.main())


if __name__ == "__main__":
    main()
