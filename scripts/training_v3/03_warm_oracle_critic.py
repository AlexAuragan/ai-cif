"""Stage 3: warm the privileged critic without changing actor weights."""

import argparse
import asyncio
import os
import sys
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
            "Delegate to scripts.train_oracle_critic.main(). A CUDA/ROCm "
            "PyTorch device and a compatible battle backend are required."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("checkpoints/bc-v3/best.pt"),
        help="Frozen V3 actor checkpoint (normally stage-2 best.pt)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("checkpoints/critic-warmup-v3/critic.pt"),
        help="New warmed checkpoint; must differ from --input",
    )
    parser.add_argument("--battles", type=positive_int, default=5_000)
    parser.add_argument("--batch-battles", type=positive_int, default=500)
    parser.add_argument("--epochs", type=positive_int, default=4)
    parser.add_argument("--minibatch-size", type=positive_int, default=512)
    parser.add_argument("--learning-rate", type=positive_float, default=1e-4)
    parser.add_argument("--max-grad-norm", type=positive_float, default=0.5)
    parser.add_argument("--team-seed", type=int, default=42)
    parser.add_argument(
        "--set-reward",
        nargs="*",
        default=[],
        metavar="KEY=VALUE",
        help="Reward overrides (same defaults and fields as V3 stage 4)",
    )

    runtime = parser.add_argument_group("small VM runtime overrides")
    runtime.add_argument("--url", help="Showdown websocket URL")
    runtime.add_argument("--workers", type=positive_int)
    runtime.add_argument("--threads", type=positive_int)
    runtime.add_argument("--battle-lanes", type=positive_int)
    runtime.add_argument("--gpu-batch-size", type=positive_int)
    runtime.add_argument("--gpu-batch-wait-ms", type=float)
    parser.add_argument(
        "--backend",
        choices=("local", "websocket"),
        default="local",
        help="Battle backend (default: local)",
    )
    args = parser.parse_args()
    if args.url is not None and args.backend != "websocket":
        parser.error("--url requires --backend websocket")
    if args.gpu_batch_wait_ms is not None and args.gpu_batch_wait_ms < 0:
        parser.error("--gpu-batch-wait-ms must be >= 0")
    if root_path(args.input) == root_path(args.output):
        parser.error("--input and --output must be different files")
    if not root_path(args.input).is_file():
        parser.error(f"input checkpoint does not exist: {args.input}")
    return args


def main() -> None:
    args = parse_args()
    os.environ["AI_CIF_BATTLE_BACKEND"] = args.backend
    os.chdir(ROOT)

    # The upstream critic CLI has no runtime overrides. Adapt its existing
    # RunningConfig, but keep its parser and asynchronous main as the executor.
    # V3 generation architecture and tensorizer schema.
    from ai_cif.vectorization.tensorizer import BattleTensorizer
    from scripts import train_oracle_critic as upstream

    upstream.TENSORIZER = BattleTensorizer(
        max_history=32, vocab_gen=4, schema_version=4
    )
    upstream.MODEL_CONFIG = replace(
        upstream.MODEL_CONFIG, transformer_version=3
    )
    upstream.REWARD_CONFIG = replace(
        upstream.REWARD_CONFIG,
        outcome_weight=0.0,
        own_hp_weight=0.5,
        enemy_hp_weight=0.5,
        speed_weight=0.0,
        hp_shaping_weight=0.0,
    )

    overrides = {
        key: value
        for key, value in {
            "url": args.url,
            "workers": args.workers,
            "threads": args.threads,
            "battle_lanes": args.battle_lanes,
            "gpu_batch_size": args.gpu_batch_size,
            "gpu_batch_wait_ms": args.gpu_batch_wait_ms,
        }.items()
        if value is not None
    }
    upstream.RUNNING_CONFIG = replace(upstream.RUNNING_CONFIG, **overrides)

    upstream_argv = [
        str(ROOT / "scripts/train_oracle_critic.py"),
        "--input",
        str(root_path(args.input)),
        "--output",
        str(root_path(args.output)),
        "--battles",
        str(args.battles),
        "--batch-battles",
        str(args.batch_battles),
        "--epochs",
        str(args.epochs),
        "--minibatch-size",
        str(args.minibatch_size),
        "--learning-rate",
        str(args.learning_rate),
        "--max-grad-norm",
        str(args.max_grad_norm),
        "--team-seed",
        str(args.team_seed),
        "--set-reward",
        *args.set_reward,
    ]
    sys.argv = upstream_argv
    asyncio.run(upstream.main())


if __name__ == "__main__":
    main()
