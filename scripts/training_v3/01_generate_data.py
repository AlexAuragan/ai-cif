"""Stage 1: generate the resumable semi-random behavior-cloning dataset."""

import argparse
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


def root_path(value: Path) -> Path:
    return (
        (ROOT / value).resolve() if not value.is_absolute() else value.resolve()
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate train/validation shards by calling "
            "ai_cif.rl.generate_battles(). Defaults retain the large upstream "
            "run; use the README smoke settings for a small VM validation."
        )
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/bc-v3"),
        help="Dataset directory, resolved relative to the repository root",
    )
    parser.add_argument(
        "--url",
        help=(
            "Showdown websocket URL (default: DEFAULT_WEBSOCKET_URL from the "
            "environment/.env, otherwise the upstream localhost URL)"
        ),
    )
    parser.add_argument(
        "--train-battles-per-share", type=positive_int, default=10_000
    )
    parser.add_argument(
        "--validation-battles-per-share", type=positive_int, default=1_000
    )
    parser.add_argument("--shard-battles", type=positive_int, default=16)
    parser.add_argument("--workers", type=positive_int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--backend",
        choices=("local", "websocket"),
        default="local",
        help="Battle backend (default: local)",
    )
    args = parser.parse_args()
    if args.url is not None and args.backend != "websocket":
        parser.error("--url requires --backend websocket")
    return args


def configure(args: argparse.Namespace) -> None:
    # Spawned collection workers read this environment variable when importing
    # their own copy of ai_cif.rl.config.
    if args.url is not None:
        os.environ["DEFAULT_WEBSOCKET_URL"] = args.url

    # ai_cif.rl deliberately imports module constants instead of exposing a
    # CLI. Update every consumer consistently, then use its public entry point.
    from ai_cif.rl import collection, config, dataset, manifest

    settings = {
        "DATA_DIR": root_path(args.data_dir),
        "DATASET_SCHEMA": 4,
        "TRAIN_BATTLES_PER_SHARE": args.train_battles_per_share,
        "VALIDATION_BATTLES_PER_SHARE": args.validation_battles_per_share,
        "TRAIN_BATTLES": len(config.SEMI_RANDOM_SHARES)
        * args.train_battles_per_share,
        "VALIDATION_BATTLES": len(config.SEMI_RANDOM_SHARES)
        * args.validation_battles_per_share,
        "SHARD_BATTLES": args.shard_battles,
        "WORKERS": args.workers,
        "SEED": args.seed,
    }
    if args.url is not None:
        settings["WEBSOCKET_URL"] = args.url

    for module in (config, collection, dataset, manifest):
        for name, value in settings.items():
            if hasattr(module, name):
                setattr(module, name, value)


def main() -> None:
    args = parse_args()
    os.environ["AI_CIF_BATTLE_BACKEND"] = args.backend
    os.chdir(ROOT)
    configure(args)

    from ai_cif.rl import config, generate_battles

    generate_battles()
    print(f"Manifest: {config.DATA_DIR / 'manifest.json'}")


if __name__ == "__main__":
    main()
