"""Stage 2: behavior-clone a completed stage-1 dataset."""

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
            "Train the existing Transformer behavior-cloning implementation. "
            "best.pt is chosen by held-out choice agreement, then lower "
            "cross-entropy. This stage does not resume optimizer state."
        )
    )
    parser.add_argument(
        "--data-dir", type=Path, default=Path("data/bc-v3")
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("checkpoints/bc-v3"),
    )
    parser.add_argument("--epochs", type=nonnegative_int, default=30)
    parser.add_argument("--batch-size", type=positive_int, default=512)
    parser.add_argument(
        "--train-battles-per-share", type=positive_int, default=10_000
    )
    parser.add_argument(
        "--validation-battles-per-share", type=positive_int, default=1_000
    )
    parser.add_argument("--shard-battles", type=positive_int, default=16)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--patience", type=positive_int, default=4)
    parser.add_argument("--target-agreement", type=float, default=0.99)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="'cuda' is also the PyTorch device name used for ROCm",
    )
    parser.add_argument(
        "--starting-weights",
        type=Path,
        help="Optional model-only or standard checkpoint to initialize BC",
    )
    args = parser.parse_args()
    if args.learning_rate <= 0:
        parser.error("--learning-rate must be positive")
    if not 0 < args.target_agreement <= 1:
        parser.error("--target-agreement must be in (0, 1]")
    return args


def configure(args: argparse.Namespace) -> None:
    import torch

    from ai_cif.rl import config, manifest, training

    starting_weights = (
        root_path(args.starting_weights)
        if args.starting_weights is not None
        else None
    )
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )

    settings = {
        "DATA_DIR": root_path(args.data_dir),
        "DATASET_SCHEMA": 4,
        "OUTPUT_DIR": root_path(args.output_dir),
        "EPOCHS": args.epochs,
        "BATCH_SIZE": args.batch_size,
        "TRAIN_BATTLES_PER_SHARE": args.train_battles_per_share,
        "VALIDATION_BATTLES_PER_SHARE": args.validation_battles_per_share,
        "TRAIN_BATTLES": len(config.SEMI_RANDOM_SHARES)
        * args.train_battles_per_share,
        "VALIDATION_BATTLES": len(config.SEMI_RANDOM_SHARES)
        * args.validation_battles_per_share,
        "SHARD_BATTLES": args.shard_battles,
        "LEARNING_RATE": args.learning_rate,
        "PATIENCE": args.patience,
        "TARGET_AGREEMENT": args.target_agreement,
        "SEED": args.seed,
        "STARTING_WEIGHTS": starting_weights,
        "DEVICE": device,
    }
    # Constants were copied into each module at import time. In particular,
    # manifest validation must see the same path, seed and shard layout as BC.
    for module in (config, manifest, training):
        for name, value in settings.items():
            if hasattr(module, name):
                setattr(module, name, value)


def main() -> None:
    args = parse_args()
    os.chdir(ROOT)
    configure(args)

    # The v3 generation uses the schema-4/transformer-v3 architecture. Patch
    # the training module factory in-process instead of changing core defaults.
    from ai_cif.model.model import create_battle_model as core_create
    from ai_cif.rl import training as training_module

    def create_v3_model(**kwargs):
        kwargs = dict(kwargs)
        kwargs["model_type"] = "transformer_v3"
        return core_create(**kwargs)

    training_module.create_battle_model = create_v3_model

    from ai_cif.rl import train_model

    train_model("transformer")


if __name__ == "__main__":
    main()
