"""Stage 5: evaluate selected checkpoints with the resumable GPU evaluator."""

import argparse
import os
import subprocess
import sys
import tempfile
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
            "Delegate to scripts.eval_gpu.py. Select explicit .pt checkpoints "
            "or a prepared directory. Neural evaluation requires CUDA/ROCm "
            "and a compatible battle backend."
        )
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--checkpoint",
        type=Path,
        action="append",
        help="Checkpoint to include; repeat for each selected model",
    )
    source.add_argument(
        "--models-dir",
        type=Path,
        help="Prepared directory whose recursive *.pt files are all evaluated",
    )
    parser.add_argument(
        "--scores",
        type=Path,
        default=Path("experiments/population_scores.csv"),
        help="Resumable result CSV, resolved relative to the repository root",
    )
    parser.add_argument("--url", help="Showdown websocket URL")
    parser.add_argument("--format", dest="fmt", default="gen4randombattle")
    parser.add_argument("--battles", type=positive_int, default=1_000)
    parser.add_argument("--workers", type=positive_int, default=20)
    parser.add_argument("--battle-lanes", type=positive_int, default=5)
    parser.add_argument("--worker-torch-threads", type=positive_int, default=2)
    parser.add_argument("--gpu-batch-size", type=positive_int, default=32)
    parser.add_argument("--gpu-batch-wait-ms", type=float, default=0.5)
    parser.add_argument("--team-seed", type=int, default=42)
    parser.add_argument(
        "--backend",
        choices=("local", "websocket"),
        default="local",
        help="Battle backend (default: local)",
    )
    args = parser.parse_args()
    if args.url is not None and args.backend != "websocket":
        parser.error("--url requires --backend websocket")
    if args.gpu_batch_wait_ms < 0:
        parser.error("--gpu-batch-wait-ms must be >= 0")
    if args.checkpoint:
        for checkpoint in args.checkpoint:
            path = root_path(checkpoint)
            if path.suffix != ".pt" or not path.is_file():
                parser.error(f"not a .pt checkpoint file: {checkpoint}")

    elif not root_path(args.models_dir).is_dir():
        parser.error(f"models directory does not exist: {args.models_dir}")
    return args


def command(args: argparse.Namespace, models_dir: Path) -> list[str]:
    result = [
        sys.executable,
        "-m",
        "scripts.eval_gpu",
        "--models-dir",
        str(models_dir),
        "--scores",
        str(root_path(args.scores)),
        "--format",
        args.fmt,
        "--battles",
        str(args.battles),
        "--workers",
        str(args.workers),
        "--battle-lanes",
        str(args.battle_lanes),
        "--worker-torch-threads",
        str(args.worker_torch_threads),
        "--gpu-batch-size",
        str(args.gpu_batch_size),
        "--gpu-batch-wait-ms",
        str(args.gpu_batch_wait_ms),
        "--team-seed",
        str(args.team_seed),
    ]
    if args.url is not None:
        result.extend(("--url", args.url))
    return result


def main() -> None:
    args = parse_args()
    os.environ["AI_CIF_BATTLE_BACKEND"] = args.backend
    os.chdir(ROOT)

    if args.models_dir is not None:
        result = subprocess.run(
            command(args, root_path(args.models_dir)), cwd=ROOT, check=False
        )
        raise SystemExit(result.returncode)

    # The supported GPU evaluator discovers every .pt below a directory. An
    # isolated symlink view prevents accidental all-to-all evaluation of an
    # entire checkpoints tree while preserving stable, hash-keyed CSV labels.
    with tempfile.TemporaryDirectory(prefix="ai-cif-eval-selection-") as name:
        selection = Path(name)
        for index, checkpoint in enumerate(args.checkpoint, start=1):
            source = root_path(checkpoint)
            destination_dir = selection / f"{index:03d}"
            destination_dir.mkdir()
            (destination_dir / source.name).symlink_to(source)
        result = subprocess.run(command(args, selection), cwd=ROOT, check=False)
        raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
