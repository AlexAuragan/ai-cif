"""Dataset manifest construction, validation, and lookup."""

import json
import shutil
from typing import Any

import torch

from ai_cif.rl.config import (
    DATA_DIR,
    DATASET_SCHEMA,
    FORMAT,
    MAX_HISTORY,
    SEED,
    SEMI_RANDOM_SHARES,
    SHARD_BATTLES,
    TRAIN_BATTLES,
    TRAIN_BATTLES_PER_SHARE,
    VALIDATION_BATTLES,
    VALIDATION_BATTLES_PER_SHARE,
    VOCAB_GEN,
)
from scripts.utils.battle_backend import battle_backend


def build_manifest() -> dict[str, Any]:
    return {
        "schema": DATASET_SCHEMA,
        "format": FORMAT,
        "source": "live_semi_random_mixture",
        "battle_backend": battle_backend(),
        "max_history": MAX_HISTORY,
        "vocab_gen": VOCAB_GEN,
        "seed": SEED,
        "semi_random_shares": SEMI_RANDOM_SHARES,
        "train_battles_per_share": 0,
        "validation_battles_per_share": 0,
        "train_battles": 0,
        "validation_battles": 0,
        "train": [],
        "validation": [],
        "decisions": 0,
        # High-water mark for allocated IDs, including incomplete jobs.
        "next_battle_id": 0,
    }


def _expected_shard_names(split: str) -> set[str]:
    target_count = (
        TRAIN_BATTLES_PER_SHARE
        if split == "train"
        else VALIDATION_BATTLES_PER_SHARE
    )

    names: set[str] = set()

    for random_share in SEMI_RANDOM_SHARES:
        share_tag = f"{round(random_share * 100):03d}"

        for start in range(0, target_count, SHARD_BATTLES):
            names.add(f"{split}_share_{share_tag}_{start:06d}.pt")

    return names


def manifest_is_complete(manifest: dict[str, Any]) -> bool:
    """Return whether all configured shards and final counts are recorded."""

    expected_counts = {
        "train_battles_per_share": TRAIN_BATTLES_PER_SHARE,
        "validation_battles_per_share": VALIDATION_BATTLES_PER_SHARE,
        "train_battles": TRAIN_BATTLES,
        "validation_battles": VALIDATION_BATTLES,
    }

    if any(
        manifest.get(key) != value for key, value in expected_counts.items()
    ):
        return False

    for split in ("train", "validation"):
        names = manifest.get(split)

        if not isinstance(names, list) or len(names) != len(set(names)):
            return False

        if set(names) != _expected_shard_names(split):
            return False

    return True


def assert_manifest_complete(manifest: dict[str, Any]) -> None:
    """Reject a partial or incompatible dataset before BC training starts."""

    if not manifest_matches_configuration(manifest):
        raise RuntimeError(
            f"Dataset at {DATA_DIR} is missing shards or is incompatible "
            "with the current configuration."
        )

    if not manifest_is_complete(manifest):
        raise RuntimeError(
            f"Dataset at {DATA_DIR} is incomplete. "
            "generate_battles() must finish before train_model()."
        )


def manifest_matches_configuration(manifest: dict[str, Any]) -> bool:
    expected = {
        "schema": DATASET_SCHEMA,
        "format": FORMAT,
        "source": "live_semi_random_mixture",
        "max_history": MAX_HISTORY,
        "vocab_gen": VOCAB_GEN,
        "seed": SEED,
        "semi_random_shares": SEMI_RANDOM_SHARES,
    }

    for key, expected_value in expected.items():
        if manifest.get(key) != expected_value:
            return False

    for split in ("train", "validation"):
        names = manifest.get(split)

        if not isinstance(names, list):
            return False

        for name in names:
            if not (DATA_DIR / name).is_file():
                return False

    return True


def load_cached_manifest(
    *, require_complete: bool = True
) -> dict[str, Any] | None:
    """Load the manifest, requiring a complete dataset by default.

    Generation uses ``require_complete=False`` to resume partial datasets. The
    unchanged ``train_model()`` load path uses the strict default, so it cannot
    silently train on the progress manifest produced by an interrupted run.
    """

    manifest_path = DATA_DIR / "manifest.json"

    if not manifest_path.is_file():
        return None

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    if not manifest_matches_configuration(manifest):
        raise RuntimeError(
            f"Existing dataset at {DATA_DIR} is incompatible "
            "with the current configuration."
        )

    if (
        not require_complete
        and manifest.get("battle_backend", "websocket") != battle_backend()
    ):
        raise RuntimeError(
            "Existing dataset was generated with a different battle backend. "
            "Use the original backend or a new dataset directory."
        )
    if require_complete:
        assert_manifest_complete(manifest)

    return manifest


def next_battle_id(manifest: dict[str, Any]) -> int:
    """Return the next unallocated battle ID without scanning current shards.

    Manifests written before the high-water mark was introduced use a one-time
    compatibility scan. New manifests never deserialize shard payloads here.
    """

    if "next_battle_id" in manifest:
        value = manifest["next_battle_id"]

        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(
                "manifest next_battle_id must be a nonnegative int"
            )

        return value

    maximum = -1

    for split in ("train", "validation"):
        for name in manifest[split]:
            payload = torch.load(
                DATA_DIR / name, map_location="cpu", weights_only=True
            )

            battle_ids = payload["battle_ids"]

            if battle_ids.numel() == 0:
                continue

            maximum = max(maximum, int(battle_ids.max().item()))

    return maximum + 1


def reset_dataset_directory() -> None:
    if DATA_DIR.exists():
        shutil.rmtree(DATA_DIR)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
