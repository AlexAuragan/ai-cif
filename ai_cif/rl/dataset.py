"""Battle dataset generation across all semi-random shares."""

import json
import multiprocessing
import random
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any

import torch

from ai_cif.rl.collection import collect_shard, init_collection_worker
from ai_cif.rl.config import (
    DATA_DIR,
    DATASET_SCHEMA,
    FORMAT,
    SEED,
    SEMI_RANDOM_SHARES,
    SHARD_BATTLES,
    THREADS_PER_WORKER,
    TRAIN_BATTLES,
    TRAIN_BATTLES_PER_SHARE,
    VALIDATION_BATTLES,
    VALIDATION_BATTLES_PER_SHARE,
    WEBSOCKET_URL,
    WORKERS,
)
from ai_cif.rl.manifest import (
    build_manifest,
    load_cached_manifest,
    next_battle_id,
)
from ai_cif.rl.storage import atomic_write_text
from scripts.utils.battle_backend import battle_backend, engine_seed


def generate_battles() -> None:
    """Generate a balanced dataset across all semi-random shares."""

    if FORMAT != "gen4randombattle":
        raise ValueError("This script is configured for gen4randombattle.")

    if WORKERS <= 0:
        raise ValueError("WORKERS must be positive")

    if SHARD_BATTLES <= 0:
        raise ValueError("SHARD_BATTLES must be positive")

    torch.set_num_threads(max(1, THREADS_PER_WORKER))

    random.seed(SEED)
    torch.manual_seed(SEED)

    print()
    print("Battle generation")
    print("-----------------")
    print(f"Backend: {battle_backend()}")
    if battle_backend() == "websocket":
        print(f"Server: {WEBSOCKET_URL}")
    print(f"Format: {FORMAT}")
    print(f"Dataset: {DATA_DIR}")
    print(
        "Semi-random shares: "
        + ", ".join(f"{share:.1f}" for share in SEMI_RANDOM_SHARES)
    )

    print(
        f"Per share: "
        f"{TRAIN_BATTLES_PER_SHARE} train + "
        f"{VALIDATION_BATTLES_PER_SHARE} validation"
    )

    print(f"Total: {TRAIN_BATTLES + VALIDATION_BATTLES} battles")

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Incomplete manifests are valid here: generation must be resumable. BC
    # training uses the strict default and rejects this same partial manifest.
    manifest = load_cached_manifest(require_complete=False)

    if manifest is None:
        manifest = build_manifest()

    highest_recovered_battle_id = -1

    # First recover shards that were completely written by an earlier
    # interrupted run but never made it into manifest.json.
    for random_share in SEMI_RANDOM_SHARES:
        share_tag = f"{round(random_share * 100):03d}"

        for split, target_count in (
            ("train", TRAIN_BATTLES_PER_SHARE),
            ("validation", VALIDATION_BATTLES_PER_SHARE),
        ):
            for start in range(0, target_count, SHARD_BATTLES):
                stop = min(start + SHARD_BATTLES, target_count)
                expected_battles = stop - start

                name = f"{split}_share_{share_tag}_{start:06d}.pt"
                path = DATA_DIR / name

                if name in manifest[split]:
                    continue

                if not path.is_file():
                    continue

                payload = torch.load(
                    path, map_location="cpu", weights_only=True
                )

                if (
                    payload.get("battle_backend", "websocket")
                    != battle_backend()
                ):
                    raise RuntimeError(f"Orphan shard backend differs: {path}")

                battle_ids = payload["battle_ids"]
                labels = payload["labels"]

                actual_battles = int(torch.unique(battle_ids).numel())

                if battle_ids.numel() > 0:
                    highest_recovered_battle_id = max(
                        highest_recovered_battle_id,
                        int(battle_ids.max().item()),
                    )

                if actual_battles != expected_battles:
                    raise RuntimeError(
                        f"Existing orphan shard {path} contains "
                        f"{actual_battles} battles, expected {expected_battles}"
                    )

                print(f"Recovering completed shard: {name}")

                manifest[split].append(name)
                manifest["decisions"] = int(manifest.get("decisions", 0)) + int(
                    labels.numel()
                )

                battle_key = f"{split}_battles"
                manifest[battle_key] = (
                    int(manifest.get(battle_key, 0)) + actual_battles
                )

    if highest_recovered_battle_id >= 0 and "next_battle_id" in manifest:
        manifest["next_battle_id"] = max(
            next_battle_id(manifest), highest_recovered_battle_id + 1
        )

    for split in ("train", "validation"):
        manifest[split].sort()

    save_manifest(manifest)

    jobs: list[dict[str, Any]] = []

    for share_index, random_share in enumerate(SEMI_RANDOM_SHARES):
        share_tag = f"{round(random_share * 100):03d}"

        for split, target_count in (
            ("train", TRAIN_BATTLES_PER_SHARE),
            ("validation", VALIDATION_BATTLES_PER_SHARE),
        ):
            for start in range(0, target_count, SHARD_BATTLES):
                stop = min(start + SHARD_BATTLES, target_count)
                count = stop - start

                name = f"{split}_share_{share_tag}_{start:06d}.pt"

                # This exact shard is already complete.
                if name in manifest[split]:
                    continue

                path = DATA_DIR / name

                if path.exists():
                    raise RuntimeError(
                        f"Shard exists but was not recovered: {path}"
                    )

                jobs.append(
                    {
                        "path": str(path.resolve()),
                        "name": name,
                        "split": split,
                        "battle_count": count,
                        "random_share": random_share,
                        "schema_version": DATASET_SCHEMA,
                        "seed": (
                            engine_seed(
                                "shard", SEED, split, share_index, start
                            )
                            if battle_backend() == "local"
                            else SEED + share_index * 100_000 + start
                        ),
                    }
                )

    # Do not deserialize legacy shards when there is no work to schedule.
    # Reserve the full ID range before starting workers so an interrupted run
    # can never reuse IDs belonging to unfinished jobs or orphaned shards.
    if jobs:
        battle_id = next_battle_id(manifest)

        for job in jobs:
            count = job.pop("battle_count")
            job["battle_ids"] = list(range(battle_id, battle_id + count))
            battle_id += count

        manifest["next_battle_id"] = battle_id
        save_manifest(manifest)

    random.Random(SEED).shuffle(jobs)

    total_missing = sum(len(job["battle_ids"]) for job in jobs)
    finished_battles = 0
    new_decisions = 0

    context = multiprocessing.get_context("spawn")

    with ProcessPoolExecutor(
        max_workers=WORKERS,
        mp_context=context,
        initializer=init_collection_worker,
    ) as pool:
        futures = {pool.submit(collect_shard, job): job for job in jobs}

        try:
            for future in as_completed(futures):
                job = futures[future]

                path, battle_count, state_count = future.result()

                finished_battles += battle_count
                new_decisions += state_count

                split = job["split"]
                name = job["name"]

                manifest[split].append(name)
                manifest[split].sort()

                manifest["decisions"] = (
                    int(manifest.get("decisions", 0)) + state_count
                )

                battle_key = f"{split}_battles"

                manifest[battle_key] = (
                    int(manifest.get(battle_key, 0)) + battle_count
                )

                # Commit progress immediately.
                save_manifest(manifest)

                print(
                    f"Collected "
                    f"{finished_battles}/{total_missing} "
                    f"new battles; "
                    f"{new_decisions} decisions",
                    flush=True,
                )

        except BaseException:
            for future in futures:
                future.cancel()

            pool.terminate_workers()
            raise

    manifest["train_battles_per_share"] = TRAIN_BATTLES_PER_SHARE
    manifest["validation_battles_per_share"] = VALIDATION_BATTLES_PER_SHARE

    manifest["train_battles"] = TRAIN_BATTLES
    manifest["validation_battles"] = VALIDATION_BATTLES

    save_manifest(manifest)

    print()
    print("Dataset complete.")

    for random_share in SEMI_RANDOM_SHARES:
        print(
            f"  share={random_share:.1f}: "
            f"{TRAIN_BATTLES_PER_SHARE} train + "
            f"{VALIDATION_BATTLES_PER_SHARE} validation"
        )

    print(f"Total: {TRAIN_BATTLES + VALIDATION_BATTLES} battles")


def save_manifest(manifest: dict[str, Any]) -> None:
    atomic_write_text(
        json.dumps(manifest, indent=2) + "\n", DATA_DIR / "manifest.json"
    )
