"""Battle collection: connecting clients and building dataset shards."""

import asyncio
import random
import uuid
from multiprocessing.util import Finalize
from pathlib import Path
from typing import Any

import torch
from showdown_sdk.local_simulator import LocalSimulator

from ai_cif.rl.config import (
    DATASET_SCHEMA,
    FORMAT,
    MAX_HISTORY,
    THREADS_PER_WORKER,
    VOCAB_GEN,
    WEBSOCKET_URL,
)
from ai_cif.rl.recording import RecordingSemiRandomHandler, resolved_examples
from ai_cif.rl.storage import atomic_save
from ai_cif.vectorization.tensorizer import (
    BattleTensorizer,
    BattleTensors,
    collate_battles,
)
from scripts.utils.battle_backend import battle_backend, engine_seed
from scripts.utils.battles import BattlePair, worker_simulator

# The spawned pool owns one loop and engine per process across all shards.
_worker_runner: asyncio.Runner | None = None
_worker_simulator: LocalSimulator | None = None


def _close_worker() -> None:
    if _worker_runner is not None:
        try:
            if _worker_simulator is not None:
                _worker_runner.run(
                    _worker_simulator.__aexit__(None, None, None)
                )
        finally:
            _worker_runner.close()


def init_collection_worker() -> None:
    global _worker_runner, _worker_simulator
    if battle_backend() == "local":
        _worker_runner = asyncio.Runner()
        _worker_simulator = LocalSimulator(max_concurrency=1)
        Finalize(None, _close_worker, exitpriority=10)
        _worker_runner.run(_worker_simulator.__aenter__())


async def collect_shard_async(
    job: dict[str, Any], simulator: LocalSimulator | None
) -> tuple[str, int, int]:
    tensorizer = BattleTensorizer(
        max_history=MAX_HISTORY,
        vocab_gen=VOCAB_GEN,
        schema_version=int(job.get("schema_version", DATASET_SCHEMA)),
    )

    random_share = float(job["random_share"])

    handlers = [
        RecordingSemiRandomHandler(tensorizer, random_share=random_share),
        RecordingSemiRandomHandler(tensorizer, random_share=random_share),
    ]

    tag = uuid.uuid4().hex[:12]
    pair = BattlePair(
        simulator=simulator,
        url=WEBSOCKET_URL,
        names=(f"BC{tag}A", f"BC{tag}B"),
        request_state=(False, False),
        seed=engine_seed("dataset", job["seed"], job["name"]),
    )

    shard_observations: list[BattleTensors] = []
    shard_labels: list[int] = []
    shard_battle_ids: list[int] = []

    async with pair:
        for battle_id in job["battle_ids"]:
            for handler in handlers:
                handler.reset()

            await pair.run(
                *handlers,
                fmt=FORMAT,
                team_generator_1=None,
                team_generator_2=None,
            )

            for handler in handlers:
                observations, labels = resolved_examples(handler)

                shard_observations.extend(observations)
                shard_labels.extend(labels)
                shard_battle_ids.extend([battle_id] * len(labels))

        if not shard_labels:
            raise RuntimeError("Collected shard contains no decisions")

        batch = collate_battles(shard_observations)

        atomic_save(
            {
                "battle_backend": battle_backend(),
                "observations": vars(batch),
                "labels": torch.tensor(shard_labels, dtype=torch.long),
                "battle_ids": torch.tensor(shard_battle_ids, dtype=torch.long),
            },
            Path(job["path"]),
        )

        return (job["path"], len(job["battle_ids"]), len(shard_labels))


def collect_shard(job: dict[str, Any]) -> tuple[str, int, int]:
    torch.set_num_threads(THREADS_PER_WORKER)

    random.seed(job["seed"])
    torch.manual_seed(job["seed"])

    if _worker_runner is not None:
        return _worker_runner.run(collect_shard_async(job, _worker_simulator))

    async def collect_once():
        async with worker_simulator(1) as simulator:
            return await collect_shard_async(job, simulator)

    return asyncio.run(collect_once())
