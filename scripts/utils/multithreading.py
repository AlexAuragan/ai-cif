from hashlib import blake2b

import torch

from scripts.utils.seeding import seed_everything


def _derived_seed(domain: str, run_seed: int, phase_id: int, index: int) -> int:
    """Return a stable seed without relying on Python's randomized hash()."""
    if phase_id < 0 or index < 0:
        raise ValueError(
            "phase_id and worker/lane indices must be non-negative"
        )

    payload = f"{domain}:{run_seed}:{phase_id}:{index}".encode()
    digest = blake2b(payload, digest_size=8, person=b"ai-cif-seed").digest()
    return int.from_bytes(digest, "big") & ((1 << 63) - 1)


def worker_seed(*, run_seed: int, phase_id: int, worker_index: int) -> int:
    return _derived_seed("worker", run_seed, phase_id, worker_index)


def lane_seed(*, run_seed: int, phase_id: int, slot_index: int) -> int:
    return _derived_seed("lane", run_seed, phase_id, slot_index)


def split_battles(battles: int, worker_count: int) -> list[int]:
    base = battles // worker_count
    remainder = battles % worker_count

    return [
        base + (1 if index < remainder else 0) for index in range(worker_count)
    ]


def worker_initializer(
    torch_threads: int, base_seed: int | None = None
) -> None:
    # Every rollout process already gives us CPU parallelism.
    torch.set_num_threads(torch_threads)
    torch.set_num_interop_threads(1)

    # Each task applies a more specific phase/worker seed later. This base seed
    # also covers initialization work performed before the first task starts.
    if base_seed is not None:
        seed_everything(base_seed)
