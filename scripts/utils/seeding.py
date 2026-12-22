"""Seed and capture global random-number-generator state.

These helpers do not enable deterministic algorithms or otherwise trade
training performance for reproducibility. Exact resume additionally requires
seeding every worker process and each distinct worker phase; restoring only
the parent process state cannot remove nondeterminism from worker scheduling.
"""

import random

import torch


def seed_everything(seed: int, cuda: bool | None = None) -> None:
    """Seed Python, NumPy when installed, Torch, and optionally CUDA RNGs.

    ``cuda=None`` seeds CUDA only when it is available. This function leaves
    deterministic-algorithm and cuDNN benchmark settings untouched.
    """

    random.seed(seed)

    try:
        import numpy as np
    except ImportError:
        pass
    else:
        # NumPy's legacy global RNG accepts only 32-bit seeds; derived worker
        # and lane seeds deliberately use a wider stable 63-bit space.
        np.random.seed(seed % (1 << 32))

    torch.manual_seed(seed)

    if cuda is None:
        cuda = torch.cuda.is_available()

    if cuda:
        torch.cuda.manual_seed_all(seed)


def capture_rng_state() -> dict:
    """Capture global Python, NumPy, Torch, and available CUDA RNG states.

    Exact resume also requires worker phases to be seeded independently and
    compatible execution ordering; capturing parent-process state is not
    sufficient for exact multiprocess resume.
    """

    state = {"python": random.getstate(), "torch": torch.get_rng_state()}

    try:
        import numpy as np
    except ImportError:
        pass
    else:
        state["numpy"] = np.random.get_state()

    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()

    return state


def _rng_state_on_cpu(value: torch.Tensor) -> torch.Tensor:
    # Checkpoints can be loaded with map_location=cuda, which moves the saved
    # CPU RNG ByteTensors to the accelerator. PyTorch only accepts CPU tensors
    # for set_rng_state/set_rng_state_all.
    return value.cpu() if value.device.type != "cpu" else value


def restore_rng_state(state: dict) -> None:
    """Restore states returned by :func:`capture_rng_state`.

    For exact resume, restore the matching state in every worker and seed all
    worker phases too. CUDA states are restored when CUDA is available.
    """

    random.setstate(state["python"])
    torch.set_rng_state(_rng_state_on_cpu(state["torch"]))

    if "numpy" in state:
        try:
            import numpy as np
        except ImportError:
            pass
        else:
            np.random.set_state(state["numpy"])

    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(
            [_rng_state_on_cpu(value) for value in state["cuda"]]
        )
