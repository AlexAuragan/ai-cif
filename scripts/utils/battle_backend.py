"""Backend selection for training workers; real user battles still use Client."""

import os
from hashlib import blake2b
from pathlib import Path
from typing import Literal, cast

BattleBackend = Literal["local", "websocket"]
BACKEND_ENV = "AI_CIF_BATTLE_BACKEND"


def battle_backend() -> BattleBackend:
    value = os.environ.get(BACKEND_ENV, "websocket")
    if value not in ("local", "websocket"):
        raise ValueError(f"Unknown battle backend: {value!r}")
    return cast(BattleBackend, value)


def engine_seed(*parts: object) -> int:
    """Stable independent seed, within the Node JSON safe integer range."""
    payload = repr(parts).encode()
    return int.from_bytes(blake2b(payload, digest_size=8).digest(), "big") & (
        (1 << 53) - 1
    )


def bind_run_backend(marker: Path, *, existing: bool) -> None:
    """Prevent local/server results from being silently combined on resume."""
    backend = battle_backend()
    if marker.is_file():
        previous = marker.read_text().strip()
    elif existing:
        previous = "websocket"  # legacy runs always used WebSocket
    else:
        previous = backend
    if previous != backend:
        raise RuntimeError(
            f"Run uses {previous!r}, requested {backend!r}: {marker}. "
            "Choose a new output path or use the original backend."
        )
    if not marker.exists():
        marker.parent.mkdir(parents=True, exist_ok=True)
        with marker.open("x") as file:
            file.write(backend + "\n")
