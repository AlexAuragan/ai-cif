"""Atomic checkpoint / dataset persistence helpers."""

import os
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import BinaryIO

import torch


def _atomic_write(path: Path, writer: Callable[[BinaryIO], object]) -> None:
    """Write through a temporary sibling and atomically replace ``path``."""

    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    temporary = Path(temporary_name)

    try:
        with os.fdopen(descriptor, "wb") as handle:
            writer(handle)
            handle.flush()
            os.fsync(handle.fileno())

        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def atomic_save(payload, path: Path) -> None:
    """Atomically serialize a Torch payload to ``path``."""

    _atomic_write(path, lambda handle: torch.save(payload, handle))


def atomic_write_text(
    text: str, path: Path, *, encoding: str = "utf-8"
) -> None:
    """Atomically write text without exposing a partially written file."""

    _atomic_write(path, lambda handle: handle.write(text.encode(encoding)))
