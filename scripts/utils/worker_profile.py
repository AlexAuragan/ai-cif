"""Worker-process profiling hooks for stage-4 rollouts.

Installed only when ``scripts/training_v2/00_profile.py`` wraps the worker
pool's initializer. Each rollout worker accumulates timings for the
operations inside ``collect_trajectories_multiprocess`` and writes them next
to the worker's ``.pt`` result file as ``<name>.profile.json``. The main
process reads and removes those files after each collect call.

Nothing here is imported by training code, so normal runs are unaffected.
"""

from __future__ import annotations

import functools
import json
from contextvars import ContextVar
from pathlib import Path
from time import perf_counter
from typing import Any

PROFILE_SUFFIX = ".profile.json"

_side: ContextVar[str] = ContextVar("worker_profile_side", default="other")

_current: WorkerProfiler | None = None
_initializer_seconds: float | None = None
_initializer_reported = False
_installed = False


class WorkerProfiler:
    """Accumulate ``event -> [count, total_seconds]`` for one worker call."""

    def __init__(self) -> None:
        self.events: dict[str, list[float]] = {}

    def record(
        self,
        event: str,
        seconds: float,
        *,
        side: str | None = None,
        scoped: bool = False,
    ) -> None:
        if side is None and scoped:
            side = _side.get()
        name = f"worker.{side}.{event}" if side else f"worker.{event}"
        entry = self.events.get(name)
        if entry is None:
            self.events[name] = [1, seconds]
        else:
            entry[0] += 1
            entry[1] += seconds


def _add_derived_events(aggregated: dict[str, list[float]]) -> None:
    """Add residual action-masking time for each policy side."""
    for side in ("actor", "opponent"):
        select = aggregated.get(f"worker.{side}.select_total")
        if select is None:
            continue
        parts = ["public_features", "public_tensorize", "infer_total"]
        if side == "actor":
            parts.extend(("oracle_features", "oracle_tensorize"))
        accounted = sum(
            aggregated.get(f"worker.{side}.{part}", [0, 0.0])[1]
            for part in parts
        )
        residual = max(0.0, select[1] - accounted)
        aggregated[f"worker.{side}.action_masking"] = [select[0], residual]


def read_and_remove_profiles(
    directory: Path, phase_id: int
) -> dict[str, tuple[int, float]]:
    """Merge and delete the profile files for one rollout phase."""
    pattern = f"phase_{phase_id:05d}_worker_*.profile.json"
    aggregated: dict[str, list[float]] = {}

    for path in sorted(Path(directory).glob(pattern)):
        try:
            raw = path.read_text(encoding="utf-8")
        except OSError:
            raw = None
        finally:
            path.unlink(missing_ok=True)
        if raw is None:
            continue
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            continue
        for event, values in data.items():
            count = int(values[0])
            seconds = float(values[1])
            entry = aggregated.get(event)
            if entry is None:
                aggregated[event] = [count, seconds]
            else:
                entry[0] += count
                entry[1] += seconds

    _add_derived_events(aggregated)
    return {
        event: (int(values[0]), float(values[1]))
        for event, values in aggregated.items()
    }


def _wrap_function(
    target: Any, name: str, event: str, *, scoped: bool = False
) -> None:
    original = getattr(target, name, None)
    if original is None or getattr(original, "_worker_profile_wrapped", False):
        return

    @functools.wraps(original)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        profiler = _current
        if profiler is None:
            return original(*args, **kwargs)
        start = perf_counter()
        try:
            return original(*args, **kwargs)
        finally:
            profiler.record(event, perf_counter() - start, scoped=scoped)

    wrapper._worker_profile_wrapped = True  # type: ignore[attr-defined]
    setattr(target, name, wrapper)


def _wrap_async(
    target: Any,
    name: str,
    event: str,
    *,
    scoped: bool = False,
    per_op: bool = False,
) -> None:
    original = getattr(target, name, None)
    if original is None or getattr(original, "_worker_profile_wrapped", False):
        return

    @functools.wraps(original)
    async def wrapper(*args: Any, **kwargs: Any) -> Any:
        profiler = _current
        if profiler is None:
            return await original(*args, **kwargs)
        start = perf_counter()
        try:
            return await original(*args, **kwargs)
        finally:
            elapsed = perf_counter() - start
            profiler.record(event, elapsed, scoped=scoped)
            if per_op:
                op = str(kwargs.get("op", "other"))
                profiler.record(f"{event}.{op}", elapsed)

    wrapper._worker_profile_wrapped = True  # type: ignore[attr-defined]
    setattr(target, name, wrapper)


def _wrap_select(target: Any, name: str, side: str) -> None:
    original = getattr(target, name, None)
    if original is None or getattr(original, "_worker_profile_wrapped", False):
        return

    @functools.wraps(original)
    async def wrapper(*args: Any, **kwargs: Any) -> Any:
        profiler = _current
        if profiler is None:
            return await original(*args, **kwargs)
        token = _side.set(side)
        start = perf_counter()
        try:
            return await original(*args, **kwargs)
        finally:
            profiler.record("select_total", perf_counter() - start, side=side)
            _side.reset(token)

    wrapper._worker_profile_wrapped = True  # type: ignore[attr-defined]
    setattr(target, name, wrapper)


def _wrap_make_remote_infer(train_population: Any) -> None:
    original = getattr(train_population, "make_remote_infer", None)
    if original is None or getattr(original, "_worker_profile_wrapped", False):
        return
    from scripts.utils.gpu import WorkerInferenceStats

    @functools.wraps(original)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        if _current is None:
            return original(*args, **kwargs)
        local_stats = WorkerInferenceStats()
        kwargs["stats"] = local_stats
        inner = original(*args, **kwargs)

        @functools.wraps(inner)
        async def infer(observation: Any) -> Any:
            profiler = _current
            if profiler is None:
                return await inner(observation)
            requests_before = local_stats.requests
            shared_before = local_stats.shared_write_seconds
            queue_before = local_stats.queue_put_seconds
            wait_before = local_stats.response_wait_seconds
            start = perf_counter()
            try:
                return await inner(observation)
            finally:
                elapsed = perf_counter() - start
                profiler.record("infer_total", elapsed, scoped=True)
                if local_stats.requests > requests_before:
                    profiler.record(
                        "infer_shared_write",
                        local_stats.shared_write_seconds - shared_before,
                        scoped=True,
                    )
                    profiler.record(
                        "infer_queue_put",
                        local_stats.queue_put_seconds - queue_before,
                        scoped=True,
                    )
                    profiler.record(
                        "infer_response_wait",
                        local_stats.response_wait_seconds - wait_before,
                        scoped=True,
                    )

        return infer

    wrapper._worker_profile_wrapped = True  # type: ignore[attr-defined]
    train_population.make_remote_infer = wrapper


def _wrap_rollout_worker(train_population: Any) -> None:
    original = getattr(train_population, "_rollout_worker_async", None)
    if original is None or getattr(original, "_worker_profile_wrapped", False):
        return

    @functools.wraps(original)
    async def wrapper(*args: Any, **kwargs: Any) -> Any:
        global _current, _initializer_reported
        profiler = WorkerProfiler()
        if _initializer_seconds is not None and not _initializer_reported:
            profiler.record("initializer", _initializer_seconds)
            _initializer_reported = True
        previous = _current
        _current = profiler
        start = perf_counter()
        output_path = kwargs.get("output_path")
        try:
            return await original(*args, **kwargs)
        finally:
            profiler.record("rollout_total", perf_counter() - start)
            _current = previous
            if output_path is not None:
                path = Path(str(output_path) + PROFILE_SUFFIX)
                try:
                    path.write_text(
                        json.dumps(profiler.events), encoding="utf-8"
                    )
                except OSError:
                    pass

    wrapper._worker_profile_wrapped = True  # type: ignore[attr-defined]
    train_population._rollout_worker_async = wrapper


def install_worker_profiler() -> None:
    """Install wrappers in the current (worker) process; idempotent."""
    global _installed
    if _installed:
        return
    _installed = True

    from showdown_sdk.classes.parser.parser import Parser
    from showdown_sdk.local_simulator import runner

    import ai_cif.inference.combat_handler as inference_handler
    import ai_cif.training.combat_handler as training_handler
    from ai_cif.vectorization import tensorizer
    from scripts import train_population
    from scripts.utils import battles

    _wrap_rollout_worker(train_population)
    _wrap_make_remote_infer(train_population)

    _wrap_function(
        inference_handler, "battle_to_features", "public_features", scoped=True
    )
    _wrap_function(
        battles, "oracle_battle_to_features", "oracle_features", scoped=True
    )
    _wrap_function(
        training_handler,
        "oracle_battle_to_features",
        "oracle_features",
        scoped=True,
    )
    _wrap_function(
        tensorizer.BattleTensorizer,
        "tensorize",
        "public_tensorize",
        scoped=True,
    )
    _wrap_function(
        tensorizer.BattleTensorizer,
        "tensorize_oracle_from_public",
        "oracle_tensorize",
        scoped=True,
    )

    _wrap_select(
        battles.SeededAsyncTrainingCombatHandler,
        "async_select_top_actions",
        "actor",
    )
    _wrap_select(
        inference_handler.AsyncNeuralCombatHandler,
        "async_select_top_actions",
        "opponent",
    )

    _wrap_function(Parser, "handle_line", "protocol_parse")
    _wrap_function(runner, "apply_battle_event", "state_update")
    _wrap_function(getattr(runner, "_Player", None), "feed", "battle_feed")

    _wrap_async(runner.LocalSimulator, "_rpc", "node_rpc", per_op=True)
    _wrap_async(runner.LocalSimulator, "run_battle", "sim_run_battle")
    _wrap_async(runner.LocalSimulator, "__aenter__", "simulator_startup")
    _wrap_async(battles.BattlePair, "run", "battle_total")


def _composed_initializer(initializer: Any, initargs: tuple[Any, ...]) -> None:
    """Run the upstream initializer, then install worker profiling."""
    global _initializer_seconds
    start = perf_counter()
    initializer(*initargs)
    _initializer_seconds = perf_counter() - start
    install_worker_profiler()
