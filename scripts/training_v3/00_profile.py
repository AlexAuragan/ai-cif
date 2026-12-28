"""Profile every step of a bounded stage-4 population training run.

Runs the real stage-4 adapter in-process for a tiny number of PPO updates and
records durations for setup, rollouts, PPO internals, checkpoint saves,
evaluation and checkpoint serialization. Spawned rollout workers are also
instrumented so operations inside collect_trajectories_multiprocess are
reported. Outputs per-event and per-step CSVs plus a printed summary. Use
--cprofile for a function-level Python profile.
"""

from __future__ import annotations

import argparse
import csv
import functools
import importlib.util
import json
import os
import shutil
import statistics
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

BENCHMARK_SCRIPT = ROOT / "scripts" / "training_v3" / "00_benchmark.py"
STAGE4_SCRIPT = ROOT / "scripts" / "training_v3" / "04_train_population.py"
INITIAL_STEP = 1000

USAGE_FIELDS = [
    "cpu_tree_cores",
    "cpu_tree_percent",
    "cpu_system_percent",
    "gpu_busy_mean_percent",
    "gpu_busy_max_percent",
    "gpu_vram_used_mean_mb",
    "gpu_vram_used_max_mb",
    "gpu_vram_total_mb",
]

EVENT_FIELDS = [
    "event",
    "seconds",
    "phase",
    "phase_id",
    "member_index",
    "round_start",
    "target_step",
    "population_step",
    *USAGE_FIELDS,
]

WORKER_EVENT_FIELDS = [
    "event",
    "calls",
    "total_seconds",
    "mean_ms",
    "share_percent",
    "phase",
    "phase_id",
    "member_index",
    "round_start",
    "target_step",
    "population_step",
]

STEP_FIELDS = [
    "member_index",
    "population_step",
    "ppo_updates_total",
    "recovery",
    "rollout_seconds",
    "ppo_seconds",
    "step_seconds",
    "overhead_seconds",
    "battles",
    "decisions",
    "gpu_requests",
    "gpu_batches",
    "gpu_mean_batch_size",
    "gpu_max_batch_size",
    "gpu_batch_wait_seconds",
    "gpu_gather_seconds",
    "gpu_inference_seconds",
    "gpu_dispatch_seconds",
    "policy_loss",
    "value_loss",
    "entropy",
    "total_loss",
    "approx_kl",
    "max_approx_kl",
    "kl_ratio",
    "clip_fraction",
    "early_stop",
    *USAGE_FIELDS,
    "torch_allocated_mb",
    "torch_reserved_mb",
    "torch_max_allocated_mb",
    "torch_total_mb",
]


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
            "Profile a bounded stage-4 population PPO run: setup, rollouts, "
            "PPO internals, checkpoint saves and evaluation. Requires "
            "CUDA/ROCm and the local SDK engine like stage 4."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help=(
            "Directory for events.csv, steps.csv, summary.txt and run_info.json "
            "(default: benchmarks/profile_<timestamp> under the repo root)"
        ),
    )
    parser.add_argument(
        "--initial-weights",
        type=Path,
        help=(
            "Optional compatible V2 checkpoint. Default: "
            "checkpoints/critic-warmup/critic.pt if present, otherwise a "
            "random checkpoint is created for timing"
        ),
    )
    parser.add_argument("--population-size", type=positive_int, default=2)
    parser.add_argument(
        "--iterations",
        type=positive_int,
        default=2,
        help=(
            "PPO updates per member (default: 2). Sets steps-per-round and "
            "last-step = 1000 + iterations"
        ),
    )
    parser.add_argument("--population-schedule", help="Forwarded to stage 4")
    parser.add_argument("--historical-pool-size", type=positive_int, default=1)
    parser.add_argument(
        "--max-recovery-blocks", type=nonnegative_int, default=0
    )
    parser.add_argument("--eval-history-limit", type=nonnegative_int, default=0)
    parser.add_argument(
        "--eval-battles-per-opponent", type=positive_int, default=1
    )
    parser.add_argument("--eval-battle-lanes", type=positive_int, default=1)
    parser.add_argument(
        "--usage-sample-ms",
        type=positive_int,
        default=100,
        help=(
            "GPU utilization sampling interval in milliseconds (default: 100)"
        ),
    )
    parser.add_argument(
        "--gpu-sysfs",
        type=Path,
        help=(
            "AMD GPU sysfs device directory containing gpu_busy_percent and "
            "mem_info_vram_used (auto-detected by default)"
        ),
    )
    parser.add_argument("--set-training", nargs="*", default=[])
    parser.add_argument("--set-ppo", nargs="*", default=[])
    parser.add_argument("--set-reward", nargs="*", default=[])
    parser.add_argument("--set-running", nargs="*", default=[])
    parser.add_argument("--set-model", nargs="*", default=[])
    parser.add_argument(
        "--backend",
        choices=("local", "websocket"),
        default="local",
        help="Battle backend (default: local)",
    )
    parser.add_argument(
        "--keep-checkpoints",
        action="store_true",
        help="Keep per-trial model checkpoints (default: remove)",
    )
    parser.add_argument(
        "--cprofile",
        action="store_true",
        help="Also collect a cProfile function-level profile",
    )
    return parser.parse_args()


def _load_module(name: str, path: Path, module_name: str) -> Any:
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"Cannot load {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class UsageSnapshot:
    __slots__ = (
        "gpu_busy_percent",
        "gpu_memory_total_mb",
        "gpu_memory_used_mb",
        "system_idle_jiffies",
        "system_total_jiffies",
        "timestamp",
        "tree_cpu_seconds",
    )

    def __init__(
        self,
        timestamp: float,
        tree_cpu_seconds: float,
        system_total_jiffies: float,
        system_idle_jiffies: float,
        gpu_busy_percent: float | None,
        gpu_memory_used_mb: float | None,
        gpu_memory_total_mb: float | None,
    ) -> None:
        self.timestamp = timestamp
        self.tree_cpu_seconds = tree_cpu_seconds
        self.system_total_jiffies = system_total_jiffies
        self.system_idle_jiffies = system_idle_jiffies
        self.gpu_busy_percent = gpu_busy_percent
        self.gpu_memory_used_mb = gpu_memory_used_mb
        self.gpu_memory_total_mb = gpu_memory_total_mb


class GpuSample:
    __slots__ = ("busy_percent", "memory_used_mb", "timestamp")

    def __init__(
        self,
        timestamp: float,
        busy_percent: float | None,
        memory_used_mb: float | None,
    ) -> None:
        self.timestamp = timestamp
        self.busy_percent = busy_percent
        self.memory_used_mb = memory_used_mb


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return None


def _discover_gpu_dir() -> Path | None:
    for busy_path in sorted(
        Path("/sys/class/drm").glob("card*/device/gpu_busy_percent")
    ):
        return busy_path.parent
    return None


def _read_gpu_values(
    gpu_dir: Path | None,
) -> tuple[float | None, float | None, float | None]:
    if gpu_dir is None:
        return None, None, None
    busy_text = _read_text(gpu_dir / "gpu_busy_percent")
    used_text = _read_text(gpu_dir / "mem_info_vram_used")
    total_text = _read_text(gpu_dir / "mem_info_vram_total")
    try:
        busy = float(busy_text.strip()) if busy_text else None
    except ValueError:
        busy = None
    try:
        used = float(used_text.strip()) / (1024 * 1024) if used_text else None
    except ValueError:
        used = None
    try:
        total = (
            float(total_text.strip()) / (1024 * 1024) if total_text else None
        )
    except ValueError:
        total = None
    return busy, used, total


def _system_cpu_jiffies() -> tuple[float, float]:
    text = _read_text(Path("/proc/stat"))
    if text is None:
        return 0.0, 0.0
    first = text.splitlines()[0].split()
    try:
        values = [int(part) for part in first[1:9]]
    except ValueError:
        return 0.0, 0.0
    if len(values) < 5:
        return 0.0, 0.0
    return float(sum(values)), float(values[3] + values[4])


def _process_tree_pids(root_pid: int) -> list[int]:
    pids: list[int] = []
    seen: set[int] = set()
    stack = [root_pid]
    while stack:
        pid = stack.pop()
        if pid in seen:
            continue
        seen.add(pid)
        pids.append(pid)
        text = _read_text(Path(f"/proc/{pid}/task/{pid}/children"))
        if text is None:
            continue
        for token in text.split():
            try:
                child = int(token)
            except ValueError:
                continue
            if child not in seen:
                stack.append(child)
    return pids


def _pid_cpu_ticks(pid: int) -> int:
    text = _read_text(Path(f"/proc/{pid}/stat"))
    if text is None:
        return 0
    closing = text.rfind(")")
    if closing < 0:
        return 0
    fields = text[closing + 2 :].split()
    if len(fields) < 13:
        return 0
    try:
        return int(fields[11]) + int(fields[12])
    except ValueError:
        return 0


def _torch_memory_metrics() -> dict[str, float | None]:
    fields: dict[str, float | None] = {
        "torch_allocated_mb": None,
        "torch_reserved_mb": None,
        "torch_max_allocated_mb": None,
        "torch_total_mb": None,
    }
    try:
        import torch
    except ImportError:
        return fields
    if not torch.cuda.is_available():
        return fields
    megabyte = 1024 * 1024
    try:
        device = torch.cuda.current_device()
        fields.update(
            {
                "torch_allocated_mb": round(
                    torch.cuda.memory_allocated(device) / megabyte, 2
                ),
                "torch_reserved_mb": round(
                    torch.cuda.memory_reserved(device) / megabyte, 2
                ),
                "torch_max_allocated_mb": round(
                    torch.cuda.max_memory_allocated(device) / megabyte, 2
                ),
                "torch_total_mb": round(
                    torch.cuda.get_device_properties(device).total_memory
                    / megabyte,
                    2,
                ),
            }
        )
    except RuntimeError, AssertionError:
        return fields
    return fields


class UsageMonitor:
    def __init__(
        self, *, sample_interval_ms: int, gpu_sysfs: Path | None = None
    ) -> None:
        self.interval = sample_interval_ms / 1000.0
        self.gpu_dir = gpu_sysfs or _discover_gpu_dir()
        if self.gpu_dir is not None and not self.gpu_dir.is_dir():
            self.gpu_dir = None
        self.cpu_count = os.cpu_count() or 1
        try:
            self.clk_tck = os.sysconf("SC_CLK_TCK")
        except ValueError, OSError:
            self.clk_tck = 100
        self._gpu_samples: list[GpuSample] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self.interval <= 0:
            return
        self._thread = threading.Thread(
            target=self._run, name="profile-usage", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(1.0, self.interval * 5))
            self._thread = None

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            busy, used, _ = _read_gpu_values(self.gpu_dir)
            with self._lock:
                self._gpu_samples.append(
                    GpuSample(time.perf_counter(), busy, used)
                )

    def snapshot(self) -> UsageSnapshot:
        total, idle = _system_cpu_jiffies()
        busy, used, vram_total = _read_gpu_values(self.gpu_dir)
        ticks = sum(
            _pid_cpu_ticks(pid) for pid in _process_tree_pids(os.getpid())
        )
        return UsageSnapshot(
            time.perf_counter(),
            ticks / self.clk_tck,
            total,
            idle,
            busy,
            used,
            vram_total,
        )

    def metrics_between(
        self, start: UsageSnapshot, end: UsageSnapshot
    ) -> dict[str, float | None]:
        wall = max(end.timestamp - start.timestamp, 1e-9)
        tree_delta = max(0.0, end.tree_cpu_seconds - start.tree_cpu_seconds)
        cpu_cores = tree_delta / wall
        cpu_tree_percent = 100.0 * cpu_cores / self.cpu_count
        total_delta = end.system_total_jiffies - start.system_total_jiffies
        idle_delta = end.system_idle_jiffies - start.system_idle_jiffies
        cpu_system_percent = (
            100.0 * (1.0 - idle_delta / total_delta)
            if total_delta > 0
            else None
        )
        with self._lock:
            samples = [
                sample
                for sample in self._gpu_samples
                if start.timestamp <= sample.timestamp <= end.timestamp
            ]
        busy_values = [
            sample.busy_percent
            for sample in samples
            if sample.busy_percent is not None
        ]
        if not busy_values:
            busy_values = [
                value
                for value in (start.gpu_busy_percent, end.gpu_busy_percent)
                if value is not None
            ]
        memory_values = [
            sample.memory_used_mb
            for sample in samples
            if sample.memory_used_mb is not None
        ]
        if not memory_values:
            memory_values = [
                value
                for value in (start.gpu_memory_used_mb, end.gpu_memory_used_mb)
                if value is not None
            ]
        return {
            "cpu_tree_cores": round(cpu_cores, 4),
            "cpu_tree_percent": round(max(0.0, cpu_tree_percent), 2),
            "cpu_system_percent": (
                None
                if cpu_system_percent is None
                else round(max(0.0, cpu_system_percent), 2)
            ),
            "gpu_busy_mean_percent": (
                round(statistics.fmean(busy_values), 2) if busy_values else None
            ),
            "gpu_busy_max_percent": (
                round(max(busy_values), 2) if busy_values else None
            ),
            "gpu_vram_used_mean_mb": (
                round(statistics.fmean(memory_values), 2)
                if memory_values
                else None
            ),
            "gpu_vram_used_max_mb": (
                round(max(memory_values), 2) if memory_values else None
            ),
            "gpu_vram_total_mb": (
                round(end.gpu_memory_total_mb, 2)
                if end.gpu_memory_total_mb is not None
                else None
            ),
        }


class Profile:
    def __init__(self, usage: UsageMonitor) -> None:
        self.usage = usage
        self.events: list[dict[str, Any]] = []
        self.worker_events: list[dict[str, Any]] = []
        self.steps: list[dict[str, Any]] = []
        self._context_stack: list[dict[str, Any]] = []
        self._pending_step_start: UsageSnapshot | None = None

    def mark_step_start(self, snapshot: UsageSnapshot) -> None:
        self._pending_step_start = snapshot

    def push(self, context: dict[str, Any]) -> None:
        self._context_stack.append(context)

    def pop(self) -> None:
        self._context_stack.pop()

    def context(self) -> dict[str, Any]:
        merged: dict[str, Any] = {}
        for context in self._context_stack:
            merged.update(context)
        return merged

    def record(
        self, event: str, seconds: float, details: dict[str, Any] | None
    ) -> None:
        row: dict[str, Any] = {field: "" for field in EVENT_FIELDS}
        row.update(self.context())
        if details:
            row.update(
                {
                    key: value
                    for key, value in details.items()
                    if value is not None
                }
            )
        row["event"] = event
        row["seconds"] = round(seconds, 6)
        self.events.append(row)

    def record_step(self, kwargs: dict[str, Any]) -> None:
        trajectories = kwargs["trajectories"]
        stats = kwargs["rollout_inference_stats"]
        metrics = kwargs["metrics"]
        progress = kwargs["progress"]
        end_snapshot = self.usage.snapshot()
        start_snapshot = self._pending_step_start or end_snapshot
        self._pending_step_start = None
        row: dict[str, Any] = {
            "member_index": kwargs["member_index"],
            "population_step": kwargs["population_step"],
            "ppo_updates_total": progress.ppo_updates_total,
            "recovery": int(bool(kwargs["recovery"])),
            "rollout_seconds": kwargs["rollout_seconds"],
            "ppo_seconds": kwargs["ppo_seconds"],
            "step_seconds": kwargs["step_seconds"],
            "overhead_seconds": kwargs["overhead_seconds"],
            "battles": trajectories.battle_count,
            "decisions": trajectories.decision_count,
            "gpu_requests": stats.requests,
            "gpu_batches": stats.batches,
            "gpu_mean_batch_size": stats.mean_batch_size,
            "gpu_max_batch_size": stats.max_batch_size,
            "gpu_batch_wait_seconds": stats.total_batch_wait_seconds,
            "gpu_gather_seconds": stats.total_gather_seconds,
            "gpu_inference_seconds": stats.total_inference_seconds,
            "gpu_dispatch_seconds": stats.total_dispatch_seconds,
            "policy_loss": metrics.policy_loss,
            "value_loss": metrics.value_loss,
            "entropy": metrics.entropy,
            "total_loss": metrics.total_loss,
            "approx_kl": metrics.approx_kl,
            "max_approx_kl": metrics.max_approx_kl,
            "kl_ratio": metrics.kl_ratio,
            "clip_fraction": metrics.clip_fraction,
            "early_stop": int(bool(metrics.early_stop)),
        }
        row.update(self.usage.metrics_between(start_snapshot, end_snapshot))
        row.update(_torch_memory_metrics())
        self.steps.append(row)


def _details_from_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "phase_id",
        "population_step",
        "member_index",
        "round_start",
        "target_step",
        "log_prefix",
    )
    return {key: kwargs[key] for key in keys if key in kwargs}


def _wrap_sync(
    profiler: Profile,
    module: Any,
    name: str,
    label: str | None = None,
    *,
    mark_step_start: bool = False,
) -> None:
    original = getattr(module, name, None)
    if original is None:
        return

    @functools.wraps(original)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        start_usage = profiler.usage.snapshot()
        if mark_step_start:
            profiler.mark_step_start(start_usage)
        start = time.perf_counter()
        try:
            return original(*args, **kwargs)
        finally:
            elapsed = time.perf_counter() - start
            end_usage = profiler.usage.snapshot()
            details = _details_from_kwargs(kwargs)
            details.update(
                profiler.usage.metrics_between(start_usage, end_usage)
            )
            profiler.record(
                label or f"{module.__name__}.{name}", elapsed, details
            )

    setattr(module, name, wrapper)


def _wrap_async(
    profiler: Profile,
    module: Any,
    name: str,
    label: str | None = None,
    context_builder: Any = None,
) -> None:
    original = getattr(module, name, None)
    if original is None:
        return

    @functools.wraps(original)
    async def wrapper(*args: Any, **kwargs: Any) -> Any:
        context = context_builder(kwargs) if context_builder else None
        if context:
            profiler.push(context)
        start_usage = profiler.usage.snapshot()
        start = time.perf_counter()
        try:
            return await original(*args, **kwargs)
        finally:
            elapsed = time.perf_counter() - start
            end_usage = profiler.usage.snapshot()
            details = _details_from_kwargs(kwargs)
            details.update(
                profiler.usage.metrics_between(start_usage, end_usage)
            )
            profiler.record(
                label or f"{module.__name__}.{name}", elapsed, details
            )
            if context:
                profiler.pop()

    setattr(module, name, wrapper)


def _record_worker_profiles(profiler: Profile, kwargs: dict[str, Any]) -> None:
    directory = kwargs.get("temporary_directory")
    phase_id = kwargs.get("phase_id")
    if directory is None or phase_id is None:
        return

    from scripts.utils import worker_profile

    aggregated = worker_profile.read_and_remove_profiles(
        Path(directory), int(phase_id)
    )
    if not aggregated:
        return

    context = profiler.context()
    context.update(_details_from_kwargs(kwargs))
    total_rollout = aggregated.get("worker.rollout_total", (0, 0.0))[1]

    for event, (calls, seconds) in sorted(
        aggregated.items(), key=lambda item: item[1][1], reverse=True
    ):
        row: dict[str, Any] = {field: "" for field in WORKER_EVENT_FIELDS}
        for field in WORKER_EVENT_FIELDS:
            if field in context:
                row[field] = context[field]
        row["event"] = event
        row["calls"] = calls
        row["total_seconds"] = round(seconds, 6)
        row["mean_ms"] = round(1000.0 * seconds / calls, 3) if calls else None
        row["share_percent"] = (
            round(100.0 * seconds / total_rollout, 2)
            if total_rollout > 0
            else None
        )
        profiler.worker_events.append(row)


def _wrap_collect(profiler: Profile, upstream: Any) -> None:
    original = getattr(upstream, "collect_trajectories_multiprocess", None)
    if original is None:
        return

    @functools.wraps(original)
    async def wrapper(*args: Any, **kwargs: Any) -> Any:
        start_usage = profiler.usage.snapshot()
        start = time.perf_counter()
        try:
            return await original(*args, **kwargs)
        finally:
            elapsed = time.perf_counter() - start
            end_usage = profiler.usage.snapshot()
            details = _details_from_kwargs(kwargs)
            details.update(
                profiler.usage.metrics_between(start_usage, end_usage)
            )
            profiler.record(
                "train_population.collect_trajectories_multiprocess",
                elapsed,
                details,
            )
            _record_worker_profiles(profiler, kwargs)

    upstream.collect_trajectories_multiprocess = wrapper


def _instrument_process_pool(upstream: Any) -> None:
    from scripts.utils import worker_profile

    original = upstream.ProcessPoolExecutor

    class InstrumentedProcessPoolExecutor(original):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            initializer = kwargs.get("initializer")
            if initializer is not None:
                initargs = tuple(kwargs.get("initargs") or ())
                kwargs["initializer"] = worker_profile._composed_initializer
                kwargs["initargs"] = (initializer, initargs)
            super().__init__(*args, **kwargs)

    upstream.ProcessPoolExecutor = InstrumentedProcessPoolExecutor


def _instrument(upstream: Any, ppo_module: Any, usage: UsageMonitor) -> Profile:
    profiler = Profile(usage)

    _wrap_async(
        profiler,
        upstream,
        "run_population",
        "train_population.run_population",
        lambda kwargs: {"phase": "population"},
    )
    _wrap_async(
        profiler,
        upstream,
        "train_member_block",
        "train_population.train_member_block",
        lambda kwargs: {
            "phase": "train",
            "member_index": kwargs.get("member_index"),
            "round_start": kwargs.get("round_start"),
            "target_step": kwargs.get("target_step"),
        },
    )
    _wrap_async(
        profiler,
        upstream,
        "train_member_recovery_updates",
        "train_population.train_member_recovery_updates",
        lambda kwargs: {
            "phase": "recovery",
            "member_index": kwargs.get("member_index"),
            "round_start": kwargs.get("round_start"),
            "population_step": kwargs.get("population_step"),
        },
    )
    _wrap_async(
        profiler,
        upstream,
        "evaluate_member_at_step",
        "train_population.evaluate_member_at_step",
        lambda kwargs: {
            "phase": kwargs.get("log_prefix", "eval"),
            "member_index": kwargs.get("member_index"),
            "population_step": kwargs.get("population_step"),
        },
    )
    _wrap_collect(profiler, upstream)
    _wrap_sync(profiler, upstream, "validate_population_config")
    _wrap_sync(profiler, upstream, "load_population_state")
    _wrap_sync(profiler, upstream, "save_population_state")
    _wrap_sync(profiler, upstream, "load_active_member")
    _wrap_sync(profiler, upstream, "make_historical_pool")
    _wrap_sync(profiler, upstream, "load_frozen_opponents")
    _wrap_sync(profiler, upstream, "load_historical_opponents")
    _wrap_sync(
        profiler, upstream, "make_opponent_schedule", mark_step_start=True
    )
    _wrap_sync(profiler, upstream, "save_member_checkpoint")
    _wrap_sync(profiler, upstream, "save_checkpoint", "model.save_checkpoint")
    _wrap_sync(profiler, upstream, "make_evaluation_opponent_schedule")
    _wrap_sync(profiler, upstream, "ensure_population_growth")
    _wrap_sync(profiler, upstream, "ppo_update", "ppo.ppo_update")
    _wrap_sync(profiler, ppo_module, "_rollout_old_values")
    _wrap_sync(profiler, ppo_module, "compute_gae")

    original_log_data = upstream._training_log_data

    @functools.wraps(original_log_data)
    def log_data_wrapper(*args: Any, **kwargs: Any) -> Any:
        start_usage = profiler.usage.snapshot()
        start = time.perf_counter()
        result = original_log_data(*args, **kwargs)
        elapsed = time.perf_counter() - start
        end_usage = profiler.usage.snapshot()
        details = _details_from_kwargs(kwargs)
        details.update(profiler.usage.metrics_between(start_usage, end_usage))
        profiler.record("train_population._training_log_data", elapsed, details)
        profiler.record_step(kwargs)
        return result

    upstream._training_log_data = log_data_wrapper
    _instrument_process_pool(upstream)
    return profiler


def _write_csv(
    path: Path, fields: list[str], rows: list[dict[str, Any]]
) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=fields, extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(rows)


def _fmt(value: Any, digits: int = 1) -> str:
    if isinstance(value, (int, float)):
        return f"{value:.{digits}f}"
    return "n/a"


def _mean_text(values: list[float], digits: int = 1) -> str:
    if not values:
        return "n/a"
    return f"{statistics.fmean(values):.{digits}f}"


def _summary_lines(profiler: Profile) -> list[str]:
    by_event: dict[str, list[float]] = defaultdict(list)
    event_usage: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    usage_keys = (
        "cpu_tree_cores",
        "cpu_tree_percent",
        "cpu_system_percent",
        "gpu_busy_mean_percent",
        "gpu_busy_max_percent",
    )
    for event in profiler.events:
        name = event["event"]
        by_event[name].append(float(event["seconds"]))
        for field in usage_keys:
            value = event.get(field)
            if isinstance(value, (int, float)):
                event_usage[name][field].append(float(value))

    lines = []
    lines.append(
        "Event timings (nested events overlap; usage is mean per call):"
    )
    lines.append(
        f"{'event':<55} {'calls':>5} {'total_s':>10} "
        f"{'mean_s':>8} {'median_s':>9} {'max_s':>8} "
        f"{'cpu_cores':>9} {'cpu_tree%':>9} {'cpu_sys%':>8} "
        f"{'gpu%':>7} {'gpu_max%':>8}"
    )
    ranked = sorted(
        by_event.items(), key=lambda item: sum(item[1]), reverse=True
    )
    for event, values in ranked:
        usage = event_usage[event]
        lines.append(
            f"{event:<55} {len(values):>5} {sum(values):>10.4f} "
            f"{statistics.fmean(values):>8.3f} "
            f"{statistics.median(values):>9.3f} "
            f"{max(values):>8.3f} "
            f"{_mean_text(usage['cpu_tree_cores']):>9} "
            f"{_mean_text(usage['cpu_tree_percent']):>9} "
            f"{_mean_text(usage['cpu_system_percent']):>8} "
            f"{_mean_text(usage['gpu_busy_mean_percent']):>7} "
            f"{_mean_text(usage['gpu_busy_max_percent']):>8}"
        )

    if profiler.worker_events:
        lines.extend(_worker_summary_lines(profiler))

    lines.append("")
    lines.append("Per-step timings:")
    for step in profiler.steps:
        lines.append(
            f"member={step['member_index']} "
            f"step={step['population_step']} "
            f"ppo_updates={step['ppo_updates_total']} "
            f"recovery={step['recovery']} "
            f"total={step['step_seconds']:.2f}s "
            f"rollout={step['rollout_seconds']:.2f}s "
            f"ppo={step['ppo_seconds']:.2f}s "
            f"overhead={step['overhead_seconds']:.2f}s "
            f"gpu_wait={step['gpu_batch_wait_seconds']:.2f}s "
            f"gpu_gather={step['gpu_gather_seconds']:.2f}s "
            f"gpu_infer={step['gpu_inference_seconds']:.2f}s "
            f"gpu_dispatch={step['gpu_dispatch_seconds']:.2f}s "
            f"battles={step['battles']} decisions={step['decisions']} "
            f"cpu_cores={_fmt(step.get('cpu_tree_cores'), 2)} "
            f"cpu_tree={_fmt(step.get('cpu_tree_percent'))}% "
            f"cpu_sys={_fmt(step.get('cpu_system_percent'))}% "
            f"gpu={_fmt(step.get('gpu_busy_mean_percent'))}%"
            f"/{_fmt(step.get('gpu_busy_max_percent'))}% "
            f"vram={_fmt(step.get('gpu_vram_used_max_mb'), 0)}"
            f"/{_fmt(step.get('gpu_vram_total_mb'), 0)}MB "
            f"torch_alloc={_fmt(step.get('torch_allocated_mb'), 0)}MB"
        )
    return lines


def _worker_summary_lines(profiler: Profile) -> list[str]:
    by_event: dict[str, list[float]] = {}
    for row in profiler.worker_events:
        entry = by_event.setdefault(row["event"], [0, 0.0])
        entry[0] += int(row["calls"])
        entry[1] += float(row["total_seconds"])

    total_rollout = by_event.get("worker.rollout_total", [0, 0.0])[1]
    lines = [""]
    lines.append(
        "Worker-side timings (inside collect_trajectories_multiprocess, "
        "aggregated across workers; mean is per operation call):"
    )
    lines.append(
        f"{'event':<55} {'calls':>8} {'total_s':>10} "
        f"{'mean_ms':>9} {'share%':>8}"
    )
    for event, (calls, seconds) in sorted(
        by_event.items(), key=lambda item: item[1][1], reverse=True
    ):
        mean_ms = 1000.0 * seconds / calls if calls else 0.0
        share = 100.0 * seconds / total_rollout if total_rollout > 0 else 0.0
        lines.append(
            f"{event:<55} {int(calls):>8} {seconds:>10.3f} "
            f"{mean_ms:>9.3f} {share:>8.2f}"
        )
    lines.append(
        "note: worker.node_rpc combines Node simulator execution and "
        "Python<->Node IPC; worker.battle_feed is protocol parsing plus "
        "state updates; action_masking is derived as select_total minus "
        "vectorization and inference time."
    )
    return lines


def _write_reports(
    profiler: Profile, output_dir: Path, *, error: str | None
) -> None:
    _write_csv(output_dir / "events.csv", EVENT_FIELDS, profiler.events)
    _write_csv(
        output_dir / "worker_events.csv",
        WORKER_EVENT_FIELDS,
        profiler.worker_events,
    )
    _write_csv(output_dir / "steps.csv", STEP_FIELDS, profiler.steps)
    lines = _summary_lines(profiler)
    if error:
        lines = [f"Run failed: {error}", ""] + lines
    text = "\n".join(lines)
    (output_dir / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print()
    print(text)


def main() -> None:
    args = parse_args()
    if args.output_dir is None:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        output_dir = ROOT / "benchmarks" / f"profile_{stamp}"
    else:
        output_dir = root_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    work_dir = output_dir / "work"
    checkpoint_dir = work_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    benchmark = _load_module(
        "00_benchmark", BENCHMARK_SCRIPT, "training_v3_benchmark_profile"
    )
    initial_weights, random_initial = benchmark._preflight(args, output_dir)
    gpu_sysfs = (
        root_path(args.gpu_sysfs) if args.gpu_sysfs is not None else None
    )
    usage = UsageMonitor(
        sample_interval_ms=args.usage_sample_ms, gpu_sysfs=gpu_sysfs
    )
    info_args = SimpleNamespace(
        iterations=args.iterations,
        objective="profile",
        seed=42,
        backend=args.backend,
        trials=1,
    )
    run_info = benchmark._collect_run_info(
        info_args, initial_weights, random_initial
    )
    run_info.update(
        {
            "profile_population_size": args.population_size,
            "profile_population_schedule": args.population_schedule,
            "profile_iterations": args.iterations,
            "profile_gpu_sysfs": (
                str(usage.gpu_dir) if usage.gpu_dir is not None else None
            ),
            "profile_usage_sample_ms": args.usage_sample_ms,
            "profile_argv": sys.argv,
        }
    )
    (output_dir / "run_info.json").write_text(
        json.dumps(run_info, indent=2, default=str) + "\n", encoding="utf-8"
    )

    import ai_cif.training.ppo as ppo_module
    import scripts.train_population as upstream

    profiler = _instrument(upstream, ppo_module, usage)
    usage.start()

    wrapper = _load_module(
        "04_train_population", STAGE4_SCRIPT, "training_v3_profile_stage4"
    )
    prefix = "profile"
    wrapper_argv = [
        str(STAGE4_SCRIPT),
        "--population-prefix",
        prefix,
        "--initial-weights",
        str(initial_weights),
        "--population-size",
        str(args.population_size),
        "--steps-per-round",
        str(args.iterations),
        "--last-step",
        str(INITIAL_STEP + args.iterations),
        "--historical-pool-size",
        str(args.historical_pool_size),
        "--max-recovery-blocks",
        str(args.max_recovery_blocks),
        "--eval-history-limit",
        str(args.eval_history_limit),
        "--eval-battles-per-opponent",
        str(args.eval_battles_per_opponent),
        "--no-wandb",
        "--backend",
        args.backend,
    ]
    if args.population_schedule is not None:
        wrapper_argv.extend(("--population-schedule", args.population_schedule))
    for section in ("training", "ppo", "running", "reward", "model"):
        values = list(getattr(args, f"set_{section}"))
        if section == "running":
            values = [
                f"checkpoint_dir={checkpoint_dir}",
                f"eval_battle_lanes={args.eval_battle_lanes}",
                *values,
            ]
        wrapper_argv.append(f"--set-{section}")
        wrapper_argv.extend(values)

    cprofile = None
    error: str | None = None
    original_argv = sys.argv
    if args.cprofile:
        import cProfile

        cprofile = cProfile.Profile()
        cprofile.enable()
    try:
        sys.argv = wrapper_argv
        wrapper.main()
    except BaseException as exc:
        error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        sys.argv = original_argv
        usage.stop()
        if cprofile is not None:
            cprofile.disable()
            pstats_path = output_dir / "cprofile.pstats"
            cprofile.dump_stats(str(pstats_path))
            import pstats

            with (output_dir / "cprofile.txt").open(
                "w", encoding="utf-8"
            ) as handle:
                stats = pstats.Stats(cprofile, stream=handle).strip_dirs()
                stats.sort_stats("cumulative").print_stats(80)
                stats.sort_stats("tottime").print_stats(80)
        _write_reports(profiler, output_dir, error=error)
        if not args.keep_checkpoints:
            shutil.rmtree(work_dir, ignore_errors=True)
    print(f"Profile output: {output_dir}")


if __name__ == "__main__":
    main()
