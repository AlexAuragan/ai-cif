import io
import tempfile
import unittest
from concurrent.futures import Future
from contextlib import contextmanager, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch

import ai_cif.rl.manifest as manifest_module
from ai_cif.rl import dataset
from ai_cif.rl.manifest import (
    build_manifest,
    load_cached_manifest,
    next_battle_id,
)
from ai_cif.rl.storage import atomic_save, atomic_write_text


class InlinePool:
    def __init__(self, *args, **kwargs) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args) -> None:
        return None

    def submit(self, function, *args, **kwargs):
        future = Future()
        try:
            future.set_result(function(*args, **kwargs))
        except BaseException as error:  # noqa: BLE001 - propagate like ProcessPoolExecutor
            future.set_exception(error)
        return future

    def terminate_workers(self) -> None:
        pass


@contextmanager
def small_configuration(data_dir: Path, train_battles: int):
    values = {
        "DATA_DIR": data_dir,
        "SEMI_RANDOM_SHARES": [0.0],
        "TRAIN_BATTLES_PER_SHARE": train_battles,
        "VALIDATION_BATTLES_PER_SHARE": 0,
        "TRAIN_BATTLES": train_battles,
        "VALIDATION_BATTLES": 0,
        "SHARD_BATTLES": 1,
    }
    dataset_values = values | {"WORKERS": 1, "THREADS_PER_WORKER": 1}
    with (
        patch.multiple(manifest_module, **values),
        patch.multiple(dataset, **dataset_values),
    ):
        yield


class ManifestTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.data_dir = Path(self.temporary_directory.name)

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def test_training_load_rejects_partial_but_generation_can_resume(self):
        with small_configuration(self.data_dir, train_battles=1):
            manifest = build_manifest()
            dataset.save_manifest(manifest)

            with self.assertRaisesRegex(RuntimeError, "incomplete"):
                load_cached_manifest()

            resumed = load_cached_manifest(require_complete=False)
            self.assertEqual(resumed, manifest)

            name = "train_share_000_000000.pt"
            (self.data_dir / name).touch()
            manifest["train"] = [name]
            manifest["train_battles_per_share"] = 1
            manifest["train_battles"] = 1
            manifest["next_battle_id"] = 41
            dataset.save_manifest(manifest)

            self.assertEqual(load_cached_manifest(), manifest)
            with patch(
                "ai_cif.rl.manifest.torch.load",
                side_effect=AssertionError("shard scan was not skipped"),
            ):
                self.assertEqual(next_battle_id(manifest), 41)

    def test_complete_generation_skips_legacy_shard_scan(self):
        with small_configuration(self.data_dir, train_battles=1):
            name = "train_share_000_000000.pt"
            (self.data_dir / name).touch()
            manifest = build_manifest()
            del manifest["next_battle_id"]
            manifest["train"] = [name]
            manifest["train_battles_per_share"] = 1
            manifest["train_battles"] = 1
            dataset.save_manifest(manifest)

            with (
                patch(
                    "ai_cif.rl.dataset.next_battle_id",
                    side_effect=AssertionError("needless shard scan"),
                ),
                patch("ai_cif.rl.dataset.ProcessPoolExecutor", InlinePool),
                patch(
                    "ai_cif.rl.dataset.collect_shard",
                    side_effect=AssertionError(
                        "no battles should be collected"
                    ),
                ),
                redirect_stdout(io.StringIO()),
            ):
                dataset.generate_battles()

    def test_orphan_recovery_reserves_new_ids_without_live_battles(self):
        with small_configuration(self.data_dir, train_battles=2):
            manifest = build_manifest()
            manifest["next_battle_id"] = 8
            orphan_name = "train_share_000_000000.pt"
            torch.save(
                {"battle_ids": torch.tensor([7]), "labels": torch.tensor([0])},
                self.data_dir / orphan_name,
            )
            dataset.save_manifest(manifest)
            assigned_ids = []

            def fake_collect(job):
                assigned_ids.append(job["battle_ids"])
                atomic_save(
                    {
                        "battle_ids": torch.tensor(job["battle_ids"]),
                        "labels": torch.zeros(len(job["battle_ids"])),
                    },
                    Path(job["path"]),
                )
                return (
                    job["path"],
                    len(job["battle_ids"]),
                    len(job["battle_ids"]),
                )

            with (
                patch("ai_cif.rl.dataset.ProcessPoolExecutor", InlinePool),
                patch(
                    "ai_cif.rl.dataset.collect_shard", side_effect=fake_collect
                ),
                redirect_stdout(io.StringIO()),
            ):
                dataset.generate_battles()

            recovered = load_cached_manifest()
            self.assertEqual(assigned_ids, [[8]])
            self.assertEqual(recovered["next_battle_id"], 9)
            self.assertEqual(recovered["train_battles"], 2)
            self.assertEqual(
                recovered["train"], [orphan_name, "train_share_000_000001.pt"]
            )


class AtomicStorageTests(unittest.TestCase):
    def test_interrupted_replace_preserves_existing_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"
            path.write_text("old\n", encoding="utf-8")

            with (
                patch(
                    "ai_cif.rl.storage.Path.replace",
                    side_effect=OSError("simulated interruption"),
                ),
                self.assertRaises(OSError),
            ):
                atomic_write_text("new\n", path)

            self.assertEqual(path.read_text(encoding="utf-8"), "old\n")
            self.assertEqual(list(path.parent.glob("*.tmp")), [])


if __name__ == "__main__":
    unittest.main()
