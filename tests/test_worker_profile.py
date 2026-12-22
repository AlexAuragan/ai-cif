import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from scripts.utils import worker_profile


class WorkerProfileTests(unittest.TestCase):
    def tearDown(self) -> None:
        worker_profile._current = None

    def test_aggregation_derives_action_masking_and_removes_files(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for index, (select, features) in enumerate(
                [(1.0, 0.4), (2.0, 0.6)]
            ):
                data = {
                    "worker.actor.select_total": [10, select],
                    "worker.actor.public_features": [10, features],
                    "worker.actor.public_tensorize": [10, 0.1],
                    "worker.actor.infer_total": [10, 0.2],
                    "worker.actor.oracle_features": [10, 0.1],
                    "worker.actor.oracle_tensorize": [10, 0.05],
                    "worker.rollout_total": [1, 5.0],
                }
                path = root / (
                    f"phase_00001_worker_{index:03d}.pt.profile.json"
                )
                path.write_text(json.dumps(data), encoding="utf-8")

            aggregated = worker_profile.read_and_remove_profiles(root, 1)

            self.assertEqual(aggregated["worker.actor.select_total"], (20, 3.0))
            self.assertEqual(aggregated["worker.rollout_total"], (2, 10.0))
            expected = 3.0 - (1.0 + 0.2 + 0.4 + 0.2 + 0.1)
            self.assertAlmostEqual(
                aggregated["worker.actor.action_masking"][1], expected
            )
            self.assertEqual(aggregated["worker.actor.action_masking"][0], 20)
            self.assertEqual(list(root.glob("*.profile.json")), [])

    def test_wrappers_scope_side_and_skip_without_profiler(self) -> None:
        module = SimpleNamespace()

        def vectorize(value: int) -> int:
            return value + 1

        module.vectorize = vectorize

        class Handler:
            async def select(self, value: int) -> int:
                return module.vectorize(value)

        worker_profile._wrap_function(
            module, "vectorize", "public_features", scoped=True
        )
        worker_profile._wrap_select(Handler, "select", "actor")

        self.assertEqual(module.vectorize(1), 2)

        profiler = worker_profile.WorkerProfiler()
        worker_profile._current = profiler
        self.assertEqual(asyncio.run(Handler().select(1)), 2)
        self.assertEqual(asyncio.run(Handler().select(2)), 3)

        self.assertEqual(profiler.events["worker.actor.public_features"][0], 2)
        self.assertEqual(profiler.events["worker.actor.select_total"][0], 2)

    def test_wrapping_is_idempotent(self) -> None:
        module = SimpleNamespace()

        def vectorize(value: int) -> int:
            return value

        module.vectorize = vectorize
        worker_profile._wrap_function(
            module, "vectorize", "public_features", scoped=True
        )
        wrapped = module.vectorize
        worker_profile._wrap_function(
            module, "vectorize", "public_features", scoped=True
        )
        self.assertIs(module.vectorize, wrapped)


if __name__ == "__main__":
    unittest.main()
