import asyncio
import random
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from scripts import train
from scripts import train_population as population
from scripts.utils.battles import (
    SeededAsyncSemiRandomCombatHandler,
    SeededAsyncTrainingCombatHandler,
    team_generators,
)
from scripts.utils.model import tensorizer_metadata
from scripts.utils.multithreading import lane_seed, worker_seed
from scripts.utils.seeding import (
    capture_rng_state,
    restore_rng_state,
    seed_everything,
)
from tests.test_population_schedule import make_tiny_model


class DerivedSeedTests(unittest.TestCase):
    def test_worker_and_lane_seeds_are_stable_and_independent(self) -> None:
        kwargs = {"run_seed": 42, "phase_id": 17}
        worker = worker_seed(**kwargs, worker_index=3)
        lane = lane_seed(**kwargs, slot_index=3)
        self.assertEqual(worker, worker_seed(**kwargs, worker_index=3))
        self.assertEqual(lane, lane_seed(**kwargs, slot_index=3))
        self.assertNotEqual(worker, lane)

        workers = {
            worker_seed(**kwargs, worker_index=index) for index in range(32)
        }
        lanes = {lane_seed(**kwargs, slot_index=index) for index in range(32)}
        self.assertEqual(len(workers), 32)
        self.assertEqual(len(lanes), 32)
        self.assertNotEqual(
            lane, lane_seed(run_seed=42, phase_id=18, slot_index=3)
        )
        with self.assertRaises(ValueError):
            worker_seed(run_seed=42, phase_id=-1, worker_index=0)

    def test_wide_derived_seed_reproduces_all_global_rngs(self) -> None:
        seed = lane_seed(run_seed=42, phase_id=100, slot_index=200)
        with patch.object(torch.cuda, "is_available", return_value=False):
            previous = capture_rng_state()
            try:
                seed_everything(seed, cuda=False)
                expected = (random.random(), np.random.random(), torch.rand(4))
                seed_everything(seed, cuda=False)
                actual = (random.random(), np.random.random(), torch.rand(4))
            finally:
                restore_rng_state(previous)

        self.assertEqual(expected[0], actual[0])
        self.assertEqual(expected[1], actual[1])
        torch.testing.assert_close(expected[2], actual[2])

    def test_restore_rng_state_moves_accelerator_tensors_to_cpu(self) -> None:
        class DeviceTensor:
            def __init__(self, device_type: str, value: str) -> None:
                self.device = SimpleNamespace(type=device_type)
                self.value = value

            def cpu(self) -> str:
                return self.value

        previous = random.getstate()
        try:
            state = {
                "python": previous,
                "torch": DeviceTensor("cuda", "cpu-torch-state"),
                "cuda": [DeviceTensor("cuda", "cpu-cuda-state")],
            }
            with (
                patch.object(torch.cuda, "is_available", return_value=True),
                patch.object(torch, "set_rng_state") as set_torch_state,
                patch.object(torch.cuda, "set_rng_state_all") as set_cuda,
            ):
                restore_rng_state(state)
            set_torch_state.assert_called_once_with("cpu-torch-state")
            set_cuda.assert_called_once_with(["cpu-cuda-state"])
        finally:
            random.setstate(previous)


class TeamGeneratorSeedTests(unittest.TestCase):
    def test_generators_use_stable_lane_local_random_streams(self) -> None:
        class ConstructorIgnoringGenerator:
            def __init__(self, seed: int) -> None:
                self.constructor_seed = seed
                self._random = random.Random()

        with patch(
            "scripts.utils.battles.SampleTeamGenerator",
            ConstructorIgnoringGenerator,
        ):
            left, right = team_generators(
                fmt="gen4ou", team_seed=42, phase_id=17, slot_index=3
            )
            repeated_left, repeated_right = team_generators(
                fmt="gen4ou", team_seed=42, phase_id=17, slot_index=3
            )
            other_left, _ = team_generators(
                fmt="gen4ou", team_seed=42, phase_id=17, slot_index=4
            )

        self.assertIsNotNone(left)
        self.assertIsNotNone(right)
        self.assertEqual(
            [left._random.random() for _ in range(4)],
            [repeated_left._random.random() for _ in range(4)],
        )
        self.assertEqual(
            [right._random.random() for _ in range(4)],
            [repeated_right._random.random() for _ in range(4)],
        )
        self.assertNotEqual(
            [left._random.random() for _ in range(4)],
            [other_left._random.random() for _ in range(4)],
        )

    def test_random_battle_does_not_construct_local_generators(self) -> None:
        with patch(
            "scripts.utils.battles.SampleTeamGenerator"
        ) as generator_class:
            self.assertEqual(
                team_generators(
                    fmt="gen4randombattle",
                    team_seed=42,
                    phase_id=1,
                    slot_index=0,
                ),
                (None, None),
            )
        generator_class.assert_not_called()


class LanePolicyRngTests(unittest.TestCase):
    @staticmethod
    def training_handler(seed: int) -> SeededAsyncTrainingCombatHandler:
        async def unused_infer(_):
            raise AssertionError("The test replaces _infer")

        handler = SeededAsyncTrainingCombatHandler(
            tensorizer=SimpleNamespace(), infer=unused_infer, seed=seed
        )
        tensors = SimpleNamespace(action_mask=torch.ones(10, dtype=torch.bool))
        logits = torch.linspace(-1.0, 1.0, 10)

        async def fake_infer(_):
            await asyncio.sleep(0)
            return None, tensors, logits, 0.25

        handler._infer = fake_infer
        return handler

    @staticmethod
    async def training_actions(
        handler: SeededAsyncTrainingCombatHandler,
    ) -> list[list[tuple[str, int]]]:
        state = SimpleNamespace(custom_showdown_battlestate=None)
        return [await handler.async_select_top_actions(state) for _ in range(8)]

    def test_interleaved_training_lanes_match_serial_streams(self) -> None:
        async def scenario() -> None:
            first = self.training_handler(123456)
            second = self.training_handler(987654)
            global_before = torch.get_rng_state()
            interleaved = await asyncio.gather(
                self.training_actions(first), self.training_actions(second)
            )
            torch.testing.assert_close(torch.get_rng_state(), global_before)

            serial = [
                await self.training_actions(self.training_handler(123456)),
                await self.training_actions(self.training_handler(987654)),
            ]
            self.assertEqual(interleaved, serial)

        asyncio.run(scenario())

    def test_semirandom_actions_do_not_share_global_random(self) -> None:
        def handler(seed: int) -> SeededAsyncSemiRandomCombatHandler:
            return SeededAsyncSemiRandomCombatHandler(
                random_share=1.0, seed=seed
            )

        state = SimpleNamespace(
            team=[
                SimpleNamespace(curr_hp=100, id=f"pokemon-{index}")
                for index in range(4)
            ],
            curr_pokemon=object(),
            force_switch=False,
            available_moves=[SimpleNamespace(disabled=False) for _ in range(3)],
        )

        async def actions(
            policy: SeededAsyncSemiRandomCombatHandler,
        ) -> list[list[tuple[str, int]]]:
            return [
                await policy.async_select_top_actions(state) for _ in range(6)
            ]

        async def scenario() -> None:
            global_before = random.getstate()
            interleaved = await asyncio.gather(
                actions(handler(3344)), actions(handler(3344))
            )
            self.assertEqual(random.getstate(), global_before)
            self.assertEqual(interleaved[0], interleaved[1])
            serial = await actions(handler(3344))
            self.assertEqual(interleaved[0], serial)

        asyncio.run(scenario())


class CheckpointRngRoundTripTests(unittest.TestCase):
    def test_regular_checkpoint_saves_and_restores_reproducible_rng(
        self,
    ) -> None:
        tensorizer = train.BattleTensorizer(
            max_history=4, vocab_gen=4, schema_version=3
        )
        model = make_tiny_model(tensorizer)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(torch.cuda, "is_available", return_value=False),
        ):
            path = Path(directory) / "latest.pt"
            seed_everything(192837, cuda=False)
            train._save_training_checkpoint(
                path=path,
                model=model,
                optimizer=optimizer,
                iteration=12,
                tensorizer=tensorizer,
            )
            next_random = random.random
            next_numpy_random = np.random.random
            next_torch_random = torch.rand
            expected = (
                next_random(),
                next_numpy_random(),
                next_torch_random(4),
            )

            seed_everything(999, cuda=False)
            make_tiny_model(tensorizer)
            train._restore_checkpoint_rng_state(path, fallback_seed=42)
            actual = (next_random(), next_numpy_random(), next_torch_random(4))
            payload = torch.load(path, map_location="cpu", weights_only=False)

        self.assertEqual(payload["tensorizer"], tensorizer_metadata(tensorizer))
        self.assertIn("rng_state", payload)
        self.assertEqual(expected[0], actual[0])
        self.assertEqual(expected[1], actual[1])
        torch.testing.assert_close(expected[2], actual[2])

    def test_population_resume_restores_rng_after_model_loading(self) -> None:
        tensorizer = train.BattleTensorizer(
            max_history=4, vocab_gen=4, schema_version=3
        )
        model = make_tiny_model(tensorizer)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        progress = population.MemberProgress(
            iteration=1010, ppo_updates_total=10, recovery_updates_total=0
        )

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(torch.cuda, "is_available", return_value=False),
        ):
            checkpoint_dir = Path(directory)
            seed_everything(776655, cuda=False)
            population.save_member_checkpoint(
                path=checkpoint_dir / "latest.pt",
                model=model,
                optimizer=optimizer,
                progress=progress,
                tensorizer=tensorizer,
            )
            next_random = random.random
            next_numpy_random = np.random.random
            next_torch_random = torch.rand
            expected = (
                next_random(),
                next_numpy_random(),
                next_torch_random(4),
            )

            seed_everything(123, cuda=False)
            population.load_active_member(
                device=torch.device("cpu"),
                model_config=model.config,
                ppo_config=population.PPOConfig(),
                checkpoint_dir=checkpoint_dir,
                member_index=1,
                run_seed=42,
                tensorizer=tensorizer,
            )
            actual = (next_random(), next_numpy_random(), next_torch_random(4))
            with self.assertRaisesRegex(ValueError, "model_config differs"):
                population.load_active_member(
                    device=torch.device("cpu"),
                    model_config=replace(model.config, transformer_dropout=0.5),
                    ppo_config=population.PPOConfig(),
                    checkpoint_dir=checkpoint_dir,
                    member_index=1,
                    run_seed=42,
                    tensorizer=tensorizer,
                )

        self.assertEqual(expected[0], actual[0])
        self.assertEqual(expected[1], actual[1])
        torch.testing.assert_close(expected[2], actual[2])


if __name__ == "__main__":
    unittest.main()
