"""Integration boundaries with the real local engine and no GPU/server."""

import asyncio
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import showdown_sdk.classes  # noqa: F401
import torch
from showdown_sdk.local_simulator.runner import NODE_DIRECTORY

from ai_cif.rl.recording import RecordingSemiRandomHandler, resolved_examples
from ai_cif.training.rewards import DEFAULT_REWARD_CONFIG
from ai_cif.vectorization.tensorizer import BattleTensorizer, collate_battles
from scripts import eval_gpu, train_population
from scripts.utils.battle_backend import (
    BACKEND_ENV,
    bind_run_backend,
    engine_seed,
)
from scripts.utils.battles import BattlePair, worker_simulator
from scripts.utils.gpu import WorkerInferenceStats


class BackendIdentityTests(unittest.TestCase):
    def test_backend_resume_identity(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            tmp_path = Path(directory)
            marker = tmp_path / "backend"
            with patch.dict("os.environ", {BACKEND_ENV: "local"}):
                bind_run_backend(marker, existing=False)
                bind_run_backend(marker, existing=True)
                with self.assertRaisesRegex(RuntimeError, "Run uses"):
                    bind_run_backend(tmp_path / "legacy", existing=True)
            with (
                patch.dict("os.environ", {BACKEND_ENV: "websocket"}),
                self.assertRaisesRegex(RuntimeError, "Run uses"),
            ):
                bind_run_backend(marker, existing=True)
        self.assertNotEqual(
            engine_seed("train", 1), engine_seed("validation", 1)
        )
        self.assertLess(engine_seed("train", 1), 2**53)

    def test_websocket_pair_keeps_existing_runner(self) -> None:
        async def run():
            first = Mock(
                username="first",
                connect=AsyncMock(),
                login=AsyncMock(),
                close=AsyncMock(),
            )
            second = Mock(
                username="second",
                connect=AsyncMock(),
                login=AsyncMock(),
                close=AsyncMock(),
            )
            first_result, second_result = (
                Mock(winner="first"),
                Mock(winner="first"),
            )
            handler_1, handler_2 = Mock(), Mock()
            with (
                patch.dict("os.environ", {BACKEND_ENV: "websocket"}),
                patch(
                    "scripts.utils.battles.Client", side_effect=[first, second]
                ) as clients,
                patch(
                    "scripts.utils.battles.run_battle",
                    new=AsyncMock(return_value=(first_result, second_result)),
                ) as runner,
            ):
                async with worker_simulator(1) as simulator:
                    self.assertIsNone(simulator)
                    async with BattlePair(
                        simulator=simulator,
                        url="ws://unused",
                        names=("first", "second"),
                        request_state=(True, False),
                        seed=42,
                    ) as pair:
                        got_first, got_second = await pair.run(
                            handler_1, handler_2, fmt="gen4randombattle"
                        )
                        self.assertEqual(pair.outcome(got_first, 0), 1)
                        self.assertEqual(pair.outcome(got_second, 1), -1)
                self.assertEqual(
                    [
                        call.kwargs["request_state"]
                        for call in clients.call_args_list
                    ],
                    [True, False],
                )
                self.assertIs(first.combat_handler, handler_1)
                self.assertIs(second.combat_handler, handler_2)
                runner.assert_awaited_once_with(
                    first,
                    second,
                    fmt="gen4randombattle",
                    team_generator_1=None,
                    team_generator_2=None,
                )
                first.close.assert_awaited_once()
                second.close.assert_awaited_once()

        asyncio.run(run())


live = unittest.skipIf(
    shutil.which("node") is None
    or not (NODE_DIRECTORY / "node_modules" / "pokemon-showdown").is_dir(),
    "Install SDK Node dependencies to run the local engine",
)


@live
class LocalBackendTests(unittest.TestCase):
    def test_collection_and_rollout_lanes(self) -> None:
        async def infer(_tensors):
            return torch.tensor([2.0] * 4 + [-2.0] * 6), 0.0

        async def run():
            tensorizer = BattleTensorizer(max_history=32, vocab_gen=4)
            torch.set_num_threads(1)
            async with worker_simulator(2) as simulator:
                assert simulator is not None
                handlers = [
                    RecordingSemiRandomHandler(tensorizer, 0.8)
                    for _ in range(2)
                ]
                async with BattlePair(
                    simulator=simulator,
                    url="unused",
                    names=("a", "b"),
                    request_state=(False, False),
                    seed=42,
                ) as pair:
                    first, second = await pair.run(
                        *handlers, fmt="gen4randombattle"
                    )
                    assert pair.outcome(first, 0) + pair.outcome(second, 1) == 0
                for handler in handlers:
                    observations, labels = resolved_examples(handler)
                    batch = collate_battles(observations)
                    assert batch.action_mask[
                        torch.arange(len(labels)), torch.tensor(labels)
                    ].all()

                choices = [
                    train_population.OpponentChoice(
                        "heuristic", None, "heuristic"
                    )
                ]
                with patch.object(
                    train_population, "make_remote_infer", return_value=infer
                ):
                    trajectories, evaluation = await asyncio.gather(
                        train_population._rollout_lane(
                            url="unused",
                            simulator=simulator,
                            fmt="gen4randombattle",
                            team_seed=42,
                            worker_index=0,
                            lane_index=0,
                            battle_lanes=2,
                            phase_id=1,
                            tensorizer=tensorizer,
                            pending={},
                            opponent_choices=choices,
                            active_slot_count=2,
                            reward_config=DEFAULT_REWARD_CONFIG,
                            inference_stats=WorkerInferenceStats(),
                        ),
                        train_population._evaluation_lane(
                            url="unused",
                            simulator=simulator,
                            fmt="gen4randombattle",
                            team_seed=42,
                            worker_index=0,
                            lane_index=1,
                            battle_lanes=2,
                            phase_id=1,
                            tensorizer=tensorizer,
                            pending={},
                            opponent_choices=choices,
                            active_slot_count=2,
                        ),
                    )
                assert len(trajectories) == 1
                assert trajectories[0].decisions
                assert all(
                    d.oracle_observation is not None
                    for d in trajectories[0].decisions
                )
                assert sum(evaluation[:3]) == 1

        with patch.dict("os.environ", {BACKEND_ENV: "local"}):
            asyncio.run(run())

    def test_gpu_evaluator_heuristic_pair_without_gpu(self) -> None:
        async def run():
            async with worker_simulator(1) as simulator:
                result = await eval_gpu._pair_lane(
                    model_1=eval_gpu.Participant(
                        0, "MaxBasePower", "MaxBasePower"
                    ),
                    model_2=eval_gpu.Participant(
                        1, "SimpleHeuristics", "SimpleHeuristics"
                    ),
                    url="unused",
                    simulator=simulator,
                    fmt="gen4randombattle",
                    team_seed=42,
                    battles=2,
                    battle_offset=0,
                    worker_index=0,
                    lane_index=0,
                    battle_lanes=1,
                    phase_id=1,
                    tensorizer=BattleTensorizer(max_history=32, vocab_gen=4),
                    pending={},
                    inference_stats=eval_gpu.WorkerInferenceStats(),
                )
                assert (
                    result.battles
                    == result.wins + result.losses + result.ties
                    == 2
                )

        with patch.dict("os.environ", {BACKEND_ENV: "local"}):
            asyncio.run(run())
