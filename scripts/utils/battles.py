import asyncio
import random
import traceback
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Self, override

import torch
from showdown_sdk import LogManager
from showdown_sdk.classes.client import Client
from showdown_sdk.classes.combat_handler import AsyncRandomMoveCombatHandler
from showdown_sdk.classes.combat_handler.base_handler import BaseCombatHandler
from showdown_sdk.classes.dt import BattleResult
from showdown_sdk.exceptions import CombatHandlerError
from showdown_sdk.features.oracle import oracle_battle_to_features
from showdown_sdk.local_simulator import LocalSimulator
from showdown_sdk.models.sdk import (
    BattleState,
    SampleTeamGenerator,
    TeamSet,
    print_reproduction_teams,
)
from showdown_sdk.models.sdk.team_generators.team_generator import (
    BaseTeamGenerator,
)

from ai_cif.inference.combat_handler import Action, AsyncInferenceFn
from ai_cif.training.combat_handler import (
    AsyncSemiRandomCombatHandler,
    AsyncTrainingCombatHandler,
)
from ai_cif.training.rewards import hp_potential_from_features
from ai_cif.training.trajectory import Decision
from ai_cif.vectorization.tensorizer import BattleTensorizer
from scripts.utils.battle_backend import battle_backend
from scripts.utils.multithreading import lane_seed


class SeededAsyncTrainingCombatHandler(AsyncTrainingCombatHandler):
    """Training policy with a lane-owned RNG instead of global Torch RNG."""

    def __init__(
        self,
        *,
        tensorizer: BattleTensorizer,
        infer: AsyncInferenceFn,
        seed: int,
    ) -> None:
        super().__init__(tensorizer=tensorizer, infer=infer)
        self._rng = torch.Generator(device="cpu").manual_seed(seed)

    @override
    async def async_select_top_actions(
        self, battle_state: BattleState
    ) -> list[Action]:
        features, tensors, logits, value = await self._infer(battle_state)

        oracle_tensors = None
        if battle_state.custom_showdown_battlestate is not None:
            oracle_features = oracle_battle_to_features(
                battle_state, public=features
            )
            oracle_tensors = self.tensorizer.tensorize_oracle_from_public(
                oracle_features, tensors
            )

        legal_indices = torch.where(tensors.action_mask)[0]
        if legal_indices.numel() == 0:
            raise RuntimeError("Model received a state with no legal actions")

        legal_logits = logits[legal_indices]
        distribution = torch.distributions.Categorical(logits=legal_logits)
        # Categorical.sample has no generator argument. Multinomial over its
        # normalized probabilities is equivalent and keeps this lane's stream
        # independent from every other async task in the process.
        sampled_position = torch.multinomial(
            distribution.probs, 1, generator=self._rng
        )[0]
        sampled_index = legal_indices[sampled_position]
        log_prob = distribution.log_prob(sampled_position)
        action_index = int(sampled_index.item())

        self.trajectory.decisions.append(
            Decision(
                observation=tensors,
                action=action_index,
                log_prob=float(log_prob.item()),
                value=value,
                oracle_observation=oracle_tensors,
                hp_potential=hp_potential_from_features(features),
            )
        )

        remaining_indices = legal_indices[legal_indices != sampled_index]
        if remaining_indices.numel() > 0:
            remaining_scores = logits[remaining_indices]
            order = torch.argsort(remaining_scores, descending=True)
            remaining_indices = remaining_indices[order]

        ranked_indices = [
            action_index,
            *[int(index.item()) for index in remaining_indices],
        ]
        return [self._decode_action(index) for index in ranked_indices]


class _SeededRandomMoveCombatHandler(AsyncRandomMoveCombatHandler):
    """SDK random policy using only the supplied lane-local Python RNG."""

    def __init__(self, rng: random.Random) -> None:
        super().__init__()
        self._rng = rng

    @override
    def select_top_actions(self, battle_state: BattleState) -> list[Action]:
        team = battle_state.team
        switch_candidates = [
            pokemon
            for pokemon in team
            if pokemon.curr_hp > 0 and pokemon.id != battle_state.curr_pokemon
        ]
        if battle_state.force_switch and not switch_candidates:
            raise CombatHandlerError(
                f"No switch targets available for team: {team!r}"
            )

        switches = [
            (
                "switch",
                next(
                    index
                    for index, pokemon in enumerate(team, start=1)
                    if pokemon is chosen
                ),
            )
            for chosen in switch_candidates
        ]
        self._rng.shuffle(switches)
        if battle_state.force_switch:
            return switches

        moves = battle_state.available_moves
        usable = [move for move in moves if not move.disabled]
        if not usable:
            raise CombatHandlerError(f"No usable moves available: {moves!r}")
        move_actions = [
            (
                "move",
                next(
                    index
                    for index, move in enumerate(moves, start=1)
                    if move is chosen
                ),
            )
            for chosen in usable
        ]
        self._rng.shuffle(move_actions)

        if self._rng.random() <= self.switch_chance and switches:
            return switches + move_actions
        return move_actions + switches


class SeededAsyncSemiRandomCombatHandler(AsyncSemiRandomCombatHandler):
    """Semi-random policy whose branch and action draws belong to one lane."""

    def __init__(self, *, random_share: float, seed: int) -> None:
        super().__init__(random_share=random_share)
        self._rng = random.Random(seed)
        self.random_ch = _SeededRandomMoveCombatHandler(self._rng)

    @override
    async def async_select_top_actions(
        self, battle_state: BattleState
    ) -> list[Action]:
        if self._rng.random() >= self.random_share:
            return await self.simple_ch.async_select_top_actions(battle_state)
        return await self.random_ch.async_select_top_actions(battle_state)


def outcome_for(result: BattleResult, username: str) -> float:
    if result.winner is None:
        return 0.0

    if result.winner == username:
        return 1.0

    return -1.0


async def generate_teams(
    client_1: Client,
    client_2: Client,
    fmt: str,
    team_generator_1: BaseTeamGenerator | None = None,
    team_generator_2: BaseTeamGenerator | None = None,
):
    team_1: TeamSet | None = None
    team_2: TeamSet | None = None

    if team_generator_1 is not None:
        team_1 = await team_generator_1.generate(
            fmt, lambda team: client_1.validate_team(fmt, team)
        )

    if team_generator_2 is not None:
        team_2 = await team_generator_2.generate(
            fmt, lambda team: client_2.validate_team(fmt, team)
        )

    return team_1, team_2


async def run_battle(
    client_1: Client,
    client_2: Client,
    *,
    fmt: str,
    team_generator_1: BaseTeamGenerator | None,
    team_generator_2: BaseTeamGenerator | None,
) -> tuple[BattleResult, BattleResult]:
    await asyncio.gather(
        client_1.ensure_connected(), client_2.ensure_connected()
    )

    if client_1.username is None:
        raise RuntimeError("Client 1 is not logged in")

    if client_2.username is None:
        raise RuntimeError("Client 2 is not logged in")

    team_1, team_2 = await generate_teams(
        client_1, client_2, fmt, team_generator_1, team_generator_2
    )

    await client_1.challenge(client_2.username, fmt, timeout=60, team=team_1)
    await client_2.accept_challenge(client_1.username, team=team_2)

    battle_waiter_1: asyncio.Task[BattleResult] | None = None
    battle_waiter_2: asyncio.Task[BattleResult] | None = None

    try:
        await asyncio.gather(
            client_1.battle_manager.room_ready.wait(),
            client_2.battle_manager.room_ready.wait(),
        )

        battle_waiter_1 = asyncio.create_task(
            client_1.wait_for_battle_end(timeout=300)
        )
        battle_waiter_2 = asyncio.create_task(
            client_2.wait_for_battle_end(timeout=300)
        )

        result_1, result_2 = await asyncio.gather(
            battle_waiter_1, battle_waiter_2
        )

        return result_1, result_2

    except BaseException as error:
        traceback.print_exception(error)
        waiters = [
            waiter
            for waiter in (battle_waiter_1, battle_waiter_2)
            if waiter is not None
        ]

        for waiter in waiters:
            if not waiter.done():
                waiter.cancel()

        if waiters:
            await asyncio.gather(*waiters, return_exceptions=True)

        client_1.battle_manager.abandon_battle(error)
        client_2.battle_manager.abandon_battle(error)

        if (team_generator_1 or team_generator_2) is not None:
            print_reproduction_teams(team_1, team_2)
        else:
            print("\n========== TEAM 1 ==========")
            for pokemon in client_1.battle_manager.battle_state.team:
                print(pokemon)

            print("\n========== TEAM 2 ==========")

            for pokemon in client_2.battle_manager.battle_state.team:
                print(pokemon)

            print("============================\n")

        raise


def team_generators(
    *, fmt: str, team_seed: int, phase_id: int, slot_index: int
) -> tuple[SampleTeamGenerator | None, SampleTeamGenerator | None]:
    """Create deterministic generators where the format supports them.

    Random Battle teams are generated by the Showdown server, so local RNG
    seeding cannot reproduce their team selection. Other formats get distinct
    lane-owned streams that do not depend on async task scheduling.
    """
    if "randombattle" in fmt:
        return None, None

    seed = lane_seed(
        run_seed=team_seed, phase_id=phase_id, slot_index=slot_index
    )
    generators = (SampleTeamGenerator(seed), SampleTeamGenerator(seed + 1))
    for generator, side_seed in zip(generators, (seed, seed + 1), strict=True):
        # The currently pinned SDK accepts a constructor seed but leaves its
        # internal RNG unseeded. Set it explicitly; this is once per lane, not
        # per battle or decision, and also works with SDK versions that honor
        # the constructor argument.
        generator._random.seed(side_seed)
    return generators


@asynccontextmanager
async def worker_simulator(
    max_concurrency: int,
) -> AsyncIterator[LocalSimulator | None]:
    """Share one persistent Node engine across a worker's independent lanes."""
    if battle_backend() == "websocket":
        yield None
    else:
        async with LocalSimulator(max_concurrency=max_concurrency) as simulator:
            yield simulator


class BattlePair:
    """Two seats in a worker's backend, without emulating WebSocket clients."""

    def __init__(
        self,
        *,
        simulator: LocalSimulator | None,
        url: str,
        names: tuple[str, str],
        request_state: tuple[bool, bool],
        seed: int,
    ) -> None:
        self.simulator = simulator
        self.request_state = request_state
        self.seed = seed
        self.index = 0
        self.names = ("p1", "p2") if simulator is not None else names
        self.clients = (
            None
            if simulator is not None
            else (
                Client(url, request_state=request_state[0]),
                Client(url, request_state=request_state[1]),
            )
        )
        self.logger = LogManager()
        self.logger.disable()
        if self.clients is not None:
            for client in self.clients:
                client.log_manager.disable()

    async def __aenter__(self) -> Self:
        if self.clients is not None:
            try:
                await asyncio.gather(
                    *(client.connect() for client in self.clients)
                )
                await asyncio.gather(
                    *(
                        client.login(name)
                        for client, name in zip(
                            self.clients, self.names, strict=True
                        )
                    )
                )
                first, second = (
                    self.clients[0].username,
                    self.clients[1].username,
                )
                if first is None or second is None:
                    raise RuntimeError("Client login failed")
                self.names = first, second
            except BaseException:
                await self.__aexit__()
                raise
        return self

    async def __aexit__(self, *_exc: object) -> None:
        if self.clients is not None:
            await asyncio.gather(
                *(client.close() for client in self.clients),
                return_exceptions=True,
            )

    async def reconnect(self) -> None:
        if self.clients is None:
            raise RuntimeError("Cannot reconnect a local simulator")
        await self.__aexit__()
        await asyncio.gather(
            *(client.ensure_connected() for client in self.clients)
        )

    async def run(
        self,
        handler_1: BaseCombatHandler,
        handler_2: BaseCombatHandler,
        *,
        fmt: str,
        team_generator_1: BaseTeamGenerator | None = None,
        team_generator_2: BaseTeamGenerator | None = None,
        battle_index: int | None = None,
        battle_seed: int | None = None,
    ) -> tuple[BattleResult, BattleResult]:
        if self.clients is not None:
            self.clients[0].combat_handler = handler_1
            self.clients[1].combat_handler = handler_2
            return await run_battle(
                *self.clients,
                fmt=fmt,
                team_generator_1=team_generator_1,
                team_generator_2=team_generator_2,
            )
        simulator = self.simulator
        if simulator is None:
            raise RuntimeError("No backend available")
        teams: list[TeamSet | None] = []
        for generator in (team_generator_1, team_generator_2):
            teams.append(
                None
                if generator is None
                else await generator.generate(
                    fmt, lambda team: simulator.validate_team(fmt, team)
                )
            )
        index = self.index if battle_index is None else battle_index
        seed = self.seed if battle_seed is None else battle_seed
        self.index += 1
        async with asyncio.timeout(300):
            result = await simulator.run_battle(
                handler_1,
                handler_2,
                format=fmt,
                p1_team=teams[0],
                p2_team=teams[1],
                request_state=self.request_state,
                seed=seed,
                index=index,
                log_manager=self.logger,
            )
        return result.p1, result.p2

    def outcome(self, result: BattleResult, seat: int) -> float:
        return outcome_for(result, self.names[seat])
