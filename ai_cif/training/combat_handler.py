from dataclasses import replace
from random import random
from typing import override

import torch
from showdown_sdk.classes.combat_handler import (
    AsyncBaseCombatHandler,
    AsyncRandomMoveCombatHandler,
    AsyncSimpleHeuristicsCombatHandler,
)
from showdown_sdk.features import battle_to_features
from showdown_sdk.features.oracle import oracle_battle_to_features
from showdown_sdk.models.sdk import BattleState

from ai_cif.inference.combat_handler import (
    Action,
    AsyncInferenceFn,
    AsyncNeuralCombatHandler,
    NeuralCombatHandler,
)
from ai_cif.model.model import BattleModel
from ai_cif.training.rewards import (
    RewardBreakdown,
    hp_potential_from_features,
    terminal_hp_potential,
)
from ai_cif.training.trajectory import Decision, Trajectory
from ai_cif.vectorization.tensorizer import BattleTensorizer


def _apply_hp_shaping(
    trajectory: Trajectory,
    reward_breakdown: RewardBreakdown,
    hp_shaping_weight: float,
) -> RewardBreakdown:
    """Distribute the HP potential difference across decision rewards."""

    if hp_shaping_weight < 0.0:
        raise ValueError("hp_shaping_weight must be >= 0")

    phi_terminal = terminal_hp_potential(
        reward_breakdown.own_hp_fraction,
        reward_breakdown.enemy_hp_fraction,
    )

    shaped_decisions: list[Decision] = []
    shaping_total = 0.0

    for index, decision in enumerate(trajectory.decisions):
        next_phi = (
            trajectory.decisions[index + 1].hp_potential
            if index + 1 < len(trajectory.decisions)
            else phi_terminal
        )
        shaping_reward = hp_shaping_weight * (
            next_phi - decision.hp_potential
        )
        shaping_total += shaping_reward
        shaped_decisions.append(
            replace(decision, reward=decision.reward + shaping_reward)
        )

    trajectory.decisions = shaped_decisions
    return replace(
        reward_breakdown,
        total=reward_breakdown.total + shaping_total,
        hp_shaping=shaping_total,
    )


def _finish_trajectory(
    trajectory: Trajectory,
    outcome: float,
    reward_breakdown: RewardBreakdown,
    hp_shaping_weight: float,
) -> Trajectory:
    if outcome not in {-1.0, 0.0, 1.0}:
        raise ValueError(f"Outcome must be -1, 0, or +1, got {outcome}")

    shaped_breakdown = _apply_hp_shaping(
        trajectory, reward_breakdown, hp_shaping_weight
    )
    # The terminal reward tensor carries only the unshaped terminal reward;
    # shaping is distributed across Decision.reward so GAE does not count the
    # telescoped total twice.
    reward = reward_breakdown.total

    if not -1.0 - 1e-6 <= reward <= 1.0 + 1e-6:
        raise ValueError(f"Reward must be in [-1, 1], got {reward}")

    trajectory.outcome = outcome
    trajectory.reward = reward
    trajectory.reward_breakdown = shaped_breakdown

    return trajectory


class TrainingCombatHandler(NeuralCombatHandler):
    """Stochastic policy used to collect RL trajectories."""

    def __init__(
        self,
        model: BattleModel,
        tensorizer: BattleTensorizer,
        *,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__(model=model, tensorizer=tensorizer, device=device)

        self.trajectory = Trajectory()

    def start_battle(self) -> None:
        """Reset trajectory state before starting a new battle."""
        self.trajectory = Trajectory()

    def finish_battle(
        self,
        outcome: float,
        reward_breakdown: RewardBreakdown,
        *,
        hp_shaping_weight: float = 0.0,
    ) -> Trajectory:
        """Attach the terminal outcome and return the completed trajectory."""
        return _finish_trajectory(
            self.trajectory,
            outcome,
            reward_breakdown,
            hp_shaping_weight,
        )

    @override
    def select_top_actions(self, battle_state: BattleState) -> list[Action]:

        features = battle_to_features(battle_state)

        # Keep the stored observation on CPU.
        tensors = self.tensorizer.tensorize(features)

        oracle_tensors = None

        if battle_state.custom_showdown_battlestate is not None:
            oracle_features = oracle_battle_to_features(battle_state, public=features)
            oracle_tensors = (
                self.tensorizer.tensorize_oracle_from_public(
                    oracle_features,
                    tensors,
                )
            )

        # Only move the temporary inference batch to the model device.
        batch = tensors.batched().to(self.device)

        with torch.inference_mode():
            logits, value = self.model(batch)

        if logits.shape != (1, 10):
            raise RuntimeError(
                f"Expected policy logits shape (1, 10), got {tuple(logits.shape)}"
            )

        if value.shape != (1,):
            raise RuntimeError(
                f"Expected value shape (1,), got {tuple(value.shape)}"
            )

        legal_mask = batch.action_mask[0]
        legal_indices = torch.where(legal_mask)[0]

        if legal_indices.numel() == 0:
            raise RuntimeError("Model received a state with no legal actions")

        # Sample only among legal actions.
        legal_logits = logits[0, legal_indices]

        distribution = torch.distributions.Categorical(logits=legal_logits)

        sampled_position = distribution.sample()
        sampled_index = legal_indices[sampled_position]

        log_prob = distribution.log_prob(sampled_position)

        action_index = int(sampled_index.item())

        self.trajectory.decisions.append(
            Decision(
                observation=tensors,
                action=action_index,
                log_prob=float(log_prob.item()),
                value=float(value[0].item()),
                oracle_observation=oracle_tensors,
                hp_potential=hp_potential_from_features(features),
            )
        )

        # The sampled action is tried first.
        #
        # If Showdown rejects it, the SDK can continue through the rest
        # of this ranking without calling the policy again.
        remaining_mask = legal_indices != sampled_index
        remaining_indices = legal_indices[remaining_mask]

        if remaining_indices.numel() > 0:
            remaining_scores = logits[0, remaining_indices]

            order = torch.argsort(remaining_scores, descending=True)

            remaining_indices = remaining_indices[order]

        ranked_indices = [
            action_index,
            *[int(index.item()) for index in remaining_indices],
        ]

        return [self._decode_action(index) for index in ranked_indices]


class AsyncSemiRandomCombatHandler(AsyncBaseCombatHandler):
    def __init__(self, random_share: float) -> None:
        super().__init__()
        self.random_share: float = random_share
        self.random_ch = AsyncRandomMoveCombatHandler()
        self.simple_ch = AsyncSimpleHeuristicsCombatHandler()

    @override
    async def async_select_top_actions(
        self, battle_state: BattleState
    ) -> list[Action]:
        if random() >= self.random_share:
            return await self.simple_ch.async_select_top_actions(battle_state)
        return await self.random_ch.async_select_top_actions(battle_state)

    @override
    @staticmethod
    async def async_select_team_order() -> list[int]:
        return (
            await AsyncSimpleHeuristicsCombatHandler().async_select_team_order()
        )


class AsyncTrainingCombatHandler(AsyncNeuralCombatHandler):
    """Stochastic async policy used to collect PPO trajectories."""

    def __init__(
        self, *, tensorizer: BattleTensorizer, infer: AsyncInferenceFn
    ) -> None:
        super().__init__(tensorizer=tensorizer, infer=infer)
        self.trajectory = Trajectory()

    def start_battle(self) -> None:
        self.trajectory = Trajectory()

    def finish_battle(
        self,
        outcome: float,
        reward_breakdown: RewardBreakdown,
        *,
        hp_shaping_weight: float = 0.0,
    ) -> Trajectory:
        return _finish_trajectory(
            self.trajectory,
            outcome,
            reward_breakdown,
            hp_shaping_weight,
        )

    @override
    async def async_select_top_actions(
        self, battle_state: BattleState
    ) -> list[Action]:
        features, tensors, logits, value = await self._infer(battle_state)

        oracle_tensors = None

        if battle_state.custom_showdown_battlestate is not None:
            oracle_features = oracle_battle_to_features(
                battle_state,
                public=features,
            )
            oracle_tensors = (
                self.tensorizer.tensorize_oracle_from_public(
                    oracle_features,
                    tensors,
                )
            )

        legal_indices = torch.where(tensors.action_mask)[0]

        if legal_indices.numel() == 0:
            raise RuntimeError("Model received a state with no legal actions")

        legal_logits = logits[legal_indices]

        distribution = torch.distributions.Categorical(logits=legal_logits)

        sampled_position = distribution.sample()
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
