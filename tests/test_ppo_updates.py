import math
import unittest
from dataclasses import dataclass, field
from unittest.mock import patch

import torch

from ai_cif.training.ppo import PPOConfig, compute_gae, ppo_update
from ai_cif.training.trajectory import PackedRollout


@dataclass(frozen=True)
class TinyBatch:
    features: torch.Tensor
    action_mask: torch.Tensor
    transfers: list[tuple[str, int]] = field(
        default_factory=list, compare=False
    )

    @property
    def batch_size(self) -> int:
        return self.features.shape[0]

    def to(self, device) -> TinyBatch:
        self.transfers.append((str(device), self.batch_size))
        return TinyBatch(
            self.features.to(device),
            self.action_mask.to(device),
            self.transfers,
        )

    def index_select(self, indices: torch.Tensor) -> TinyBatch:
        return TinyBatch(
            self.features.index_select(0, indices),
            self.action_mask.index_select(0, indices),
            self.transfers,
        )


class TinyModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.logits = torch.nn.Parameter(torch.zeros(2))
        self.public_scale = torch.nn.Parameter(torch.tensor(1.0))
        self.selected_scale = torch.nn.Parameter(torch.tensor(2.0))
        self.private_value = torch.nn.Parameter(torch.tensor(0.0))
        self.forward_calls: list[tuple[int, bool]] = []

    def forward(self, *args, **kwargs):
        raise AssertionError("PPO must use forward_with_values directly")

    def _privileged_value(self, batch: TinyBatch) -> torch.Tensor:
        features = batch.features[:, 0]
        return features * 0.0 + self.private_value

    def forward_with_values(
        self, batch: TinyBatch, oracle_batch: TinyBatch | None = None
    ):
        self.forward_calls.append((batch.batch_size, oracle_batch is not None))
        selected_batch = batch if oracle_batch is None else oracle_batch
        features = batch.features[:, 0]
        selected_features = selected_batch.features[:, 0]
        logits = self.logits.unsqueeze(0).expand(batch.batch_size, -1)
        public_values = features * self.public_scale
        selected_values = selected_features * self.selected_scale
        return logits, public_values, selected_values


def make_rollout(*, oracle: bool = False) -> PackedRollout:
    features = torch.tensor([[0.0], [0.0], [2.0]])
    observations = TinyBatch(
        features=features, action_mask=torch.ones(3, 2, dtype=torch.bool)
    )
    return PackedRollout(
        observations=observations,
        actions=torch.zeros(3, dtype=torch.long),
        old_log_probs=torch.full((3,), -math.log(2.0)),
        old_values=torch.zeros(3),
        trajectory_lengths=torch.ones(3, dtype=torch.long),
        outcomes=torch.ones(3),
        rewards=torch.tensor([0.0, 0.0, 1.0]),
        reward_breakdowns=(None, None, None),
        oracle_observations=(
            TinyBatch(
                features=features.clone(),
                action_mask=torch.ones(3, 2, dtype=torch.bool),
            )
            if oracle
            else None
        ),
    )


def make_optimizer(model: TinyModel) -> torch.optim.Optimizer:
    return torch.optim.SGD(model.parameters(), lr=0.0)


class PPOUpdateTests(unittest.TestCase):
    def test_epochs_zero_returns_zero_metrics_without_model_calls(self):
        model = TinyModel()
        metrics = ppo_update(
            model,
            make_optimizer(model),
            make_rollout(),
            PPOConfig(epochs=0),
            torch.device("cpu"),
        )

        self.assertEqual(model.forward_calls, [])
        self.assertFalse(metrics.early_stop)
        self.assertIsNone(metrics.public_value_loss)
        for value in (
            metrics.policy_loss,
            metrics.value_loss,
            metrics.entropy,
            metrics.total_loss,
            metrics.approx_kl,
            metrics.max_approx_kl,
            metrics.kl_ratio,
            metrics.clip_fraction,
        ):
            self.assertEqual(value, 0.0)

    def test_early_stop_includes_triggering_kl_in_metrics(self):
        rollout = make_rollout()
        rollout.old_log_probs.fill_(-3.0)
        model = TinyModel()
        metrics = ppo_update(
            model,
            make_optimizer(model),
            rollout,
            PPOConfig(epochs=1, kl_target=1e-6, kl_ratio_threshold=1.0),
            torch.device("cpu"),
        )

        self.assertTrue(metrics.early_stop)
        self.assertEqual(len(model.forward_calls), 1)
        self.assertGreater(metrics.approx_kl, 1e-6)
        self.assertGreaterEqual(metrics.max_approx_kl, metrics.approx_kl)
        self.assertGreaterEqual(metrics.approx_kl, 0.0)

    def test_early_stop_uses_mean_kl_not_single_minibatch(self):
        rollout = make_rollout()
        # Two decisions match the policy (approx KL 0); the third is far from
        # it (approx KL ~6.7). Stopping on the per-minibatch max would trigger
        # on the third decision, but the decision-weighted mean (~2.2) stays
        # below the 4.0 threshold, so the update must not stop early.
        rollout.old_log_probs.copy_(
            torch.tensor([-math.log(2.0), -math.log(2.0), -3.0])
        )
        model = TinyModel()
        with patch(
            "ai_cif.training.ppo.torch.randperm", return_value=torch.arange(3)
        ):
            metrics = ppo_update(
                model,
                make_optimizer(model),
                rollout,
                PPOConfig(
                    epochs=1,
                    minibatch_size=1,
                    kl_target=1.0,
                    kl_ratio_threshold=4.0,
                ),
                torch.device("cpu"),
            )

        self.assertEqual(len(model.forward_calls), 3)
        self.assertFalse(metrics.early_stop)
        self.assertGreater(metrics.max_approx_kl, 4.0)
        self.assertLess(metrics.approx_kl, 4.0)
        self.assertAlmostEqual(
            metrics.kl_ratio, metrics.approx_kl / 1.0, places=6
        )

    def test_metrics_are_decision_weighted_and_stream_minibatches(self):
        rollout = make_rollout(oracle=True)
        model = TinyModel()
        with patch(
            "ai_cif.training.ppo.torch.randperm", return_value=torch.arange(3)
        ):
            metrics = ppo_update(
                model,
                make_optimizer(model),
                rollout,
                PPOConfig(epochs=1, minibatch_size=2),
                torch.device("cpu"),
            )

        self.assertEqual(model.forward_calls, [(2, True), (1, True)])
        # Returns are [0, 0, 1]. Selected values are [0, 0, 4], so
        # batch MSEs are 0 and 9: decision weighting gives 3, not 4.5.
        self.assertAlmostEqual(metrics.value_loss, 3.0, places=6)
        self.assertAlmostEqual(metrics.public_value_loss, 1.0 / 3.0, places=6)
        self.assertAlmostEqual(metrics.approx_kl, 0.0, places=6)

        full_transfers = [
            entry
            for entry in rollout.observations.transfers
            if entry[1] == rollout.decision_count
        ]
        self.assertEqual(full_transfers, [("cpu", 3)])

    def test_nonoracle_rollout_does_not_train_auxiliary_public_value(self):
        rollout = make_rollout()
        model = TinyModel()
        metrics = ppo_update(
            model,
            make_optimizer(model),
            rollout,
            PPOConfig(epochs=1, minibatch_size=2),
            torch.device("cpu"),
        )
        self.assertIsNone(metrics.public_value_loss)
        self.assertEqual(model.forward_calls, [(2, False), (1, False)])


class GAEAndConfigTests(unittest.TestCase):
    def test_gae_bootstraps_within_each_trajectory(self):
        rollout = make_rollout()
        rollout = PackedRollout(
            observations=rollout.observations,
            actions=rollout.actions,
            old_log_probs=rollout.old_log_probs,
            old_values=rollout.old_values,
            trajectory_lengths=torch.tensor([2, 1]),
            outcomes=rollout.outcomes[:2],
            rewards=torch.tensor([1.0, -1.0]),
            reward_breakdowns=(None, None),
        )
        old_values = torch.tensor([0.2, 0.3, 0.4])

        advantages, returns = compute_gae(
            rollout, old_values, gamma=0.9, gae_lambda=0.8
        )

        last_advantage = 1.0 - 0.3
        first_advantage = 0.9 * 0.3 - 0.2 + 0.9 * 0.8 * last_advantage
        torch.testing.assert_close(
            advantages,
            torch.tensor([first_advantage, last_advantage, -1.0 - 0.4]),
        )
        torch.testing.assert_close(returns, advantages + old_values)
        torch.testing.assert_close(
            returns[:2], torch.tensor([first_advantage + 0.2, 1.0])
        )
        torch.testing.assert_close(returns[2:], torch.tensor([-1.0]))

    def test_invalid_configs_fail_cleanly(self):
        for overrides in (
            {"epochs": -1},
            {"epochs": 1.5},
            {"minibatch_size": 0},
            {"gamma": 1.1},
            {"gae_lambda": -0.1},
            {"public_value_coef": -0.1},
            {"learning_rate": float("nan")},
            {"kl_ratio_threshold": 0.0},
        ):
            with (
                self.subTest(overrides=overrides),
                self.assertRaises((TypeError, ValueError)),
            ):
                PPOConfig(**overrides)


if __name__ == "__main__":
    unittest.main()
