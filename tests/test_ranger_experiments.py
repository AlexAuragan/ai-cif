"""Regression tests for the V3 Ranger experiment changes."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from scripts.train_oracle_critic import _terminal_targets
from scripts.training_v3.experiments.export_wandb_ranger import _history


class RangerExperimentTests(unittest.TestCase):
    def test_history_merges_evaluation_with_training(self):
        run = Mock()
        run.scan_history.return_value = iter(
            [
                {"population/step": 1100, "_step": 0, "train/win_rate": 0.6},
                {
                    "population/step": 1100,
                    "_step": 1,
                    "eval_initial/win_rate": 0.7,
                    "train/win_rate": None,
                },
                {
                    "population/step": 1100,
                    "_step": 2,
                    "train/win_rate": float("nan"),
                },
                {"population/step": 1101, "_step": 3, "train/win_rate": 0.5},
            ]
        )

        rows = _history(run)

        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["train/win_rate"], 0.6)
        self.assertEqual(rows[0]["eval_initial/win_rate"], 0.7)
        self.assertEqual(rows[0]["_step"], 2)
        self.assertEqual(rows[1]["population/step"], 1101)

    def test_warmup_targets_include_shaping_without_crossing_battles(self):
        rollout = SimpleNamespace(
            decision_count=5,
            trajectory_lengths=torch.tensor([3, 2]),
            rewards=torch.tensor([0.5, -0.5]),
            decision_rewards=torch.tensor([0.1, -0.2, 0.3, 0.4, -0.1]),
        )

        torch.testing.assert_close(
            _terminal_targets(rollout),
            torch.tensor([0.7, 0.6, 0.8, -0.2, -0.6]),
        )

        rollout.decision_rewards = None
        torch.testing.assert_close(
            _terminal_targets(rollout),
            torch.tensor([0.5, 0.5, 0.5, -0.5, -0.5]),
        )


if __name__ == "__main__":
    unittest.main()
