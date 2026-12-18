import math
import unittest

import torch

from ai_cif.dtpo.training import _policy_objective


class PolicyObjectiveTests(unittest.TestCase):
    def test_objective_is_mean_and_invariant_to_rollout_duplication(self):
        probabilities = torch.tensor([[0.2, 0.8], [0.4, 0.6]])
        logits = probabilities.log()
        actions = torch.tensor([0, 1], dtype=torch.long)
        old_log_probs = torch.tensor([math.log(0.5), math.log(0.25)])
        advantages = torch.tensor([2.0, 1.0])
        action_mask = torch.ones(2, 2, dtype=torch.bool)

        objective = _policy_objective(
            logits,
            actions,
            old_log_probs,
            advantages,
            action_mask,
            clip_epsilon=0.2,
        )
        duplicated = _policy_objective(
            logits.repeat(2, 1),
            actions.repeat(2),
            old_log_probs.repeat(2),
            advantages.repeat(2),
            action_mask.repeat(2, 1),
            clip_epsilon=0.2,
        )

        # Selected-action ratios are [0.4, 2.4]. Clipping gives surrogate
        # values [0.8, 1.2], whose mean is 1.0 regardless of rollout repeats.
        torch.testing.assert_close(objective, torch.tensor(1.0))
        torch.testing.assert_close(duplicated, objective)

    def test_objective_selects_probability_after_legality_masking(self):
        logits = torch.tensor([[math.log(0.2), math.log(0.8)]])
        actions = torch.tensor([0], dtype=torch.long)
        old_log_probs = torch.tensor([math.log(0.5)])
        advantages = torch.ones(1)
        action_mask = torch.tensor([[True, False]])

        objective = _policy_objective(
            logits,
            actions,
            old_log_probs,
            advantages,
            action_mask,
            clip_epsilon=0.2,
        )

        # Action zero is the only legal action, so its current probability is
        # one (ratio two) rather than the unmasked probability 0.2.
        torch.testing.assert_close(objective, torch.tensor(1.2))


if __name__ == "__main__":
    unittest.main()
