import unittest

import pytest

from halo.environments.tasks.coding.swarm_reward import aggregate_team_reward, team_advantages


class SwarmRewardTests(unittest.TestCase):
    def test_team_reward_requires_pass_and_clean_role_audits(self):
        self.assertEqual(aggregate_team_reward(True, {"explorer_a": True, "explorer_b": True, "reviewer": True}), 1.0)
        self.assertEqual(aggregate_team_reward(False, {"explorer_a": True, "explorer_b": True, "reviewer": True}), 0.0)
        self.assertEqual(aggregate_team_reward(True, {"explorer_a": True, "explorer_b": False, "reviewer": True}), 0.0)

    def test_incomplete_role_audit_is_ineligible(self):
        with self.assertRaisesRegex(ValueError, "missing role audits"):
            aggregate_team_reward(True, {"explorer_a": True})

    def test_team_advantages_center_four_teams_for_role_sharing(self):
        advantages = team_advantages([0, 0, 1, 1])
        self.assertLess(advantages[0], 0)
        self.assertLess(advantages[1], 0)
        self.assertGreater(advantages[2], 0)
        self.assertGreater(advantages[3], 0)
        self.assertAlmostEqual(sum(advantages), 0.0)

    def test_equal_team_rewards_have_no_relative_signal(self):
        self.assertEqual(team_advantages([1, 1, 1, 1]), (0.0, 0.0, 0.0, 0.0))

    def test_non_finite_team_reward_is_refused(self):
        with self.assertRaisesRegex(ValueError, "must be finite"):
            team_advantages([0, float("nan"), 1, 0])

    def test_unavailable_verdict_is_not_a_model_failure(self):
        with self.assertRaisesRegex(ValueError, "boolean"):
            aggregate_team_reward(False, {"explorer_a": False, "explorer_b": None, "reviewer": True})

    def test_batch_scaling_preserves_group_centering(self):
        from_batch = team_advantages([0, 0, 1, 1, 0, 0, 0, 0], teams_per_problem=4)
        global_std = (1.5 / 7) ** 0.5
        self.assertAlmostEqual(from_batch[0], -0.5 / (global_std + 1e-4))
        self.assertEqual(from_batch[4:], (0.0,) * 4)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
