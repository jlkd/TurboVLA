import unittest

import numpy as np
import torch

from turbovla.evaluation.policy import TurboVLAPolicy
from turbovla.evaluation.suite_policy import TurboVLAPolicy as SuiteTurboVLAPolicy


class _RecordingModel:
    subgoal_film = object()
    completion_head = object()

    def __init__(self):
        self.calls = []

    def __call__(
        self,
        instructions,
        _samples,
        _states,
        active_subgoals=None,
        *,
        apply_subgoal_conditioning=True,
    ):
        self.calls.append(("action", active_subgoals, apply_subgoal_conditioning))
        value = float(active_subgoals is not None and apply_subgoal_conditioning)
        return torch.full((1, 2, 7), value, dtype=torch.float32)

    def forward_with_completion(
        self,
        _instructions,
        _samples,
        _states,
        active_subgoals,
        *,
        apply_subgoal_conditioning=True,
    ):
        self.calls.append(("joint", active_subgoals, apply_subgoal_conditioning))
        value = float(apply_subgoal_conditioning)
        actions = torch.full((1, 2, 7), value, dtype=torch.float32)
        return actions, torch.zeros(1, dtype=torch.float32)


def _mock_policy():
    policy = object.__new__(TurboVLAPolicy)
    policy.model = _RecordingModel()
    policy.model_dtype = torch.float32
    policy.precision = "fp32"
    policy._build_batch = lambda _primary, _wrist, _states: (
        {"dinov3": torch.zeros(1, 2, 3, 2, 2)},
        torch.zeros(1, 8),
    )
    policy._prepare_model_inputs = lambda samples, states: (samples, states)
    return policy


class SubgoalPolicyTest(unittest.TestCase):
    def test_action_and_joint_policy_paths_forward_conditioning_bypass(self):
        policy = _mock_policy()
        image = np.zeros((2, 2, 3), dtype=np.uint8)
        state = np.zeros(8, dtype=np.float32)

        full_instruction = policy.predict_normalized_action_chunk(
            image,
            image,
            "full task",
            state,
        )
        bypassed = policy.predict_normalized_action_chunk(
            image,
            image,
            "full task",
            state,
            active_subgoal="phase one",
            apply_subgoal_conditioning=False,
        )
        conditioned = policy.predict_normalized_action_chunk(
            image,
            image,
            "full task",
            state,
            active_subgoal="phase two",
            apply_subgoal_conditioning=True,
        )
        joint_bypassed, probability = policy.predict_normalized_action_chunk_with_completion(
            image,
            image,
            "full task",
            state,
            "phase one",
            apply_subgoal_conditioning=False,
        )

        np.testing.assert_array_equal(bypassed, full_instruction)
        np.testing.assert_array_equal(joint_bypassed, full_instruction)
        self.assertFalse(np.array_equal(conditioned, full_instruction))
        self.assertEqual(probability, 0.5)
        self.assertEqual(
            policy.model.calls,
            [
                ("action", None, True),
                ("action", ["phase one"], False),
                ("action", ["phase two"], True),
                ("joint", ["phase one"], False),
            ],
        )

    def test_environment_wrappers_forward_conditioning_flag(self):
        calls = []

        def normalized(*_args, **kwargs):
            calls.append(kwargs["apply_subgoal_conditioning"])
            return np.zeros((2, 7), dtype=np.float32)

        def normalized_with_completion(*_args, **kwargs):
            calls.append(kwargs["apply_subgoal_conditioning"])
            return np.zeros((2, 7), dtype=np.float32), 0.5

        base_policy = object.__new__(TurboVLAPolicy)
        base_policy.predict_normalized_action_chunk = normalized
        base_policy.predict_env_action_chunk(
            np.zeros((1, 1, 3), dtype=np.uint8),
            np.zeros((1, 1, 3), dtype=np.uint8),
            "task",
            np.zeros(8, dtype=np.float32),
            active_subgoal="phase one",
            apply_subgoal_conditioning=False,
        )
        base_policy.predict_normalized_action_chunk_with_completion = normalized_with_completion
        base_policy.predict_env_action_chunk_with_completion(
            np.zeros((1, 1, 3), dtype=np.uint8),
            np.zeros((1, 1, 3), dtype=np.uint8),
            "task",
            np.zeros(8, dtype=np.float32),
            active_subgoal="phase one",
            apply_subgoal_conditioning=False,
        )

        suite_policy = object.__new__(SuiteTurboVLAPolicy)
        suite_policy.predict_normalized_action_chunk = normalized
        suite_policy._normalized_row_to_env_action = lambda row: row
        suite_policy.predict_env_action_chunk(
            np.zeros((1, 1, 3), dtype=np.uint8),
            np.zeros((1, 1, 3), dtype=np.uint8),
            "task",
            np.zeros(8, dtype=np.float32),
            active_subgoal="phase one",
            apply_subgoal_conditioning=False,
        )

        self.assertEqual(calls, [False, False, False])


if __name__ == "__main__":
    unittest.main()
