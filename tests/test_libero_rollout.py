import unittest

import numpy as np

from vla_adapter.rollout import (
    GenerateConfig,
    TASK0_DESCRIPTION,
    TASK0_SUBGOAL_INSTRUCTIONS,
    TASK6_DESCRIPTION,
    TASK6_SECOND_SUBGOAL_INSTRUCTION,
    _instruction_mode_spec,
    _resolve_episode_ids,
    _run_episode,
)


class _FakeTaskEnv:
    def __init__(self, parent, allow_predicates=True):
        self.parent = parent
        self.allow_predicates = allow_predicates

    def _eval_predicate(self, predicate):
        self.parent.predicate_queries.append(predicate)
        if not self.allow_predicates:
            raise AssertionError("this rollout mode must not evaluate task predicates")
        expected_predicates = {
            ("in", "alphabet_soup_1", "basket_1_contain_region"),
            ("in", "tomato_sauce_1", "basket_1_contain_region"),
            ("on", "porcelain_mug_1", "plate_1"),
            ("on", "chocolate_pudding_1", "living_room_table_plate_right_region"),
        }
        if predicate not in expected_predicates:
            raise AssertionError(f"unexpected predicate: {predicate}")
        object_name = predicate[1]
        if object_name in {"alphabet_soup_1", "porcelain_mug_1"}:
            if self.parent.never_first_subgoal:
                return False
            if self.parent.transient_first_subgoal:
                return self.parent.action_steps == 1
            return self.parent.action_steps >= 1
        if object_name in {"tomato_sauce_1", "chocolate_pudding_1"}:
            return self.parent.action_steps >= 4
        raise AssertionError(f"unexpected predicate: {predicate}")


class _FakeEnv:
    def __init__(
        self,
        done_after=4,
        allow_predicates=True,
        transient_first_subgoal=False,
        never_first_subgoal=False,
    ):
        self.done_after = done_after
        self.action_steps = 0
        self.transient_first_subgoal = transient_first_subgoal
        self.never_first_subgoal = never_first_subgoal
        self.predicate_queries = []
        self.env = _FakeTaskEnv(self, allow_predicates=allow_predicates)

    @staticmethod
    def _obs():
        image = np.zeros((2, 2, 3), dtype=np.uint8)
        return {
            "agentview_image": image,
            "robot0_eye_in_hand_image": image,
        }

    def reset(self):
        self.action_steps = 0
        return self._obs()

    def set_init_state(self, _initial_state):
        return self._obs()

    def step(self, _action):
        self.action_steps += 1
        return self._obs(), 0.0, self.action_steps >= self.done_after, {}


class _FakePolicy:
    def __init__(self):
        self.instructions = []

    def predict_env_action_chunk(
        self,
        _primary,
        _wrist,
        instruction,
        _obs,
        execute_steps,
    ):
        self.instructions.append(instruction)
        return np.zeros((execute_steps, 7), dtype=np.float32)


class _PhaseFakePolicy:
    def __init__(self, env, completion_probabilities=()):
        self.env = env
        self.completion_probabilities = list(completion_probabilities)
        self.calls = []

    def _record(
        self,
        kind,
        instruction,
        active_subgoal,
        execute_steps,
        probability=None,
        apply_subgoal_conditioning=True,
    ):
        self.calls.append(
            {
                "kind": kind,
                "step": self.env.action_steps,
                "instruction": instruction,
                "active_subgoal": active_subgoal,
                "execute_steps": execute_steps,
                "probability": probability,
                "apply_subgoal_conditioning": apply_subgoal_conditioning,
            }
        )

    def predict_env_action_chunk(
        self,
        _primary,
        _wrist,
        instruction,
        _obs,
        execute_steps,
        active_subgoal=None,
        *,
        apply_subgoal_conditioning=True,
    ):
        self._record(
            "action",
            instruction,
            active_subgoal,
            execute_steps,
            apply_subgoal_conditioning=apply_subgoal_conditioning,
        )
        value = float(apply_subgoal_conditioning)
        return np.full((execute_steps, 7), value, dtype=np.float32)

    def predict_env_action_chunk_with_completion(
        self,
        _primary,
        _wrist,
        instruction,
        _obs,
        *,
        active_subgoal,
        execute_steps,
        apply_subgoal_conditioning=True,
    ):
        if not self.completion_probabilities:
            raise AssertionError("unexpected completion query")
        probability = self.completion_probabilities.pop(0)
        self._record(
            "joint",
            instruction,
            active_subgoal,
            execute_steps,
            probability,
            apply_subgoal_conditioning,
        )
        value = float(apply_subgoal_conditioning)
        return np.full((execute_steps, 7), value, dtype=np.float32), probability


def _dummy_action():
    return np.zeros(7, dtype=np.float32)


class RunEpisodeTest(unittest.TestCase):
    def test_episode_id_selection_preserves_explicit_ids_and_legacy_first_n(self):
        legacy_cfg = GenerateConfig(num_trials_per_task=3)
        self.assertEqual(
            _resolve_episode_ids(legacy_cfg, num_available=5),
            [0, 1, 2],
        )

        explicit_cfg = GenerateConfig(
            episode_ids="7,2:4,7",
            num_trials_per_task=1,
        )
        self.assertEqual(
            _resolve_episode_ids(explicit_cfg, num_available=8),
            [7, 2, 3, 4],
        )
        with self.assertRaisesRegex(ValueError, "exceeds maximum 6"):
            _resolve_episode_ids(explicit_cfg, num_available=7)

    def test_oracle_subgoals_switch_only_at_replan_boundary(self):
        cfg = GenerateConfig(
            task_suite_name="libero_10",
            num_steps_wait=0,
            num_open_loop_steps=2,
            instruction_mode="oracle_task0_subgoals",
        )
        env = _FakeEnv(done_after=4)
        policy = _FakePolicy()

        result = _run_episode(
            cfg,
            env,
            policy,
            TASK0_DESCRIPTION,
            np.zeros(1),
            _dummy_action,
            lambda image: image,
        )

        self.assertTrue(result.success)
        self.assertEqual(policy.instructions, list(TASK0_SUBGOAL_INSTRUCTIONS))
        self.assertEqual(result.phase_switch_step, 2)
        self.assertEqual(
            result.first_satisfied_step,
            {
                "alphabet_soup_in_basket": 1,
                "tomato_sauce_in_basket": 4,
            },
        )
        self.assertEqual(
            result.final_predicates,
            {
                "alphabet_soup_in_basket": True,
                "tomato_sauce_in_basket": True,
            },
        )
        self.assertFalse(result.first_subgoal_dislodged_after_switch)
        self.assertEqual([replan["step"] for replan in result.replans], [0, 2])
        self.assertFalse(result.summary(0, cfg.instruction_mode)["soup_dislodged_after_switch"])

    def test_default_mode_repeats_task_instruction_without_predicate_queries(self):
        cfg = GenerateConfig(
            task_suite_name="libero_10",
            num_steps_wait=0,
            num_open_loop_steps=2,
            instruction_mode="task",
        )
        env = _FakeEnv(done_after=3, allow_predicates=False)
        policy = _FakePolicy()

        result = _run_episode(
            cfg,
            env,
            policy,
            TASK0_DESCRIPTION,
            np.zeros(1),
            _dummy_action,
            lambda image: image,
        )

        self.assertTrue(result.success)
        self.assertEqual(policy.instructions, [TASK0_DESCRIPTION, TASK0_DESCRIPTION])
        self.assertIsNone(result.phase_switch_step)
        self.assertEqual(result.first_satisfied_step, {})
        self.assertEqual(result.final_predicates, {})
        self.assertEqual(result.replans, [])

    def test_after_soup_mode_preserves_compound_prompt_until_switch(self):
        cfg = GenerateConfig(
            task_suite_name="libero_10",
            num_steps_wait=0,
            num_open_loop_steps=2,
            instruction_mode="oracle_task0_after_soup",
        )
        env = _FakeEnv(done_after=4)
        policy = _FakePolicy()

        result = _run_episode(
            cfg,
            env,
            policy,
            TASK0_DESCRIPTION,
            np.zeros(1),
            _dummy_action,
            lambda image: image,
        )

        self.assertTrue(result.success)
        self.assertEqual(policy.instructions, [TASK0_DESCRIPTION, TASK0_SUBGOAL_INSTRUCTIONS[1]])
        self.assertEqual(result.phase_switch_step, 2)

    def test_transient_first_subgoal_satisfaction_is_latched_until_replan(self):
        cfg = GenerateConfig(
            task_suite_name="libero_10",
            num_steps_wait=0,
            num_open_loop_steps=2,
            instruction_mode="oracle_task0_after_soup",
        )
        env = _FakeEnv(done_after=4, transient_first_subgoal=True)
        policy = _FakePolicy()

        result = _run_episode(
            cfg,
            env,
            policy,
            TASK0_DESCRIPTION,
            np.zeros(1),
            _dummy_action,
            lambda image: image,
        )

        self.assertEqual(policy.instructions, [TASK0_DESCRIPTION, TASK0_SUBGOAL_INSTRUCTIONS[1]])
        self.assertEqual(result.phase_switch_step, 2)
        self.assertTrue(result.first_subgoal_dislodged_after_switch)

    def test_task6_after_mug_uses_task_specific_predicates_and_prompt(self):
        cfg = GenerateConfig(
            task_suite_name="libero_10",
            num_steps_wait=0,
            num_open_loop_steps=2,
            instruction_mode="oracle_task6_after_mug",
        )
        env = _FakeEnv(done_after=4)
        policy = _FakePolicy()

        result = _run_episode(
            cfg,
            env,
            policy,
            TASK6_DESCRIPTION,
            np.zeros(1),
            _dummy_action,
            lambda image: image,
        )

        self.assertTrue(result.success)
        self.assertEqual(policy.instructions, [TASK6_DESCRIPTION, TASK6_SECOND_SUBGOAL_INSTRUCTION])
        self.assertEqual(result.phase_switch_step, 2)
        self.assertEqual(
            result.first_satisfied_step,
            {
                "white_mug_on_plate": 1,
                "chocolate_pudding_right_of_plate": 4,
            },
        )
        self.assertNotIn("soup_dislodged_after_switch", result.summary(0, cfg.instruction_mode))

    def test_oracle_mode_does_not_switch_when_first_subgoal_is_never_satisfied(self):
        cfg = GenerateConfig(
            task_suite_name="libero_10",
            num_steps_wait=0,
            num_open_loop_steps=2,
            instruction_mode="oracle_task6_after_mug",
        )
        env = _FakeEnv(done_after=5, never_first_subgoal=True)
        policy = _FakePolicy()

        result = _run_episode(
            cfg,
            env,
            policy,
            TASK6_DESCRIPTION,
            np.zeros(1),
            _dummy_action,
            lambda image: image,
        )

        self.assertEqual(policy.instructions, [TASK6_DESCRIPTION] * 3)
        self.assertIsNone(result.phase_switch_step)
        self.assertIsNone(result.first_satisfied_step["white_mug_on_plate"])
        self.assertFalse(result.first_subgoal_dislodged_after_switch)

    def test_learned_phase_recomputes_switch_boundary_with_auditable_predicates(self):
        cfg = GenerateConfig(
            task_suite_name="libero_10",
            num_steps_wait=0,
            num_open_loop_steps=2,
            phase_source="learned",
            completion_threshold=0.7,
            completion_confirmations=1,
        )
        env = _FakeEnv(done_after=4)
        policy = _PhaseFakePolicy(env, completion_probabilities=[0.2, 0.8])

        result = _run_episode(
            cfg,
            env,
            policy,
            TASK0_DESCRIPTION,
            np.zeros(1),
            _dummy_action,
            lambda image: image,
            task_id=0,
        )

        self.assertTrue(result.success)
        self.assertEqual(len(env.predicate_queries), 16)
        self.assertEqual([call["kind"] for call in policy.calls], ["joint", "joint", "action"])
        self.assertEqual([call["step"] for call in policy.calls], [0, 2, 2])
        self.assertTrue(all(call["apply_subgoal_conditioning"] for call in policy.calls))
        self.assertTrue(all(call["instruction"] == TASK0_DESCRIPTION for call in policy.calls))
        self.assertEqual(
            [call["active_subgoal"] for call in policy.calls],
            [
                TASK0_SUBGOAL_INSTRUCTIONS[0],
                TASK0_SUBGOAL_INSTRUCTIONS[0],
                TASK0_SUBGOAL_INSTRUCTIONS[1],
            ],
        )
        self.assertEqual(result.phase_switch_step, 2)
        self.assertFalse(result.replans[0]["phase_switched"])
        self.assertTrue(result.replans[1]["phase_switched"])
        self.assertTrue(result.replans[1]["action_chunk_recomputed"])
        self.assertEqual(result.replans[1]["active_subgoal"], TASK0_SUBGOAL_INSTRUCTIONS[1])
        self.assertAlmostEqual(result.replans[1]["completion_probability"], 0.8)
        self.assertFalse(result.replans[1]["predicate_telemetry_used_for_control"])
        self.assertEqual(result.first_satisfied_step["alphabet_soup_in_basket"], 1)

    def test_phase2_only_learned_bypasses_phase0_and_conditions_switch_boundary(self):
        cfg = GenerateConfig(
            task_suite_name="libero_10",
            num_steps_wait=0,
            num_open_loop_steps=2,
            phase_source="learned",
            active_subgoal_scope="phase2_only",
            completion_threshold=0.7,
        )
        env = _FakeEnv(done_after=4)
        policy = _PhaseFakePolicy(env, completion_probabilities=[0.2, 0.8])

        result = _run_episode(
            cfg,
            env,
            policy,
            TASK0_DESCRIPTION,
            np.zeros(1),
            _dummy_action,
            lambda image: image,
            task_id=0,
        )

        self.assertEqual([call["kind"] for call in policy.calls], ["joint", "joint", "action"])
        self.assertEqual([call["step"] for call in policy.calls], [0, 2, 2])
        self.assertEqual(
            [call["apply_subgoal_conditioning"] for call in policy.calls],
            [False, False, True],
        )
        self.assertTrue(all(call["instruction"] == TASK0_DESCRIPTION for call in policy.calls))
        self.assertEqual(
            [call["active_subgoal"] for call in policy.calls],
            [
                TASK0_SUBGOAL_INSTRUCTIONS[0],
                TASK0_SUBGOAL_INSTRUCTIONS[0],
                TASK0_SUBGOAL_INSTRUCTIONS[1],
            ],
        )
        self.assertEqual(result.phase_switch_step, 2)
        self.assertEqual(
            [replan["detector_action_apply_subgoal_conditioning"] for replan in result.replans],
            [False, False],
        )
        self.assertEqual(
            [replan["apply_subgoal_conditioning"] for replan in result.replans],
            [False, True],
        )
        self.assertTrue(result.replans[1]["action_chunk_recomputed"])

    def test_none_and_phase2_only_match_before_switch_and_on_no_switch_episodes(self):
        def run(scope, probabilities, done_after):
            cfg = GenerateConfig(
                task_suite_name="libero_10",
                num_steps_wait=0,
                num_open_loop_steps=2,
                phase_source="learned",
                active_subgoal_scope=scope,
                completion_threshold=0.7,
            )
            env = _FakeEnv(done_after=done_after)
            policy = _PhaseFakePolicy(env, completion_probabilities=probabilities)
            result = _run_episode(
                cfg,
                env,
                policy,
                TASK0_DESCRIPTION,
                np.zeros(1),
                _dummy_action,
                lambda image: image,
                task_id=0,
            )
            return policy.calls, result

        none_calls, none_result = run("none", [0.2, 0.8], 4)
        phase2_calls, phase2_result = run("phase2_only", [0.2, 0.8], 4)
        self.assertEqual(none_result.phase_switch_step, phase2_result.phase_switch_step)
        self.assertEqual(none_result.phase_switch_step, 2)
        self.assertEqual(
            none_result.executed_actions[: none_result.phase_switch_step],
            phase2_result.executed_actions[: phase2_result.phase_switch_step],
        )
        self.assertEqual(
            [call["probability"] for call in none_calls if call["kind"] == "joint"],
            [call["probability"] for call in phase2_calls if call["kind"] == "joint"],
        )
        self.assertFalse(none_result.replans[1]["action_chunk_recomputed"])
        self.assertTrue(phase2_result.replans[1]["action_chunk_recomputed"])

        none_calls, none_result = run("none", [0.2, 0.3, 0.4], 5)
        phase2_calls, phase2_result = run("phase2_only", [0.2, 0.3, 0.4], 5)
        self.assertIsNone(none_result.phase_switch_step)
        self.assertIsNone(phase2_result.phase_switch_step)
        self.assertEqual(none_calls, phase2_calls)
        self.assertEqual(none_result.executed_actions, phase2_result.executed_actions)

    def test_learned_control_is_invariant_to_predicate_telemetry(self):
        cfg = GenerateConfig(
            task_suite_name="libero_10",
            num_steps_wait=0,
            num_open_loop_steps=2,
            phase_source="learned",
            completion_threshold=0.7,
        )

        def run(never_first_subgoal):
            env = _FakeEnv(done_after=6, never_first_subgoal=never_first_subgoal)
            policy = _PhaseFakePolicy(env, completion_probabilities=[0.2, 0.8])
            result = _run_episode(
                cfg,
                env,
                policy,
                TASK0_DESCRIPTION,
                np.zeros(1),
                _dummy_action,
                lambda image: image,
                task_id=0,
            )
            decisions = [
                (
                    replan["step"],
                    replan["phase"],
                    replan["phase_switched"],
                    replan["active_subgoal"],
                    replan["completion_probability"],
                )
                for replan in result.replans
            ]
            return policy.calls, decisions, result

        true_calls, true_decisions, true_result = run(False)
        false_calls, false_decisions, false_result = run(True)

        self.assertEqual(true_calls, false_calls)
        self.assertEqual(true_decisions, false_decisions)
        self.assertEqual(true_result.phase_switch_step, false_result.phase_switch_step)
        self.assertEqual(true_result.phase_switch_step, 2)
        self.assertEqual(true_result.first_satisfied_step["alphabet_soup_in_basket"], 1)
        self.assertIsNone(false_result.first_satisfied_step["alphabet_soup_in_basket"])

    def test_learned_confirmations_are_consecutive_and_phase_is_latched(self):
        cfg = GenerateConfig(
            task_suite_name="libero_10",
            num_steps_wait=0,
            num_open_loop_steps=2,
            phase_source="learned",
            completion_threshold=0.7,
            completion_confirmations=2,
        )
        env = _FakeEnv(done_after=10)
        policy = _PhaseFakePolicy(env, completion_probabilities=[0.8, 0.4, 0.9, 0.95])

        result = _run_episode(
            cfg,
            env,
            policy,
            TASK6_DESCRIPTION,
            np.zeros(1),
            _dummy_action,
            lambda image: image,
            task_id=6,
        )

        joint_calls = [call for call in policy.calls if call["kind"] == "joint"]
        action_calls = [call for call in policy.calls if call["kind"] == "action"]
        self.assertEqual([call["step"] for call in joint_calls], [0, 2, 4, 6])
        self.assertEqual([call["step"] for call in action_calls], [6, 8])
        self.assertEqual(result.phase_switch_step, 6)
        self.assertEqual(
            [replan["completion_confirmation_count"] for replan in result.replans],
            [1, 0, 1, 2, 2],
        )
        self.assertEqual([replan["phase"] for replan in result.replans], [0, 0, 0, 1, 1])
        self.assertTrue(all(call["instruction"] == TASK6_DESCRIPTION for call in policy.calls))
        self.assertTrue(
            all(
                call["active_subgoal"] == TASK6_SECOND_SUBGOAL_INSTRUCTION
                for call in action_calls
            )
        )
        self.assertGreater(len(env.predicate_queries), 0)

    def test_oracle_phase_uses_predicate_only_for_latch_and_joint_action_conditioning(self):
        cfg = GenerateConfig(
            task_suite_name="libero_10",
            num_steps_wait=0,
            num_open_loop_steps=2,
            phase_source="oracle",
        )
        env = _FakeEnv(done_after=4)
        policy = _PhaseFakePolicy(env)

        result = _run_episode(
            cfg,
            env,
            policy,
            TASK0_DESCRIPTION,
            np.zeros(1),
            _dummy_action,
            lambda image: image,
            task_id=0,
        )

        self.assertEqual([call["kind"] for call in policy.calls], ["action", "action"])
        self.assertTrue(all(call["instruction"] == TASK0_DESCRIPTION for call in policy.calls))
        self.assertTrue(all(call["apply_subgoal_conditioning"] for call in policy.calls))
        self.assertEqual(
            [call["active_subgoal"] for call in policy.calls],
            list(TASK0_SUBGOAL_INSTRUCTIONS),
        )
        first_predicate = ("in", "alphabet_soup_1", "basket_1_contain_region")
        second_predicate = ("in", "tomato_sauce_1", "basket_1_contain_region")
        self.assertEqual(env.predicate_queries.count(first_predicate), 8)
        self.assertEqual(env.predicate_queries.count(second_predicate), 8)
        self.assertEqual(result.phase_switch_step, 2)
        self.assertFalse(result.replans[0]["oracle_first_subgoal_satisfied"])
        self.assertTrue(result.replans[1]["oracle_first_subgoal_satisfied"])
        self.assertIsNone(result.replans[1]["completion_probability"])

    def test_phase2_only_oracle_bypasses_phase0_and_conditions_phase2(self):
        cfg = GenerateConfig(
            task_suite_name="libero_10",
            num_steps_wait=0,
            num_open_loop_steps=2,
            phase_source="oracle",
            active_subgoal_scope="phase2_only",
        )
        env = _FakeEnv(done_after=4)
        policy = _PhaseFakePolicy(env)

        result = _run_episode(
            cfg,
            env,
            policy,
            TASK0_DESCRIPTION,
            np.zeros(1),
            _dummy_action,
            lambda image: image,
            task_id=0,
        )

        self.assertEqual([call["kind"] for call in policy.calls], ["action", "action"])
        self.assertEqual(
            [call["apply_subgoal_conditioning"] for call in policy.calls],
            [False, True],
        )
        self.assertEqual(
            [call["active_subgoal"] for call in policy.calls],
            list(TASK0_SUBGOAL_INSTRUCTIONS),
        )
        self.assertTrue(all(call["instruction"] == TASK0_DESCRIPTION for call in policy.calls))
        self.assertEqual(result.phase_switch_step, 2)
        self.assertEqual(
            [replan["apply_subgoal_conditioning"] for replan in result.replans],
            [False, True],
        )

    def test_none_scope_oracle_bypasses_both_phases(self):
        cfg = GenerateConfig(
            task_suite_name="libero_10",
            num_steps_wait=0,
            num_open_loop_steps=2,
            phase_source="oracle",
            active_subgoal_scope="none",
        )
        env = _FakeEnv(done_after=4)
        policy = _PhaseFakePolicy(env)

        result = _run_episode(
            cfg,
            env,
            policy,
            TASK0_DESCRIPTION,
            np.zeros(1),
            _dummy_action,
            lambda image: image,
            task_id=0,
        )

        self.assertEqual(result.phase_switch_step, 2)
        self.assertEqual(
            [call["apply_subgoal_conditioning"] for call in policy.calls],
            [False, False],
        )
        self.assertEqual(
            [replan["apply_subgoal_conditioning"] for replan in result.replans],
            [False, False],
        )

    def test_oracle_none_and_phase2_only_match_on_no_switch_episode(self):
        def run(scope):
            cfg = GenerateConfig(
                task_suite_name="libero_10",
                num_steps_wait=0,
                num_open_loop_steps=2,
                phase_source="oracle",
                active_subgoal_scope=scope,
            )
            env = _FakeEnv(done_after=5, never_first_subgoal=True)
            policy = _PhaseFakePolicy(env)
            result = _run_episode(
                cfg,
                env,
                policy,
                TASK0_DESCRIPTION,
                np.zeros(1),
                _dummy_action,
                lambda image: image,
                task_id=0,
            )
            return policy.calls, result

        none_calls, none_result = run("none")
        phase2_calls, phase2_result = run("phase2_only")
        self.assertIsNone(none_result.phase_switch_step)
        self.assertIsNone(phase2_result.phase_switch_step)
        self.assertEqual(none_calls, phase2_calls)
        self.assertEqual(none_result.executed_actions, phase2_result.executed_actions)

    def test_phase_source_rejects_legacy_oracle_mode_and_description_mismatch(self):
        incompatible = GenerateConfig(
            task_suite_name="libero_10",
            num_steps_wait=0,
            num_open_loop_steps=2,
            phase_source="learned",
            instruction_mode="oracle_task0_after_soup",
        )
        with self.assertRaisesRegex(ValueError, "incompatible"):
            _run_episode(
                incompatible,
                _FakeEnv(done_after=1),
                _PhaseFakePolicy(_FakeEnv(done_after=1), [0.0]),
                TASK0_DESCRIPTION,
                np.zeros(1),
                _dummy_action,
                lambda image: image,
                task_id=0,
            )

        mismatched = GenerateConfig(
            task_suite_name="libero_10",
            num_steps_wait=0,
            num_open_loop_steps=2,
            phase_source="oracle",
        )
        with self.assertRaisesRegex(ValueError, "expected description"):
            _run_episode(
                mismatched,
                _FakeEnv(done_after=1),
                _PhaseFakePolicy(_FakeEnv(done_after=1)),
                TASK6_DESCRIPTION,
                np.zeros(1),
                _dummy_action,
                lambda image: image,
                task_id=0,
            )

    def test_unknown_instruction_mode_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown instruction mode"):
            _instruction_mode_spec("oracle_unknown")


if __name__ == "__main__":
    unittest.main()
