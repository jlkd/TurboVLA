import unittest

import numpy as np

from turbovla.subgoals import (
    PredicateTrace,
    build_action_chunk,
    direct_state_pair,
    filter_noop_actions,
    get_subgoal_task_spec,
    is_noop_action,
    parse_index_spec,
)


class SubgoalSpecificationTest(unittest.TestCase):
    def test_task_zero_matches_libero_long_goal(self):
        spec = get_subgoal_task_spec(0)

        self.assertEqual(
            spec.task_description,
            "put both the alphabet soup and the tomato sauce in the basket",
        )
        self.assertEqual(
            spec.predicates,
            (
                ("in", "alphabet_soup_1", "basket_1_contain_region"),
                ("in", "tomato_sauce_1", "basket_1_contain_region"),
            ),
        )

    def test_task_six_matches_libero_long_goal(self):
        spec = get_subgoal_task_spec(6)

        self.assertEqual(
            spec.task_description,
            "put the white mug on the plate and put the chocolate pudding "
            "to the right of the plate",
        )
        self.assertEqual(
            spec.predicates,
            (
                ("on", "porcelain_mug_1", "plate_1"),
                (
                    "on",
                    "chocolate_pudding_1",
                    "living_room_table_plate_right_region",
                ),
            ),
        )

    def test_only_explicitly_supported_tasks_are_accepted(self):
        with self.assertRaisesRegex(ValueError, "unsupported subgoal task 1"):
            get_subgoal_task_spec(1)


class IndexParsingTest(unittest.TestCase):
    def test_comma_ranges_are_inclusive_deduplicated_and_ordered(self):
        self.assertEqual(parse_index_spec("3,0:2,2,7-8"), [3, 0, 1, 2, 7, 8])

    def test_bounds_and_descending_ranges_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "descending range"):
            parse_index_spec("3:1")
        with self.assertRaisesRegex(ValueError, "exceeds maximum"):
            parse_index_spec("50", maximum=49)


class NoopFilteringTest(unittest.TestCase):
    @staticmethod
    def _action(arm_value, gripper):
        return np.asarray([arm_value, 0, 0, 0, 0, 0, gripper], dtype=np.float32)

    def test_first_near_zero_action_ignores_gripper(self):
        self.assertTrue(is_noop_action(self._action(0.0, 1.0)))
        self.assertFalse(is_noop_action(self._action(2e-4, 1.0)))

    def test_later_near_zero_action_is_kept_when_gripper_changes(self):
        previous = self._action(0.2, -1.0)

        self.assertTrue(is_noop_action(self._action(0.0, -1.0), previous))
        self.assertFalse(is_noop_action(self._action(0.0, 1.0), previous))

    def test_filter_compares_against_previous_kept_not_previous_raw_action(self):
        actions = np.stack(
            [
                self._action(0.0, -1.0),  # removed first no-op
                self._action(0.2, -1.0),  # kept
                self._action(0.0, -1.0),  # removed, same gripper as kept
                self._action(0.0, 1.0),  # kept gripper transition
                self._action(0.0, 1.0),  # removed, same as previous kept
                self._action(-0.2, 1.0),  # kept arm motion
            ]
        )

        indices, kept = filter_noop_actions(actions)

        np.testing.assert_array_equal(indices, np.asarray([1, 3, 5]))
        np.testing.assert_array_equal(kept, actions[[1, 3, 5]])


class ActionChunkTest(unittest.TestCase):
    def setUp(self):
        self.actions = np.arange(5 * 7, dtype=np.float32).reshape(5, 7)

    def test_full_chunk_has_all_valid_mask_entries(self):
        chunk, mask = build_action_chunk(self.actions, 1, horizon=3)

        np.testing.assert_array_equal(chunk, self.actions[1:4])
        np.testing.assert_array_equal(mask, np.ones(3, dtype=np.float32))

    def test_tail_chunk_repeats_last_action_and_masks_padding(self):
        chunk, mask = build_action_chunk(self.actions, 3, horizon=4)

        expected = np.stack(
            [self.actions[3], self.actions[4], self.actions[4], self.actions[4]]
        )
        np.testing.assert_array_equal(chunk, expected)
        np.testing.assert_array_equal(mask, np.asarray([1, 1, 0, 0], dtype=np.float32))


class DirectStateAlignmentTest(unittest.TestCase):
    def test_post_state_uses_next_raw_index_not_next_kept_index(self):
        kept_source_indices = [1, 3, 5]

        pairs = [direct_state_pair(index, state_count=6) for index in kept_source_indices]

        self.assertEqual(pairs, [(1, 2), (3, 4), (5, None)])

    def test_missing_pre_state_is_rejected(self):
        with self.assertRaisesRegex(IndexError, "no aligned pre-action state"):
            direct_state_pair(4, state_count=4)


class PredicateTraceTest(unittest.TestCase):
    NAMES = ("first", "second")

    def test_instantaneous_truth_can_flicker_without_clearing_phase_latch(self):
        trace = PredicateTrace(self.NAMES)

        self.assertEqual(trace.observe({"first": False, "second": False}, tick=0), (False, False))
        self.assertEqual(trace.phase, 0)
        trace.observe({"first": True, "second": False}, tick=1)
        self.assertEqual(trace.phase, 1)
        current = trace.observe({"first": False, "second": False}, tick=2)

        self.assertEqual(current, (False, False))
        self.assertEqual(trace.phase, 1)
        self.assertTrue(trace.first_false_after_latch)
        self.assertEqual(trace.first_satisfied_tick, 1)

    def test_canonical_completion_requires_strict_first_then_second_order(self):
        trace = PredicateTrace(self.NAMES)
        trace.observe({"first": True, "second": False}, tick=10)
        trace.observe({"first": False, "second": True}, tick=13)

        self.assertTrue(trace.complete)
        self.assertTrue(trace.first_before_second)
        self.assertEqual(trace.first_satisfied_tick, 10)
        self.assertEqual(trace.second_satisfied_tick, 13)

    def test_reversed_and_simultaneous_completions_are_not_canonical(self):
        reversed_trace = PredicateTrace(self.NAMES)
        reversed_trace.observe({"first": False, "second": True}, tick=1)
        reversed_trace.observe({"first": True, "second": False}, tick=2)
        self.assertTrue(reversed_trace.complete)
        self.assertFalse(reversed_trace.first_before_second)

        simultaneous = PredicateTrace(self.NAMES)
        simultaneous.observe({"first": True, "second": True}, tick=3)
        self.assertTrue(simultaneous.complete)
        self.assertFalse(simultaneous.first_before_second)


if __name__ == "__main__":
    unittest.main()
