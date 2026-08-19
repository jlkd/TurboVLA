import tempfile
import unittest
from pathlib import Path

from scripts.libero.visualize_subgoal_tracker import (
    RolloutRun,
    baseline_outcomes_from_text,
    paired_flip_counts,
    render_tracker_figure,
    rollout_runs_from_payload,
    shared_matched_episode_ids,
    training_run_from_payload,
)


def _training_payload(arm="learned_tracker"):
    threshold_rows = [
        {"task_id": 0, "demo_id": 1, "status": "on_time", "delay_replans": 0.0},
        {"task_id": 0, "demo_id": 3, "status": "early", "delay_replans": -1.0},
        {"task_id": 6, "demo_id": 1, "status": "delayed", "delay_replans": 1.0},
        {"task_id": 6, "demo_id": 3, "status": "miss", "delay_replans": None},
    ]
    return {
        "best_step": 50,
        "best_validation": {
            "first_subgoal_threshold": {
                "threshold": 0.7,
                "episodes": 4,
                "per_episode": threshold_rows,
            }
        },
        "history": [
            {
                "step": 25,
                "action_l1": 0.20,
                "completion_first": {"auroc": 0.70, "auprc": 0.65},
            },
            {
                "step": 50,
                "action_l1": 0.12,
                "completion_first": {"auroc": 0.88, "auprc": 0.82},
            },
        ],
        "args": {"arm": arm},
    }


class TrackerVisualizationTest(unittest.TestCase):
    def test_training_schema_extracts_curves_and_task_statuses(self):
        run = training_run_from_payload(
            _training_payload(),
            "Learned tracker",
            expected_arm="learned_tracker",
        )

        self.assertEqual(run.steps, (25, 50))
        self.assertEqual(run.action_l1, (0.20, 0.12))
        self.assertEqual(run.first_auroc, (0.70, 0.88))
        self.assertAlmostEqual(run.threshold, 0.7)
        self.assertEqual(run.status_counts[0]["on_time"], 1)
        self.assertEqual(run.status_counts[0]["early"], 1)
        self.assertEqual(run.status_counts[6]["delayed"], 1)
        self.assertEqual(run.status_counts[6]["miss"], 1)

    def test_rollout_and_log_pair_by_exact_episode_ids(self):
        baseline = baseline_outcomes_from_text(
            "task=0 episode=1 success=False\n"
            "task=0 episode=3 success=True\n"
            "task=0 episode=8 success=False\n"
        )
        payload = {
            "tasks": [
                {
                    "task_id": 0,
                    "episodes": 2,
                    "successes": 1,
                    "episode_results": [
                        {"episode_idx": 8, "success": True},
                        {"episode_idx": 3, "success": False},
                    ],
                }
            ]
        }
        run = rollout_runs_from_payload(payload, "learned", expected_task_id=0)[0]
        shared = shared_matched_episode_ids(baseline[0], {"learned": run.outcomes})
        flips = paired_flip_counts(baseline[0], run.outcomes, shared)

        self.assertEqual(shared, (3, 8))
        self.assertEqual(flips["fixed"], (8,))
        self.assertEqual(flips["regressed"], (3,))

    def test_candidate_ids_absent_from_baseline_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "absent from the exact baseline"):
            shared_matched_episode_ids(
                {1: True},
                {"learned": {1: True, 2: False}},
            )

    def test_offline_only_render_writes_png_and_svg(self):
        control = training_run_from_payload(
            _training_payload("continued_bc"),
            "Continued BC",
            expected_arm="continued_bc",
        )
        learned = training_run_from_payload(
            _training_payload(),
            "Learned tracker",
            expected_arm="learned_tracker",
        )
        baseline = {
            0: {1: False, 3: True},
            6: {1: True, 3: False},
        }
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "tracker.png"
            png_path, svg_path = render_tracker_figure(
                output,
                control,
                learned,
                baseline,
                {
                    "control": {},
                    "learned": {},
                    "oracle": {},
                },
            )
            self.assertGreater(png_path.stat().st_size, 1000)
            self.assertGreater(svg_path.stat().st_size, 1000)

    def test_online_render_accepts_optional_per_task_rollout(self):
        control = training_run_from_payload(
            _training_payload("continued_bc"),
            "Continued BC",
            expected_arm="continued_bc",
        )
        learned = training_run_from_payload(
            _training_payload(),
            "Learned tracker",
            expected_arm="learned_tracker",
        )
        baseline = {0: {1: False, 3: True}, 6: {1: True, 3: False}}
        learned_rollout = RolloutRun(
            method="learned",
            task_id=0,
            outcomes={1: True, 3: True},
            source="synthetic",
        )
        with tempfile.TemporaryDirectory() as directory:
            png_path, svg_path = render_tracker_figure(
                Path(directory) / "tracker",
                control,
                learned,
                baseline,
                {"learned": {0: learned_rollout}},
            )
            self.assertTrue(png_path.is_file())
            self.assertTrue(svg_path.is_file())


if __name__ == "__main__":
    unittest.main()
