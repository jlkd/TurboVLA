import tempfile
import unittest
from pathlib import Path

from scripts.libero.visualize_subgoal_phase_telemetry import (
    OfflineSummary,
    baseline_outcomes_from_text,
    category_counts,
    classify_phase_episode,
    render_phase_telemetry_figure,
    telemetry_runs_from_payload,
)


def _payload():
    rows = [
        {
            "episode_idx": 0,
            "success": False,
            "first_satisfied_step": {"first": None, "second": None},
            "phase_switch_step": 12,
        },
        {
            "episode_idx": 1,
            "success": True,
            "first_satisfied_step": {"first": 12, "second": 40},
            "phase_switch_step": 24,
        },
        {
            "episode_idx": 2,
            "success": False,
            "first_satisfied_step": {"first": 12, "second": None},
            "phase_switch_step": 36,
        },
        {
            "episode_idx": 3,
            "success": False,
            "first_satisfied_step": {"first": 12, "second": None},
            "phase_switch_step": None,
        },
        {
            "episode_idx": 4,
            "success": False,
            "first_satisfied_step": {"first": None, "second": None},
            "phase_switch_step": None,
        },
    ]
    return {
        "phase_source": "learned",
        "phase_predicate_telemetry": True,
        "predicate_telemetry_used_for_control": False,
        "subgoal_task_specs": {"0": {"predicate_names": ["first", "second"]}},
        "tasks": [
            {
                "task_id": 0,
                "episodes": len(rows),
                "successes": 1,
                "episode_results": rows,
            }
        ],
    }


class PhaseTelemetryVisualizationTest(unittest.TestCase):
    def test_phase_classification_is_mutually_exclusive(self):
        self.assertEqual(classify_phase_episode(None, 12, False), ("false_early", None))
        self.assertEqual(classify_phase_episode(24, 12, False), ("false_early", None))
        self.assertEqual(classify_phase_episode(12, 12, True), ("valid_success", 0))
        self.assertEqual(classify_phase_episode(12, 24, False), ("valid_failure", 12))
        self.assertEqual(classify_phase_episode(12, None, False), ("reached_missed", None))
        self.assertEqual(classify_phase_episode(None, None, False), ("no_reach_no_switch", None))

    def test_payload_uses_first_declared_predicate(self):
        run = telemetry_runs_from_payload(_payload())[0]
        counts = category_counts(run)

        self.assertEqual(run.first_predicate, "first")
        self.assertEqual(counts["false_early"], 1)
        self.assertEqual(counts["valid_success"], 1)
        self.assertEqual(counts["valid_failure"], 1)
        self.assertEqual(counts["reached_missed"], 1)
        self.assertEqual(counts["no_reach_no_switch"], 1)
        self.assertEqual(run.episodes[1].switch_delay_actions, 12)

    def test_oracle_phase_payload_is_rejected(self):
        payload = _payload()
        payload["phase_source"] = "oracle"
        with self.assertRaisesRegex(ValueError, "learned phase-source"):
            telemetry_runs_from_payload(payload)

    def test_render_writes_png_and_svg(self):
        run = telemetry_runs_from_payload(_payload())[0]
        baseline = baseline_outcomes_from_text(
            "task=0 episode=0 success=False\n"
            "task=0 episode=1 success=True\n"
            "task=0 episode=2 success=False\n"
            "task=0 episode=3 success=True\n"
            "task=0 episode=4 success=False\n"
        )
        offline = OfflineSummary(
            first_auroc=0.99,
            first_auprc=0.98,
            threshold=0.9,
            episodes=5,
            early=0,
            misses=0,
        )
        with tempfile.TemporaryDirectory() as directory:
            png_path, svg_path = render_phase_telemetry_figure(
                Path(directory) / "phase-telemetry",
                offline,
                {0: run},
                baseline,
            )
            self.assertGreater(png_path.stat().st_size, 1000)
            self.assertGreater(svg_path.stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
