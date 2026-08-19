import json
import tempfile
import unittest
from pathlib import Path

from scripts.libero.visualize_libero_retention import (
    baseline_outcomes_from_text,
    build_retention_summary,
    evaluation_run_from_payload,
    summary_to_markdown,
    write_retention_outputs,
)


TASK_IDS = tuple(range(10))


def _baseline_outcomes():
    return {task_id: {1: True, 0: False} for task_id in TASK_IDS}


def _candidate_outcomes():
    outcomes = _baseline_outcomes()
    outcomes[0] = {1: True, 0: True}
    outcomes[1] = {1: False, 0: False}
    return outcomes


def _payload(
    outcomes,
    *,
    checkpoint="candidate.pth",
    include_episode_results=True,
    phase_source="none",
    active_subgoal_scope="all",
    reverse_tasks=False,
):
    task_ids = list(outcomes)
    if reverse_tasks:
        task_ids.reverse()
    tasks = []
    for task_id in task_ids:
        task_outcomes = outcomes[task_id]
        task = {
            "task_id": task_id,
            "task_description": f"task description {task_id}",
            "episodes": len(task_outcomes),
            "successes": sum(task_outcomes.values()),
            "success_rate": sum(task_outcomes.values()) / len(task_outcomes),
        }
        if include_episode_results:
            task["episode_results"] = [
                {"episode_idx": episode_id, "success": success}
                for episode_id, success in reversed(tuple(task_outcomes.items()))
            ]
        tasks.append(task)
    total_episodes = sum(len(task_outcomes) for task_outcomes in outcomes.values())
    total_successes = sum(sum(task_outcomes.values()) for task_outcomes in outcomes.values())
    return {
        "script": "turbovla_libero_evaluation",
        "ckpt_path": checkpoint,
        "task_suite_name": "libero_10",
        "requested_task_ids": list(TASK_IDS),
        "requested_episode_ids": None,
        "num_trials_per_task": 2,
        "num_open_loop_steps": 12,
        "instruction_mode": "task",
        "phase_source": phase_source,
        "active_subgoal_scope": active_subgoal_scope,
        "phase_predicate_telemetry": False,
        "predicate_telemetry_used_for_control": False,
        "subgoal_task_specs": {},
        "seed": 7,
        "precision": "bf16",
        "dinov3_output_hidden_states": False,
        "tasks": tasks,
        "total_episodes": total_episodes,
        "total_successes": total_successes,
        "overall_success_rate": total_successes / total_episodes,
    }


def _runs(candidate_outcomes=None):
    baseline_outcomes = _baseline_outcomes()
    baseline_payload = _payload(
        baseline_outcomes,
        checkpoint="baseline.pth",
        include_episode_results=False,
    )
    baseline = evaluation_run_from_payload(
        baseline_payload,
        label="Exact H12 baseline",
        source="baseline.json",
        outcome_source="baseline.log",
        external_outcomes=baseline_outcomes,
    )
    candidate = evaluation_run_from_payload(
        _payload(candidate_outcomes or _candidate_outcomes(), reverse_tasks=True),
        label="Continued BC",
        source="candidate.json",
    )
    return baseline, candidate


class LiberoRetentionVisualizationTest(unittest.TestCase):
    def test_exact_pairing_strata_and_gate(self):
        baseline, candidate = _runs()
        summary = build_retention_summary(
            baseline,
            candidate,
            task_ids=TASK_IDS,
            trained_task_ids=(0, 6),
            expected_episodes_per_task=2,
            gate_min_successes=10,
        )

        self.assertEqual(summary["task_ids"], list(TASK_IDS))
        self.assertEqual(summary["expected_episode_ids"], [0, 1])
        task0 = summary["tasks"]["0"]
        task1 = summary["tasks"]["1"]
        self.assertEqual(task0["paired"]["fixed"], [0])
        self.assertEqual(task1["paired"]["regressed"], [1])

        combined = summary["paired_vs_baseline"]["combined"]
        self.assertEqual(combined["fixed"], [[0, 0]])
        self.assertEqual(combined["regressed"], [[1, 1]])
        self.assertEqual(
            (
                combined["fixed_count"],
                combined["regressed_count"],
                combined["stable_success_count"],
                combined["stable_failure_count"],
                combined["net"],
            ),
            (1, 1, 9, 9, 0),
        )

        trained = summary["strata"]["continued_bc_training_tasks"]
        other = summary["strata"]["retention_only_tasks"]
        self.assertEqual(trained["task_ids"], [0, 6])
        self.assertEqual((trained["baseline_successes"], trained["candidate_successes"]), (2, 3))
        self.assertEqual(set(trained["task_ids"]) | set(other["task_ids"]), set(TASK_IDS))
        self.assertFalse(set(trained["task_ids"]) & set(other["task_ids"]))
        self.assertEqual(
            trained["candidate_successes"] + other["candidate_successes"],
            summary["strata"]["all_tasks"]["candidate_successes"],
        )
        self.assertEqual(summary["retention_gate"]["verdict"], "PASS")
        self.assertEqual(summary["retention_gate"]["margin_successes"], 0)

        markdown = summary_to_markdown(summary)
        self.assertIn("Task 0", markdown)
        self.assertIn("Task 9", markdown)
        self.assertIn("exact task-local episode pairing", markdown)
        self.assertIn("baseline.log", markdown)

    def test_gate_failure_is_reported_with_negative_margin(self):
        baseline, candidate = _runs()
        summary = build_retention_summary(
            baseline,
            candidate,
            task_ids=TASK_IDS,
            trained_task_ids=(0, 6),
            expected_episodes_per_task=2,
            gate_min_successes=11,
        )
        self.assertEqual(summary["retention_gate"]["verdict"], "FAIL")
        self.assertEqual(summary["retention_gate"]["margin_successes"], -1)
        self.assertIn("Retention gate: FAIL", summary_to_markdown(summary))

    def test_baseline_log_rejects_duplicate_episode(self):
        text = (
            "task=0 episode=0 success=True\n"
            "task=0 episode=0 success=False\n"
        )
        with self.assertRaisesRegex(ValueError, "duplicate task=0 episode=0"):
            baseline_outcomes_from_text(text)

    def test_baseline_json_must_match_log_aggregates(self):
        outcomes = _baseline_outcomes()
        payload = _payload(outcomes, checkpoint="baseline.pth", include_episode_results=False)
        payload["tasks"][0]["successes"] = 2
        payload["tasks"][0]["success_rate"] = 1.0
        with self.assertRaisesRegex(ValueError, "success total is inconsistent"):
            evaluation_run_from_payload(
                payload,
                label="baseline",
                external_outcomes=outcomes,
            )

    def test_candidate_requires_exact_zero_based_episode_ids(self):
        shifted = _candidate_outcomes()
        shifted[0] = {1: True, 2: True}
        baseline, candidate = _runs(shifted)
        with self.assertRaisesRegex(ValueError, "not exactly paired"):
            build_retention_summary(
                baseline,
                candidate,
                task_ids=TASK_IDS,
                trained_task_ids=(0, 6),
                expected_episodes_per_task=2,
                gate_min_successes=10,
            )

    def test_candidate_rejects_duplicate_tasks_and_nonboolean_success(self):
        payload = _payload(_candidate_outcomes())
        payload["tasks"].append(dict(payload["tasks"][0]))
        with self.assertRaisesRegex(ValueError, "duplicate task"):
            evaluation_run_from_payload(payload, label="candidate")

        payload = _payload(_candidate_outcomes())
        payload["tasks"][0]["episode_results"][0]["success"] = "False"
        with self.assertRaisesRegex(ValueError, "must be a boolean"):
            evaluation_run_from_payload(payload, label="candidate")

    def test_retention_protocol_rejects_phase_conditioned_candidate(self):
        baseline, _ = _runs()
        candidate = evaluation_run_from_payload(
            _payload(_candidate_outcomes(), phase_source="learned"),
            label="candidate",
        )
        with self.assertRaisesRegex(ValueError, "phase_source='none'"):
            build_retention_summary(
                baseline,
                candidate,
                task_ids=TASK_IDS,
                trained_task_ids=(0, 6),
                expected_episodes_per_task=2,
                gate_min_successes=10,
            )

    def test_render_and_report_write_all_formats(self):
        baseline, candidate = _runs()
        summary = build_retention_summary(
            baseline,
            candidate,
            task_ids=TASK_IDS,
            trained_task_ids=(0, 6),
            expected_episodes_per_task=2,
            gate_min_successes=10,
        )
        with tempfile.TemporaryDirectory() as directory:
            paths = write_retention_outputs(Path(directory) / "retention.png", summary)
            self.assertEqual(len(paths), 4)
            self.assertTrue(all(path.is_file() and path.stat().st_size > 500 for path in paths))
            report = json.loads(paths[2].read_text(encoding="utf-8"))
            self.assertEqual(report["retention_gate"]["verdict"], "PASS")
            self.assertIn("Aggregate strata", paths[3].read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
