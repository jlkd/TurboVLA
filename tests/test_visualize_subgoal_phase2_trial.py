import tempfile
import unittest
from pathlib import Path

from scripts.libero.visualize_subgoal_phase2_trial import (
    build_trial_summary,
    evaluation_run_from_payload,
    summary_to_markdown,
    validate_causal_trial,
    write_trial_outputs,
)


def _payload(*, checkpoint="learned.pth", phase_source="oracle", scope="none", outcomes=None):
    outcomes = outcomes or {
        0: {0: False, 1: True},
        6: {0: True, 1: False},
    }
    tasks = []
    for task_id, task_outcomes in outcomes.items():
        replans = [
            {
                "phase_source": "oracle",
                "active_subgoal_scope": scope,
                "phase": phase,
                "predicate_telemetry_used_for_control": True,
                "apply_subgoal_conditioning": (
                    scope == "all" or (scope == "phase2_only" and phase == 1)
                ),
            }
            for phase in (0, 1)
        ]
        tasks.append(
            {
                "task_id": task_id,
                "episodes": len(task_outcomes),
                "successes": sum(task_outcomes.values()),
                "episode_results": [
                    {"episode_idx": episode_id, "success": success, "replans": replans}
                    for episode_id, success in task_outcomes.items()
                ],
            }
        )
    total_episodes = sum(len(task_outcomes) for task_outcomes in outcomes.values())
    total_successes = sum(sum(task_outcomes.values()) for task_outcomes in outcomes.values())
    return {
        "script": "turbovla_libero_evaluation",
        "ckpt_path": checkpoint,
        "task_suite_name": "libero_10",
        "requested_task_ids": [0, 6],
        "requested_episode_ids": [0, 1],
        "num_trials_per_task": 2,
        "num_open_loop_steps": 12,
        "instruction_mode": "task",
        "phase_source": phase_source,
        "active_subgoal_scope": scope,
        "completion_threshold": 0.5,
        "completion_confirmations": 1,
        "phase_predicate_telemetry": phase_source == "oracle",
        "predicate_telemetry_used_for_control": phase_source == "oracle",
        "subgoal_task_specs": {"0": {}, "6": {}} if phase_source == "oracle" else {},
        "seed": 7,
        "precision": "bf16",
        "dinov3_output_hidden_states": False,
        "tasks": tasks,
        "total_episodes": total_episodes,
        "total_successes": total_successes,
    }


def _causal_run(scope, outcomes=None, checkpoint="learned.pth"):
    return evaluation_run_from_payload(
        _payload(checkpoint=checkpoint, scope=scope, outcomes=outcomes),
        label=scope,
        role="causal",
        scope=scope,
    )


class Phase2TrialVisualizationTest(unittest.TestCase):
    def setUp(self):
        self.baseline = {
            0: {0: False, 1: True},
            6: {0: True, 1: False},
        }
        context_payload = _payload(
            checkpoint="continued-bc.pth",
            phase_source="learned",
            scope="all",
            outcomes={0: {0: True, 1: True}, 6: {0: False, 1: False}},
        )
        context_payload["phase_predicate_telemetry"] = True
        context_payload["predicate_telemetry_used_for_control"] = False
        context_payload.pop("active_subgoal_scope")
        self.context = evaluation_run_from_payload(
            context_payload,
            label="context",
            role="context",
        )

    def test_contextual_pairing_and_pending_report(self):
        summary = build_trial_summary(
            self.baseline,
            self.context,
            expected_episodes_per_task=2,
        )

        task0 = summary["contextual_endpoint"]["continued_bc"]["vs_exact_h12_baseline"]["tasks"]["0"]
        task6 = summary["contextual_endpoint"]["continued_bc"]["vs_exact_h12_baseline"]["tasks"]["6"]
        self.assertEqual((task0["fixed_count"], task0["regressed_count"]), (1, 0))
        self.assertEqual((task6["fixed_count"], task6["regressed_count"]), (0, 1))
        self.assertEqual(summary["causal_same_checkpoint_trial"]["status"], "pending")
        self.assertIn("different checkpoint", summary_to_markdown(summary))
        self.assertIn("no causal scope is inferred", summary_to_markdown(summary))

    def test_complete_trial_compares_each_scope_directly_to_none(self):
        none = _causal_run("none")
        phase2 = _causal_run(
            "phase2_only",
            {0: {0: True, 1: True}, 6: {0: True, 1: False}},
        )
        all_phases = _causal_run(
            "all",
            {0: {0: False, 1: False}, 6: {0: True, 1: True}},
        )
        summary = build_trial_summary(
            self.baseline,
            self.context,
            {"none": none, "phase2_only": phase2, "all": all_phases},
            expected_episodes_per_task=2,
        )

        direct = summary["causal_same_checkpoint_trial"]["direct_vs_none"]
        self.assertEqual(direct["phase2_only"]["combined"]["fixed_count"], 1)
        self.assertEqual(direct["phase2_only"]["combined"]["regressed_count"], 0)
        self.assertEqual(direct["all"]["combined"]["fixed_count"], 1)
        self.assertEqual(direct["all"]["combined"]["regressed_count"], 1)
        self.assertIn("Paired flips versus exact H12 baseline", summary_to_markdown(summary))
        gates = summary["causal_same_checkpoint_trial"]["predeclared_gates"]
        self.assertEqual(gates["primary_phase2_only_vs_none"]["verdict"], "FAIL")
        self.assertEqual(gates["secondary_vs_original_baseline"]["verdict"], "FAIL")
        self.assertEqual(gates["secondary_phase1_harmful"]["verdict"], "FAIL")
        self.assertIn("Predeclared gate verdicts", summary_to_markdown(summary))

    def test_primary_gate_passes_only_when_all_four_clauses_pass(self):
        none_outcomes = {0: {0: False, 1: False}, 6: {0: False, 1: False}}
        phase2_outcomes = {0: {0: True, 1: True}, 6: {0: True, 1: True}}
        summary = build_trial_summary(
            self.baseline,
            self.context,
            {
                "none": _causal_run("none", none_outcomes),
                "phase2_only": _causal_run("phase2_only", phase2_outcomes),
                "all": _causal_run("all", none_outcomes),
            },
            expected_episodes_per_task=2,
        )
        primary = summary["causal_same_checkpoint_trial"]["predeclared_gates"][
            "primary_phase2_only_vs_none"
        ]
        self.assertEqual(primary["verdict"], "PASS")
        self.assertTrue(all(criterion["passed"] for criterion in primary["criteria"]))

    def test_causal_scope_must_match_json_config(self):
        with self.assertRaisesRegex(ValueError, "does not match active_subgoal_scope"):
            evaluation_run_from_payload(
                _payload(scope="all"),
                label="wrong",
                role="causal",
                scope="phase2_only",
            )

    def test_causal_trial_rejects_mixed_checkpoints(self):
        runs = {
            "none": _causal_run("none"),
            "phase2_only": _causal_run("phase2_only", checkpoint="other.pth"),
            "all": _causal_run("all"),
        }
        with self.assertRaisesRegex(ValueError, "same checkpoint"):
            validate_causal_trial(runs)

    def test_causal_replans_must_follow_scope_conditioning(self):
        payload = _payload(scope="phase2_only")
        payload["tasks"][0]["episode_results"][0]["replans"][0][
            "apply_subgoal_conditioning"
        ] = True
        with self.assertRaisesRegex(ValueError, "inconsistent apply_subgoal_conditioning"):
            evaluation_run_from_payload(
                payload,
                label="phase2",
                role="causal",
                scope="phase2_only",
            )

    def test_render_and_report_write_all_formats(self):
        summary = build_trial_summary(
            self.baseline,
            self.context,
            {
                "none": _causal_run("none"),
                "phase2_only": _causal_run("phase2_only"),
                "all": _causal_run("all"),
            },
            expected_episodes_per_task=2,
        )
        with tempfile.TemporaryDirectory() as directory:
            paths = write_trial_outputs(Path(directory) / "phase2-summary.png", summary)
            self.assertEqual(len(paths), 4)
            self.assertTrue(all(path.is_file() and path.stat().st_size > 500 for path in paths))


if __name__ == "__main__":
    unittest.main()
