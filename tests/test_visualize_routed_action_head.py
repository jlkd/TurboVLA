import json
import tempfile
import unittest
from pathlib import Path

from scripts.libero.visualize_routed_action_head import (
    ALL_TASK_IDS,
    RETENTION_TASK_IDS,
    build_summary,
    evaluation_run_from_payload,
    summarize_parity_repeats,
    summary_to_markdown,
    write_outputs,
)


def _baseline_outcomes():
    outcomes = {task_id: {episode_id: True for episode_id in range(50)} for task_id in ALL_TASK_IDS}
    outcomes[0][10] = False
    outcomes[0][14] = False
    outcomes[0][18] = False
    outcomes[6][11] = False
    return outcomes


def _global_outcomes():
    outcomes = _baseline_outcomes()
    outcomes[0][10] = True
    outcomes[0][14] = True
    outcomes[0][18] = True
    outcomes[6][11] = True
    outcomes[1][0] = False
    return outcomes


def _routed_outcomes(alpha):
    outcomes = {task_id: dict(_baseline_outcomes()[task_id]) for task_id in (0, 6)}
    outcomes[0][10] = True
    outcomes[6][11] = True
    if alpha == 1.0:
        outcomes[0][14] = True
        outcomes[0][18] = True
    return outcomes


def _payload(outcomes, *, checkpoint, include_episode_results=True, requested_episode_ids=None):
    tasks = []
    for task_id in reversed(tuple(outcomes)):
        task_outcomes = outcomes[task_id]
        task = {
            "task_id": task_id,
            "task_description": f"description {task_id}",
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
    total_episodes = sum(len(task) for task in outcomes.values())
    total_successes = sum(sum(task.values()) for task in outcomes.values())
    return {
        "ckpt_path": checkpoint,
        "task_suite_name": "libero_10",
        "requested_task_ids": list(outcomes),
        "requested_episode_ids": requested_episode_ids,
        "num_trials_per_task": max(len(task) for task in outcomes.values()),
        "num_open_loop_steps": 12,
        "instruction_mode": "task",
        "phase_source": "none",
        "active_subgoal_scope": "all",
        "seed": 7,
        "precision": "bf16",
        "tasks": tasks,
        "total_episodes": total_episodes,
        "total_successes": total_successes,
        "overall_success_rate": total_successes / total_episodes,
    }


def _run(payload, label, external_outcomes=None):
    return evaluation_run_from_payload(
        payload,
        label=label,
        source=f"{label}.json",
        external_outcomes=external_outcomes,
    )


def _fixture():
    baseline_outcomes = _baseline_outcomes()
    baseline = _run(
        _payload(
            baseline_outcomes,
            checkpoint="baseline.pth",
            include_episode_results=False,
        ),
        "baseline",
        external_outcomes=baseline_outcomes,
    )
    global_bc = _run(_payload(_global_outcomes(), checkpoint="global.pth"), "global")
    routed = {
        alpha: _run(
            _payload(_routed_outcomes(alpha), checkpoint=f"route-{alpha}.pth"),
            f"route-{alpha}",
        )
        for alpha in (0.75, 1.0)
    }
    smokes = {}
    for alpha in routed:
        smoke_outcomes = {task_id: {0: baseline_outcomes[task_id][0]} for task_id in RETENTION_TASK_IDS}
        smokes[alpha] = _run(
            _payload(
                smoke_outcomes,
                checkpoint=f"route-{alpha}.pth",
                requested_episode_ids=[0],
            ),
            f"smoke-{alpha}",
        )
    return baseline, global_bc, routed, smokes


def _measured_offscope(alpha, baseline):
    outcomes = {task_id: dict(baseline.outcomes[task_id]) for task_id in RETENTION_TASK_IDS}
    return _run(_payload(outcomes, checkpoint=f"route-{alpha}.pth"), f"offscope-{alpha}")


class RoutedActionHeadVisualizationTest(unittest.TestCase):
    def test_summary_contains_two_references_and_composed_retention(self):
        baseline, global_bc, routed, smokes = _fixture()
        summary = build_summary(baseline, global_bc, routed, smokes)

        alpha075 = summary["methods"]["routed_alpha_0.75"]
        alpha1 = summary["methods"]["routed_alpha_1"]
        self.assertEqual(alpha075["strata"]["target_tasks"]["successes"], 98)
        self.assertEqual(alpha1["strata"]["target_tasks"]["successes"], 100)
        self.assertEqual(alpha1["strata"]["retention_only_tasks"]["successes"], 400)
        self.assertTrue(alpha1["retention_tasks_composed_from_exact_base_route"])

        vs_base = summary["comparisons"]["routed_alpha_0.75_vs_baseline"]["target_tasks"]["combined"]
        vs_global = summary["comparisons"]["routed_alpha_0.75_vs_global_bc"]["target_tasks"]["combined"]
        self.assertEqual((vs_base["fixed_count"], vs_base["regressed_count"], vs_base["net"]), (2, 0, 2))
        self.assertEqual((vs_global["fixed_count"], vs_global["regressed_count"], vs_global["net"]), (0, 2, -2))
        self.assertEqual(summary["offline_alpha_evidence"]["selected_alpha"], 0.75)
        self.assertGreater(
            next(
                row["full_gain_retained"]
                for row in summary["offline_alpha_evidence"]["rows"]
                if row["alpha"] == 0.75
            ),
            0.8,
        )

        markdown = summary_to_markdown(summary)
        self.assertIn("Routed α=0.75", markdown)
        self.assertIn("Routed α=1", markdown)
        self.assertIn("composed, not measured", markdown)
        self.assertIn("Global BC", markdown)

    def test_missing_target_task_is_rejected(self):
        baseline, global_bc, routed, smokes = _fixture()
        bad_outcomes = {0: routed[0.75].outcomes[0]}
        bad = _run(_payload(bad_outcomes, checkpoint="bad.pth"), "bad")
        with self.assertRaisesRegex(ValueError, "exactly tasks 0 and 6"):
            build_summary(baseline, global_bc, {0.75: bad}, {0.75: smokes[0.75]})

    def test_measured_offscope_replaces_composition_and_audits_exact_parity(self):
        baseline, global_bc, routed, smokes = _fixture()
        offscope = {1.0: _measured_offscope(1.0, baseline)}
        summary = build_summary(baseline, global_bc, routed, smokes, offscope)

        alpha1 = summary["methods"]["routed_alpha_1"]
        self.assertTrue(alpha1["retention_tasks_measured"])
        self.assertFalse(alpha1["retention_tasks_composed_from_exact_base_route"])
        retention_gate = summary["gates"]["routed_alpha_1"]["composed_retention"]
        parity = next(
            item for item in retention_gate["criteria"] if item["name"] == "Measured off-scope exact route parity"
        )
        self.assertEqual(parity["observed"], {"matches": 400, "mismatches": 0})
        self.assertTrue(parity["passed"])
        self.assertEqual(summary["gates"]["routed_alpha_1"]["overall_decision"], "ACCEPT")
        self.assertEqual(
            summary["gates"]["routed_alpha_0.75"]["overall_decision"],
            "STRICT-GATE FAIL",
        )
        markdown = summary_to_markdown(summary)
        alpha1_row = next(line for line in markdown.splitlines() if line.startswith("| Routed α=1 |"))
        self.assertNotIn("†", alpha1_row)

    def test_nonboolean_episode_result_is_rejected(self):
        payload = _payload(_routed_outcomes(0.75), checkpoint="route.pth")
        payload["tasks"][0]["episode_results"][0]["success"] = "False"
        with self.assertRaisesRegex(ValueError, "must be a boolean"):
            _run(payload, "bad")

    def test_render_and_reports(self):
        baseline, global_bc, routed, smokes = _fixture()
        summary = build_summary(baseline, global_bc, routed, smokes)
        with tempfile.TemporaryDirectory() as directory:
            paths = write_outputs(Path(directory) / "routed-summary.png", summary)
            self.assertEqual(len(paths), 4)
            self.assertTrue(all(path.is_file() and path.stat().st_size > 500 for path in paths))
            report = json.loads(paths[2].read_text(encoding="utf-8"))
            self.assertEqual(set(report["gates"]), {"routed_alpha_0.75", "routed_alpha_1"})

    def test_parity_repeats_are_non_replacing_diagnostics(self):
        with tempfile.TemporaryDirectory() as directory:
            bindings = {"base": [], "routed": []}
            for arm, checkpoint in (("base", "baseline.pth"), ("routed", "route-1.0.pth")):
                for repeat in range(2):
                    payload = _payload({3: {32: True}}, checkpoint=checkpoint, requested_episode_ids=[32])
                    payload["tasks"][0]["episode_results"][0]["action_steps"] = 208
                    path = Path(directory) / f"{arm}-{repeat}.json"
                    path.write_text(json.dumps(payload), encoding="utf-8")
                    bindings[arm].append(path)
            diagnostic = summarize_parity_repeats(
                bindings,
                baseline_ckpt_path="baseline.pth",
                routed_ckpt_path="route-1.0.pth",
            )
            self.assertTrue(diagnostic["both_arms_all_success"])
            self.assertTrue(diagnostic["all_action_steps_identical"])
            self.assertTrue(diagnostic["primary_score_unchanged"])


if __name__ == "__main__":
    unittest.main()
