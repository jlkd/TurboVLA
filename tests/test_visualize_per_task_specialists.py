import json
import tempfile
import unittest
from pathlib import Path

from scripts.libero.visualize_per_task_specialists import (
    SCREEN_SUCCESS_GATES,
    build_summary,
    summary_to_markdown,
    write_outputs,
)


SCREEN_IDS = {
    0: list(range(22)),
    6: list(range(17)),
}


def _task(task_id, outcomes):
    return {
        "task_id": task_id,
        "task_description": f"task {task_id}",
        "episodes": len(outcomes),
        "successes": sum(outcomes.values()),
        "success_rate": sum(outcomes.values()) / len(outcomes),
        "episode_results": [
            {"episode_idx": episode_id, "success": success}
            for episode_id, success in outcomes.items()
        ],
    }


def _run(tasks, *, requested=None):
    total = sum(len(outcomes) for outcomes in tasks.values())
    successes = sum(sum(outcomes.values()) for outcomes in tasks.values())
    payload = {
        "task_suite_name": "libero_10",
        "num_open_loop_steps": 12,
        "seed": 7,
        "precision": "bf16",
        "instruction_mode": "task",
        "phase_source": "none",
        "total_episodes": total,
        "total_successes": successes,
        "tasks": [_task(task_id, outcomes) for task_id, outcomes in tasks.items()],
    }
    if requested is not None:
        payload["requested_episode_ids"] = requested
    return payload


def _training():
    task0 = {
        "step0_validation_action_l1": 0.0667,
        "best_validation_action_l1": 0.0666,
        "gain": 0.0001,
        "best_step": 200,
        "train_valid_rows": 990,
        "val_valid_rows": 256,
        "instruction": "task 0",
    }
    task6 = {
        "step0_validation_action_l1": 0.0666,
        "best_validation_action_l1": 0.0662,
        "gain": 0.0004,
        "best_step": 75,
        "train_valid_rows": 841,
        "val_valid_rows": 217,
        "instruction": "task 6",
    }
    return {
        "args": {"min_macro_gain": 0.0001},
        "protocol": {
            "step0_eligible": True,
            "shared_tensors_modified": False,
            "rollout_eligible": True,
        },
        "tasks": {"0": task0, "6": task6},
        "offline_gate": {"passed": True, "macro_gain": 0.00025},
        "rollout_preregistration": {
            "enriched_screen": {
                "episodes": 39,
                "episode_ids": {str(key): value for key, value in SCREEN_IDS.items()},
            }
        },
        "cache_audit": {"path": "cache.h5", "sha256": "cache-sha"},
        "merged_checkpoints": {"0": "t0.pth", "6": "t6.pth"},
    }


def _fixtures():
    joint0 = {episode: episode < 16 for episode in SCREEN_IDS[0]}
    specialist0 = {episode: episode < 14 for episode in SCREEN_IDS[0]}
    joint6 = {episode: episode < 11 for episode in SCREEN_IDS[6]}
    specialist6 = {
        episode: (1 <= episode <= 14)
        for episode in SCREEN_IDS[6]
    }
    baseline = {
        0: {episode: specialist0[episode] for episode in SCREEN_IDS[0]},
        6: {episode: specialist6[episode] for episode in SCREEN_IDS[6]},
    }
    baseline[0][14] = True
    baseline[0][15] = True
    return (
        _training(),
        {
            0: _run({0: specialist0}, requested=SCREEN_IDS[0]),
            6: _run({6: specialist6}, requested=SCREEN_IDS[6]),
        },
        _run({0: joint0, 6: joint6}),
        baseline,
    )


class PerTaskSpecialistVisualizationTest(unittest.TestCase):
    def test_summary_recomputes_exact_fail_and_stop_verdict(self):
        summary = build_summary(*_fixtures())
        self.assertEqual(summary["offline"]["verdict"], "PASS")
        self.assertEqual(summary["screen"]["arms"]["specialists"]["combined"]["successes"], 28)
        self.assertEqual(summary["screen"]["specialists_vs_joint"]["0"]["net"], -2)
        self.assertEqual(summary["screen"]["specialists_vs_joint"]["6"]["net"], 3)
        self.assertFalse(summary["screen"]["gates"]["overall"]["passed"])
        self.assertEqual(summary["verdict"]["final"], "NO FULL ROLLOUT / STOP")
        self.assertTrue(summary["verdict"]["stop"])
        self.assertEqual(SCREEN_SUCCESS_GATES["combined"], 29)

    def test_rejects_changed_cohort_or_false_offline_claim(self):
        training, screens, joint, baseline = _fixtures()
        screens[6]["requested_episode_ids"] = screens[6]["requested_episode_ids"][:-1]
        with self.assertRaisesRegex(ValueError, "cohort differs"):
            build_summary(training, screens, joint, baseline)

        training, screens, joint, baseline = _fixtures()
        training["offline_gate"]["passed"] = False
        with self.assertRaisesRegex(ValueError, "offline gate verdict"):
            build_summary(training, screens, joint, baseline)

    def test_markdown_and_render_make_no_rollout_explicit(self):
        summary = build_summary(*_fixtures())
        markdown = summary_to_markdown(summary, "summary.png")
        self.assertIn("NO FULL ROLLOUT / STOP", markdown)
        self.assertIn("28/39", markdown)
        self.assertIn("Task 0 lost episodes 7 and 39", markdown)

        with tempfile.TemporaryDirectory() as directory:
            paths = write_outputs(
                Path(directory) / "summary.png",
                summary,
                title="Specialist test",
            )
            self.assertEqual(len(paths), 4)
            for path in paths:
                self.assertTrue(path.is_file())
                self.assertGreater(path.stat().st_size, 100)
            report = json.loads(paths[2].read_text(encoding="utf-8"))
            self.assertEqual(report["verdict"]["full_rollout"], "NOT AUTHORIZED / NOT RUN")


if __name__ == "__main__":
    unittest.main()
