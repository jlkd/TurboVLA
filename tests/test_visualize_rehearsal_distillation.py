import json
import tempfile
import unittest
from pathlib import Path

from scripts.libero.visualize_rehearsal_distillation import (
    RETENTION_TASK_IDS,
    TARGET_TASK_IDS,
    build_offline_summary,
    summary_to_markdown,
    write_offline_outputs,
)


def _target_row(value):
    return {
        "base_l1": 0.1,
        "candidate_l1": 0.08,
        "gain_retained": value,
        "global_bc_gain": 0.025,
        "global_bc_l1": 0.075,
        "passed": value >= 0.9,
        "requirement": ">= 0.90",
    }


def _retention_row(value):
    return {
        "candidate_drift": 0.01 * (1 - value),
        "drift_recovered": value,
        "global_bc_drift": 0.01,
        "passed": value >= 0.8,
        "requirement": ">= 0.80 drift recovered",
    }


def _gate(target0, target6, retention, violation):
    target = {"0": _target_row(target0), "6": _target_row(target6)}
    retention_rows = {str(task_id): _retention_row(retention) for task_id in RETENTION_TASK_IDS}
    macro = _retention_row(retention)
    passed = all(row["passed"] for row in target.values()) and all(
        row["passed"] for row in retention_rows.values()
    ) and macro["passed"]
    return {
        "min_target_gain_retained": min(target0, target6),
        "passed": passed,
        "retention": retention_rows,
        "retention_macro": macro,
        "selection_rule": "feasible first; otherwise lowest violation",
        "target": target,
        "total_normalized_violation": violation,
    }


def _payload():
    history = [
        {"step": 25, "offline_gate": _gate(0.98, 0.97, 0.25, 5.0)},
        {"step": 50, "offline_gate": _gate(0.84, 0.89, 0.69, 1.0)},
    ]
    return {
        "args": {
            "min_target_gain_retained": 0.9,
            "min_retention_drift_recovered": 0.8,
            "seed": 42,
            "precision": "bf16_amp",
            "val_every": 25,
        },
        "best_step": 50,
        "best_offline_gate": history[-1]["offline_gate"],
        "history": history,
        "protocol": {"rollout_eligible": False},
        "base_checkpoint": "base.pth",
        "base_checkpoint_sha256": "base-sha",
        "global_bc_checkpoint": "global.pth",
        "global_bc_checkpoint_sha256": "global-sha",
        "target_cache": "target.h5",
        "retention_cache": "retention.h5",
        "merged_checkpoint": "selected.pth",
    }


class RehearsalDistillationVisualizationTest(unittest.TestCase):
    def test_summary_reports_infeasible_selected_final_checkpoint(self):
        summary = build_offline_summary(_payload(), source="training.json")
        self.assertEqual(summary["selected_step"], 50)
        self.assertTrue(summary["selected_is_final"])
        self.assertEqual(summary["offline_gate"]["verdict"], "FAIL")
        self.assertEqual(summary["offline_gate"]["passing_steps"], [])
        self.assertEqual(summary["rollout"]["verdict"], "NO ROLLOUT")
        self.assertAlmostEqual(summary["offline_gate"]["selected_target_min_margin"], -0.06)
        self.assertAlmostEqual(summary["offline_gate"]["selected_retention_macro_margin"], -0.11)

    def test_per_task_selected_and_peak_metrics_are_separate(self):
        summary = build_offline_summary(_payload(), source="training.json")
        task0 = summary["target_tasks"]["0"]
        self.assertAlmostEqual(task0["selected_gain_retained"], 0.84)
        self.assertAlmostEqual(task0["peak_gain_retained"], 0.98)
        self.assertEqual(task0["peak_step"], 25)
        retention = summary["retention_tasks"]["1"]
        self.assertAlmostEqual(retention["selected_drift_recovered"], 0.69)
        self.assertEqual(retention["peak_step"], 50)

    def test_rejects_inconsistent_rollout_eligibility_and_task_gate(self):
        payload = _payload()
        payload["protocol"]["rollout_eligible"] = True
        with self.assertRaisesRegex(ValueError, "rollout_eligible"):
            build_offline_summary(payload, source="training.json")

        payload = _payload()
        payload["history"][0]["offline_gate"]["target"]["0"]["passed"] = False
        with self.assertRaisesRegex(ValueError, "target.0.passed"):
            build_offline_summary(payload, source="training.json")

    def test_rejects_non_preregistered_threshold_and_missing_task(self):
        payload = _payload()
        payload["args"]["min_target_gain_retained"] = 0.85
        with self.assertRaisesRegex(ValueError, "0.90 target gate"):
            build_offline_summary(payload, source="training.json")

        payload = _payload()
        del payload["history"][0]["offline_gate"]["retention"]["9"]
        with self.assertRaisesRegex(ValueError, "task IDs"):
            build_offline_summary(payload, source="training.json")

    def test_markdown_and_render_make_offline_limit_explicit(self):
        summary = build_offline_summary(_payload(), source="training.json")
        markdown = summary_to_markdown(summary)
        self.assertIn("NO ROLLOUT — OFFLINE GATE FAIL", markdown)
        self.assertIn("does not estimate online task success", markdown)
        self.assertIn("Task | Selected gain retained", markdown)
        self.assertIn("Retention teacher-drift validation", markdown)

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "offline.png"
            paths = write_offline_outputs(output, summary, title="Offline test")
            self.assertEqual(len(paths), 4)
            for path in paths:
                self.assertTrue(path.is_file())
                self.assertGreater(path.stat().st_size, 100)
            report = json.loads(paths[2].read_text(encoding="utf-8"))
            self.assertTrue(report["offline_only"])
            self.assertFalse(report["rollout"]["eligible"])


if __name__ == "__main__":
    unittest.main()
