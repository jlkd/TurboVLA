#!/usr/bin/env python3
"""Render the final offline and 39-episode per-task-specialist report.

The report is intentionally terminal for this arm.  It combines the frozen
offline checkpoint-selection record with the single preregistered enriched
screen, audits paired outcomes against the joint continued-BC control and the
released H12 baseline, and records that the full rollout was not authorized.
It never launches or imports the rollout environment.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
import re
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402


TARGET_TASK_IDS = (0, 6)
EPISODE_PATTERN = re.compile(r"task=(\d+) episode=(\d+) success=(True|False)")
EXPECTED_SCREEN_COUNTS = {0: 22, 6: 17}
EXPECTED_JOINT_SCREEN_SUCCESSES = {0: 16, 6: 11}
SCREEN_SUCCESS_GATES = {0: 16, 6: 12, "combined": 29}

COLORS = {
    "step0": "#9AA0A8",
    "selected": "#2878B5",
    "joint": "#667085",
    "specialist": "#2A9D8F",
    "released": "#B8BDC6",
    "win": "#2E9D64",
    "loss": "#D64F4F",
    "pass": "#2E9D64",
    "fail": "#D64F4F",
    "grid": "#E8EBEF",
    "text": "#30343B",
    "muted": "#68707C",
    "gate": "#7A5195",
}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--training-json",
        default=(
            "outputs/per_task_specialists/seed42/"
            "long_tasks0_6_per_task_specialists_training.json"
        ),
    )
    parser.add_argument(
        "--task0-screen-json",
        default="outputs/evaluation/per_task_specialists_seed42/screen_task0.json",
    )
    parser.add_argument(
        "--task6-screen-json",
        default="outputs/evaluation/per_task_specialists_seed42/screen_task6.json",
    )
    parser.add_argument(
        "--joint-control-json",
        default="outputs/evaluation/subgoal_continued_bc_seed42/long_all10_50.json",
    )
    parser.add_argument(
        "--baseline-log",
        default="outputs/evaluation/long_50trials_mj332.log",
    )
    parser.add_argument(
        "--output",
        default=(
            "outputs/evaluation/per_task_specialists_seed42/"
            "per_task_specialists_final_summary.png"
        ),
        help="Output stem or PNG path; PNG, SVG, report JSON, and Markdown are written.",
    )
    parser.add_argument(
        "--title",
        default="TurboVLA per-task specialists: final bounded trial",
    )
    return parser.parse_args(argv)


def _read_json(path: Path) -> Mapping[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"{path} must contain a JSON object")
    return payload


def _mapping(value: Any, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{field} must be an object")
    return value


def _sequence(value: Any, field: str) -> Sequence[Any]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"{field} must be an array")
    return value


def _strict_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be an integer")
    return value


def _strict_bool(value: Any, field: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{field} must be a boolean")
    return value


def _finite_float(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{field} must be finite")
    return result


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def baseline_outcomes_from_text(text: str) -> dict[int, dict[int, bool]]:
    outcomes: dict[int, dict[int, bool]] = {}
    for task_text, episode_text, success_text in EPISODE_PATTERN.findall(text):
        task_id, episode_id = int(task_text), int(episode_text)
        task = outcomes.setdefault(task_id, {})
        if episode_id in task:
            raise ValueError(f"baseline contains duplicate task={task_id} episode={episode_id}")
        task[episode_id] = success_text == "True"
    if not outcomes:
        raise ValueError("baseline log contains no task/episode outcomes")
    return outcomes


def evaluation_outcomes(
    payload: Mapping[str, Any],
    *,
    source: str,
) -> tuple[dict[int, dict[int, bool]], dict[int, str]]:
    tasks = _sequence(payload.get("tasks"), f"{source}.tasks")
    outcomes: dict[int, dict[int, bool]] = {}
    descriptions: dict[int, str] = {}
    for task_index, raw_task in enumerate(tasks):
        task = _mapping(raw_task, f"{source}.tasks[{task_index}]")
        task_id = _strict_int(task.get("task_id"), f"{source}.task_id")
        if task_id in outcomes:
            raise ValueError(f"{source} contains duplicate task {task_id}")
        rows = _sequence(task.get("episode_results"), f"{source}.task[{task_id}].episode_results")
        task_outcomes: dict[int, bool] = {}
        for row_index, raw_row in enumerate(rows):
            row = _mapping(raw_row, f"{source}.task[{task_id}].episode[{row_index}]")
            episode_id = _strict_int(row.get("episode_idx"), f"{source}.episode_idx")
            if episode_id in task_outcomes:
                raise ValueError(f"{source} task {task_id} duplicates episode {episode_id}")
            task_outcomes[episode_id] = _strict_bool(
                row.get("success"), f"{source}.task[{task_id}].episode[{episode_id}].success"
            )
        episodes = _strict_int(task.get("episodes"), f"{source}.task[{task_id}].episodes")
        successes = _strict_int(task.get("successes"), f"{source}.task[{task_id}].successes")
        if episodes != len(task_outcomes) or successes != sum(task_outcomes.values()):
            raise ValueError(f"{source} task {task_id} totals are inconsistent")
        outcomes[task_id] = task_outcomes
        descriptions[task_id] = str(task.get("task_description", ""))
    total_episodes = sum(len(values) for values in outcomes.values())
    total_successes = sum(sum(values.values()) for values in outcomes.values())
    if "total_episodes" in payload and int(payload["total_episodes"]) != total_episodes:
        raise ValueError(f"{source} total_episodes is inconsistent")
    if "total_successes" in payload and int(payload["total_successes"]) != total_successes:
        raise ValueError(f"{source} total_successes is inconsistent")
    return outcomes, descriptions


def _validate_h12_protocol(payload: Mapping[str, Any], source: str) -> None:
    expected = {
        "task_suite_name": "libero_10",
        "num_open_loop_steps": 12,
        "seed": 7,
        "precision": "bf16",
        "instruction_mode": "task",
        "phase_source": "none",
    }
    for field, value in expected.items():
        if payload.get(field) != value:
            raise ValueError(f"{source}.{field} must be {value!r}")


def paired_changes(
    reference: Mapping[int, bool],
    candidate: Mapping[int, bool],
    episode_ids: Sequence[int],
) -> dict[str, Any]:
    ids = tuple(int(episode_id) for episode_id in episode_ids)
    if len(set(ids)) != len(ids):
        raise ValueError("paired episode IDs must be unique")
    missing_reference = sorted(set(ids) - set(reference))
    missing_candidate = sorted(set(ids) - set(candidate))
    if missing_reference or missing_candidate:
        raise ValueError(
            f"paired outcomes are incomplete: reference={missing_reference}, "
            f"candidate={missing_candidate}"
        )
    wins = [episode_id for episode_id in ids if candidate[episode_id] and not reference[episode_id]]
    losses = [episode_id for episode_id in ids if reference[episode_id] and not candidate[episode_id]]
    matches = [episode_id for episode_id in ids if reference[episode_id] == candidate[episode_id]]
    return {
        "wins": wins,
        "losses": losses,
        "matches": matches,
        "wins_count": len(wins),
        "losses_count": len(losses),
        "matches_count": len(matches),
        "net": len(wins) - len(losses),
    }


def _offline_summary(training: Mapping[str, Any]) -> dict[str, Any]:
    args = _mapping(training.get("args"), "training.args")
    threshold = _finite_float(args.get("min_macro_gain"), "training.args.min_macro_gain")
    if not math.isclose(threshold, 1e-4, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("offline macro-gain gate must be the frozen 1e-4")
    protocol = _mapping(training.get("protocol"), "training.protocol")
    if protocol.get("step0_eligible") is not True:
        raise ValueError("training must make step 0 eligible")
    if protocol.get("shared_tensors_modified") is not False:
        raise ValueError("training report says shared tensors were modified")
    task_payload = _mapping(training.get("tasks"), "training.tasks")
    if set(task_payload) != {"0", "6"}:
        raise ValueError("training tasks must be exactly 0 and 6")
    tasks: dict[str, Any] = {}
    for task_id in TARGET_TASK_IDS:
        row = _mapping(task_payload[str(task_id)], f"training.tasks.{task_id}")
        step0 = _finite_float(
            row.get("step0_validation_action_l1"), f"training.tasks.{task_id}.step0"
        )
        selected = _finite_float(
            row.get("best_validation_action_l1"), f"training.tasks.{task_id}.selected"
        )
        gain = _finite_float(row.get("gain"), f"training.tasks.{task_id}.gain")
        if not math.isclose(gain, step0 - selected, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(f"training task {task_id} gain is inconsistent")
        best_step = _strict_int(row.get("best_step"), f"training.tasks.{task_id}.best_step")
        tasks[str(task_id)] = {
            "step0_l1": step0,
            "selected_l1": selected,
            "gain": gain,
            "gain_percent_of_step0": 100.0 * gain / step0,
            "selected_step": best_step,
            "train_valid_rows": _strict_int(
                row.get("train_valid_rows"), f"training.tasks.{task_id}.train_valid_rows"
            ),
            "val_valid_rows": _strict_int(
                row.get("val_valid_rows"), f"training.tasks.{task_id}.val_valid_rows"
            ),
            "instruction": str(row.get("instruction", "")),
        }
    macro_step0 = float(np.mean([row["step0_l1"] for row in tasks.values()]))
    macro_selected = float(np.mean([row["selected_l1"] for row in tasks.values()]))
    macro_gain = macro_step0 - macro_selected
    raw_gate = _mapping(training.get("offline_gate"), "training.offline_gate")
    reported_pass = _strict_bool(raw_gate.get("passed"), "training.offline_gate.passed")
    reported_gain = _finite_float(raw_gate.get("macro_gain"), "training.offline_gate.macro_gain")
    expected_pass = all(row["selected_l1"] <= row["step0_l1"] + 1e-12 for row in tasks.values()) and (
        macro_gain + 1e-12 >= threshold
    )
    if not math.isclose(reported_gain, macro_gain, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("reported offline macro gain is inconsistent")
    if reported_pass != expected_pass:
        raise ValueError("reported offline gate verdict is inconsistent")
    if protocol.get("rollout_eligible") != reported_pass:
        raise ValueError("offline gate and rollout_eligible disagree")
    return {
        "passed": reported_pass,
        "verdict": "PASS" if reported_pass else "FAIL",
        "tasks": tasks,
        "macro_step0_l1": macro_step0,
        "macro_selected_l1": macro_selected,
        "macro_gain": macro_gain,
        "min_macro_gain": threshold,
    }


def build_summary(
    training: Mapping[str, Any],
    screen_payloads: Mapping[int, Mapping[str, Any]],
    joint_control: Mapping[str, Any],
    baseline_outcomes: Mapping[int, Mapping[int, bool]],
    *,
    sources: Mapping[str, str] | None = None,
    source_hashes: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    offline = _offline_summary(training)
    preregistration = _mapping(training.get("rollout_preregistration"), "preregistration")
    prereg_screen = _mapping(preregistration.get("enriched_screen"), "preregistration.screen")
    if _strict_int(prereg_screen.get("episodes"), "preregistration.screen.episodes") != 39:
        raise ValueError("the frozen screen must contain 39 episodes")
    raw_ids = _mapping(prereg_screen.get("episode_ids"), "preregistration.screen.episode_ids")
    screen_ids = {
        task_id: tuple(_strict_int(value, f"screen_ids.{task_id}") for value in _sequence(
            raw_ids.get(str(task_id)), f"screen_ids.{task_id}"
        ))
        for task_id in TARGET_TASK_IDS
    }
    if {task_id: len(ids) for task_id, ids in screen_ids.items()} != EXPECTED_SCREEN_COUNTS:
        raise ValueError("frozen screen must contain 22 task-0 and 17 task-6 episodes")

    joint_outcomes, _ = evaluation_outcomes(joint_control, source="joint_control")
    _validate_h12_protocol(joint_control, "joint_control")
    if not set(TARGET_TASK_IDS).issubset(joint_outcomes):
        raise ValueError("joint control lacks target tasks")

    specialist_outcomes: dict[int, dict[int, bool]] = {}
    descriptions: dict[int, str] = {}
    for task_id in TARGET_TASK_IDS:
        payload = screen_payloads.get(task_id)
        if payload is None:
            raise ValueError(f"missing specialist screen task {task_id}")
        _validate_h12_protocol(payload, f"specialist_task{task_id}")
        outcomes, task_descriptions = evaluation_outcomes(
            payload, source=f"specialist_task{task_id}"
        )
        if set(outcomes) != {task_id}:
            raise ValueError(f"specialist task-{task_id} screen must contain only that task")
        requested = tuple(
            _strict_int(value, f"specialist_task{task_id}.requested_episode_ids")
            for value in _sequence(
                payload.get("requested_episode_ids"),
                f"specialist_task{task_id}.requested_episode_ids",
            )
        )
        if requested != screen_ids[task_id] or set(outcomes[task_id]) != set(requested):
            raise ValueError(f"specialist task-{task_id} cohort differs from preregistration")
        specialist_outcomes[task_id] = outcomes[task_id]
        descriptions[task_id] = task_descriptions[task_id]

    arms = {
        "released_h12": {"label": "Released H12", "tasks": {}},
        "joint_control": {"label": "Joint continued BC", "tasks": {}},
        "specialists": {"label": "Per-task specialists", "tasks": {}},
    }
    comparisons_joint: dict[str, Any] = {}
    comparisons_base: dict[str, Any] = {}
    for task_id in TARGET_TASK_IDS:
        ids = screen_ids[task_id]
        if task_id not in baseline_outcomes:
            raise ValueError(f"baseline lacks task {task_id}")
        for episode_id in ids:
            if episode_id not in joint_outcomes[task_id] or episode_id not in baseline_outcomes[task_id]:
                raise ValueError(f"reference outcomes lack task {task_id} episode {episode_id}")
        arm_maps = {
            "released_h12": baseline_outcomes[task_id],
            "joint_control": joint_outcomes[task_id],
            "specialists": specialist_outcomes[task_id],
        }
        for arm, outcomes in arm_maps.items():
            successes = sum(outcomes[episode_id] for episode_id in ids)
            arms[arm]["tasks"][str(task_id)] = {
                "successes": successes,
                "episodes": len(ids),
            }
        comparisons_joint[str(task_id)] = paired_changes(
            joint_outcomes[task_id], specialist_outcomes[task_id], ids
        )
        comparisons_base[str(task_id)] = paired_changes(
            baseline_outcomes[task_id], specialist_outcomes[task_id], ids
        )
    for arm in arms.values():
        arm["combined"] = {
            "successes": sum(row["successes"] for row in arm["tasks"].values()),
            "episodes": sum(row["episodes"] for row in arm["tasks"].values()),
        }
    observed_joint = {
        task_id: arms["joint_control"]["tasks"][str(task_id)]["successes"]
        for task_id in TARGET_TASK_IDS
    }
    if observed_joint != EXPECTED_JOINT_SCREEN_SUCCESSES:
        raise ValueError(
            f"joint control screen counts differ from frozen values: {observed_joint}"
        )

    def combined_comparison(rows: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
        wins = [(int(task_id), episode) for task_id, row in rows.items() for episode in row["wins"]]
        losses = [(int(task_id), episode) for task_id, row in rows.items() for episode in row["losses"]]
        return {
            "wins": [[task_id, episode] for task_id, episode in wins],
            "losses": [[task_id, episode] for task_id, episode in losses],
            "wins_count": len(wins),
            "losses_count": len(losses),
            "net": len(wins) - len(losses),
        }

    comparisons_joint["combined"] = combined_comparison(comparisons_joint)
    comparisons_base["combined"] = combined_comparison(comparisons_base)

    specialist_counts = {
        task_id: arms["specialists"]["tasks"][str(task_id)]["successes"]
        for task_id in TARGET_TASK_IDS
    }
    combined_successes = arms["specialists"]["combined"]["successes"]
    baseline_regressions = comparisons_base["combined"]["losses_count"]
    gate_rows = {
        "combined_success": {
            "observed": combined_successes,
            "requirement": ">=29/39",
            "passed": combined_successes >= SCREEN_SUCCESS_GATES["combined"],
        },
        "per_task_success": {
            "observed": {str(task_id): specialist_counts[task_id] for task_id in TARGET_TASK_IDS},
            "requirement": "task 0 >=16/22 and task 6 >=12/17",
            "passed": all(
                specialist_counts[task_id] >= SCREEN_SUCCESS_GATES[task_id]
                for task_id in TARGET_TASK_IDS
            ),
            "task_passed": {
                str(task_id): specialist_counts[task_id] >= SCREEN_SUCCESS_GATES[task_id]
                for task_id in TARGET_TASK_IDS
            },
        },
        "nonnegative_paired_net": {
            "observed": {
                str(task_id): comparisons_joint[str(task_id)]["net"]
                for task_id in TARGET_TASK_IDS
            },
            "requirement": "each task >=0 versus joint control",
            "passed": all(
                comparisons_joint[str(task_id)]["net"] >= 0 for task_id in TARGET_TASK_IDS
            ),
        },
        "released_baseline_regressions": {
            "observed": baseline_regressions,
            "requirement": "<=2",
            "passed": baseline_regressions <= 2,
        },
    }
    screen_passed = all(row["passed"] for row in gate_rows.values())
    if not offline["passed"]:
        raise ValueError("the 39-episode screen was unauthorized because offline gate failed")
    full_rollout_authorized = offline["passed"] and screen_passed
    verdict = {
        "offline_gate": "PASS",
        "screen_gate": "PASS" if screen_passed else "FAIL",
        "full_rollout": "AUTHORIZED BUT NOT INCLUDED" if full_rollout_authorized else "NOT AUTHORIZED / NOT RUN",
        "final": "PROCEED TO FULL ROLLOUT" if full_rollout_authorized else "NO FULL ROLLOUT / STOP",
        "stop": not full_rollout_authorized,
        "reason": (
            "The preregistered 39-episode screen failed; the one-seed/no-sweep protocol stops this arm."
            if not screen_passed
            else "Every offline and screen gate passed."
        ),
    }
    return {
        "schema_version": 1,
        "kind": "turbovla_per_task_specialists_final_report",
        "verdict": verdict,
        "offline": offline,
        "screen": {
            "enriched_diagnostic_not_success_estimate": True,
            "episodes": 39,
            "episode_ids": {str(task_id): list(ids) for task_id, ids in screen_ids.items()},
            "arms": arms,
            "specialists_vs_joint": comparisons_joint,
            "specialists_vs_released": comparisons_base,
            "gates": {**gate_rows, "overall": {"passed": screen_passed, "verdict": "PASS" if screen_passed else "FAIL"}},
        },
        "interpretation": {
            "primary": (
                "Offline validation improved for both heads, but the closed-loop result was not "
                "uniformly safe: task 6 gained while task 0 lost outcomes versus the joint head."
            ),
            "causal_limit": (
                "The screen supports task-dependent redistribution, not a general improvement from "
                "separating specialist capacity."
            ),
            "policy": "No seed retry, threshold change, full target rollout, or full-suite rollout is permitted.",
        },
        "provenance": {
            "sources": dict(sources or {}),
            "sha256": dict(source_hashes or {}),
            "base_checkpoint": training.get("base_checkpoint"),
            "base_checkpoint_sha256": training.get("base_checkpoint_sha256"),
            "joint_bc_checkpoint": training.get("joint_bc_checkpoint"),
            "joint_bc_checkpoint_sha256": training.get("joint_bc_checkpoint_sha256"),
            "specialist_checkpoints": training.get("merged_checkpoints"),
            "cache": _mapping(training.get("cache_audit"), "training.cache_audit").get("path"),
            "cache_sha256": _mapping(training.get("cache_audit"), "training.cache_audit").get("sha256"),
        },
    }


def summary_to_markdown(summary: Mapping[str, Any], image_name: str) -> str:
    offline = summary["offline"]
    screen = summary["screen"]
    verdict = summary["verdict"]
    lines = [
        "# Per-task specialist final bounded trial",
        "",
        "> **NO FULL ROLLOUT / STOP.** The offline gate passed, but the frozen "
        "39-episode screen failed. No full target or full-suite evaluation was run.",
        "",
        f"![Per-task specialist final summary]({image_name})",
        "",
        "## Verdict",
        "",
        f"- Offline validation gate: **{verdict['offline_gate']}**.",
        f"- Enriched screen gate: **{verdict['screen_gate']}**.",
        f"- Final decision: **{verdict['final']}**.",
        "- The one-seed/no-sweep stop rule prohibits retries, threshold changes, and a full rollout.",
        "",
        "## Offline action validation",
        "",
        "Step 0 is the joint continued-BC initialization. Lower action L1 is better.",
        "",
        "| Task | Step 0 L1 | Selected L1 | Absolute gain | Selected step | Verdict |",
        "|---:|---:|---:|---:|---:|:---:|",
    ]
    for task_id in TARGET_TASK_IDS:
        row = offline["tasks"][str(task_id)]
        lines.append(
            f"| {task_id} | {row['step0_l1']:.8f} | {row['selected_l1']:.8f} | "
            f"{row['gain']:.8f} | {row['selected_step']} | "
            f"{'PASS' if row['selected_l1'] <= row['step0_l1'] else 'FAIL'} |"
        )
    lines.extend(
        [
            f"| **Macro** | **{offline['macro_step0_l1']:.8f}** | "
            f"**{offline['macro_selected_l1']:.8f}** | **{offline['macro_gain']:.8f}** | — | "
            f"**{offline['verdict']}** |",
            "",
            f"The macro gain was `{offline['macro_gain']:.8f}`, above the frozen "
            f"`{offline['min_macro_gain']:.8f}` requirement.",
            "",
            "## Frozen 39-episode screen",
            "",
            "This is an enriched diagnostic cohort, not an unbiased success-rate estimate.",
            "",
            "| Arm | Task 0 | Task 6 | Combined |",
            "|---|---:|---:|---:|",
        ]
    )
    for key in ("released_h12", "joint_control", "specialists"):
        arm = screen["arms"][key]
        t0, t6, combined = arm["tasks"]["0"], arm["tasks"]["6"], arm["combined"]
        lines.append(
            f"| {arm['label']} | {t0['successes']}/{t0['episodes']} | "
            f"{t6['successes']}/{t6['episodes']} | "
            f"{combined['successes']}/{combined['episodes']} |"
        )
    lines.extend(
        [
            "",
            "## Paired specialist changes versus joint continued BC",
            "",
            "| Scope | Wins | Losses | Net | Win episodes | Loss episodes |",
            "|---|---:|---:|---:|---|---|",
        ]
    )
    for key, label in (("0", "Task 0"), ("6", "Task 6"), ("combined", "Combined")):
        row = screen["specialists_vs_joint"][key]
        wins = ", ".join(map(str, row["wins"])) or "—"
        losses = ", ".join(map(str, row["losses"])) or "—"
        lines.append(
            f"| {label} | {row['wins_count']} | {row['losses_count']} | "
            f"{row['net']:+d} | {wins} | {losses} |"
        )
    lines.extend(
        [
            "",
            "Combined episode entries use `[task, episode]`. Task 0 lost episodes 7 and 39; "
            "task 6 gained episodes 11, 12, 38, and 49 but lost episode 35.",
            "",
            "## Screen gate audit",
            "",
            "| Criterion | Observed | Requirement | Verdict |",
            "|---|---:|---|:---:|",
        ]
    )
    gates = screen["gates"]
    lines.extend(
        [
            f"| Combined success | {screen['arms']['specialists']['combined']['successes']}/39 | "
            f"{gates['combined_success']['requirement']} | "
            f"{'PASS' if gates['combined_success']['passed'] else '**FAIL**'} |",
            f"| Per-task success | T0 {screen['arms']['specialists']['tasks']['0']['successes']}/22; "
            f"T6 {screen['arms']['specialists']['tasks']['6']['successes']}/17 | "
            f"{gates['per_task_success']['requirement']} | "
            f"{'PASS' if gates['per_task_success']['passed'] else '**FAIL**'} |",
            f"| Nonnegative paired net | T0 {gates['nonnegative_paired_net']['observed']['0']:+d}; "
            f"T6 {gates['nonnegative_paired_net']['observed']['6']:+d} | "
            f"{gates['nonnegative_paired_net']['requirement']} | "
            f"{'PASS' if gates['nonnegative_paired_net']['passed'] else '**FAIL**'} |",
            f"| Released-baseline regressions | {gates['released_baseline_regressions']['observed']} | "
            f"{gates['released_baseline_regressions']['requirement']} | "
            f"{'PASS' if gates['released_baseline_regressions']['passed'] else '**FAIL**'} |",
            "",
            "## Interpretation",
            "",
            "- Offline action L1 improved for both specialist heads, so the offline gate correctly "
            "authorized the screen.",
            "- Closed loop, the task-6 specialist improved over the joint head, while task 0 "
            "regressed. The combined gain was only one episode and missed the frozen combined gate.",
            "- Independent capacity therefore redistributed outcomes rather than delivering a "
            "uniformly safe improvement.",
            "- Per the preregistration, this arm stops here. The result does not authorize a full "
            "100-target or 500-episode rollout.",
            "",
            "## Provenance",
            "",
        ]
    )
    sources = summary["provenance"]["sources"]
    hashes = summary["provenance"]["sha256"]
    for key in ("training_json", "task0_screen_json", "task6_screen_json", "joint_control_json", "baseline_log"):
        lines.append(f"- {key}: `{sources.get(key)}` — SHA-256 `{hashes.get(key)}`")
    lines.extend(
        [
            f"- Released base SHA-256: `{summary['provenance']['base_checkpoint_sha256']}`",
            f"- Joint continued-BC SHA-256: `{summary['provenance']['joint_bc_checkpoint_sha256']}`",
            "",
        ]
    )
    return "\n".join(lines)


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _plot_offline(ax: plt.Axes, summary: Mapping[str, Any]) -> None:
    offline = summary["offline"]
    x = np.arange(2)
    step0 = np.asarray([offline["tasks"][str(task_id)]["step0_l1"] * 1000 for task_id in TARGET_TASK_IDS])
    selected = np.asarray([offline["tasks"][str(task_id)]["selected_l1"] * 1000 for task_id in TARGET_TASK_IDS])
    for index, task_id in enumerate(TARGET_TASK_IDS):
        ax.plot(
            [x[index] - 0.13, x[index] + 0.13],
            [step0[index], selected[index]],
            color=COLORS["selected"],
            linewidth=2.4,
            zorder=2,
        )
        ax.scatter(x[index] - 0.13, step0[index], s=90, color=COLORS["step0"], label="Step 0" if index == 0 else None, zorder=3)
        ax.scatter(x[index] + 0.13, selected[index], s=90, color=COLORS["selected"], label="Selected" if index == 0 else None, zorder=3)
        gain = offline["tasks"][str(task_id)]["gain"]
        step = offline["tasks"][str(task_id)]["selected_step"]
        ax.text(
            x[index],
            min(step0[index], selected[index]) - 0.035,
            f"Δ −{gain:.6f}\nstep {step}",
            ha="center",
            va="top",
            fontsize=9,
            color=COLORS["text"],
        )
    low = min(selected.min(), step0.min()) - 0.12
    high = max(selected.max(), step0.max()) + 0.10
    ax.set_ylim(low, high)
    ax.set_xticks(x, ["Task 0", "Task 6"])
    ax.set_ylabel("Validation action L1 × 1000 (lower is better)")
    ax.set_title("A  Offline selection passed")
    ax.grid(axis="y", color=COLORS["grid"], linewidth=0.8)
    ax.legend(frameon=False, loc="upper right")
    ax.text(
        0.02,
        0.04,
        f"Macro gain {offline['macro_gain']:.6f}  ≥  {offline['min_macro_gain']:.6f}",
        transform=ax.transAxes,
        fontsize=9.5,
        color=COLORS["pass"],
        fontweight="bold",
    )


def _plot_screen_counts(ax: plt.Axes, summary: Mapping[str, Any]) -> None:
    screen = summary["screen"]
    categories = ("Task 0", "Task 6", "Combined")
    joint = [
        screen["arms"]["joint_control"]["tasks"]["0"]["successes"],
        screen["arms"]["joint_control"]["tasks"]["6"]["successes"],
        screen["arms"]["joint_control"]["combined"]["successes"],
    ]
    specialist = [
        screen["arms"]["specialists"]["tasks"]["0"]["successes"],
        screen["arms"]["specialists"]["tasks"]["6"]["successes"],
        screen["arms"]["specialists"]["combined"]["successes"],
    ]
    denominators = (22, 17, 39)
    thresholds = (16, 12, 29)
    x = np.arange(3)
    width = 0.34
    bars_joint = ax.bar(x - width / 2, joint, width, color=COLORS["joint"], label="Joint BC")
    bars_specialist = ax.bar(x + width / 2, specialist, width, color=COLORS["specialist"], label="Specialists")
    for bars, values in ((bars_joint, joint), (bars_specialist, specialist)):
        for index, (bar, value) in enumerate(zip(bars, values)):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.45, f"{value}/{denominators[index]}", ha="center", fontsize=9.2, fontweight="bold")
    for index, threshold in enumerate(thresholds):
        ax.plot([x[index] + 0.02, x[index] + 0.32], [threshold, threshold], color=COLORS["gate"], linewidth=2.2)
        ax.text(x[index] + 0.34, threshold, "gate", va="center", fontsize=8.3, color=COLORS["gate"])
    ax.set_xticks(x, categories)
    ax.set_ylabel("Successful episodes in frozen cohort")
    ax.set_ylim(0, 33)
    ax.set_title("B  Screen: total improved by one, gates still failed")
    ax.grid(axis="y", color=COLORS["grid"], linewidth=0.8)
    ax.legend(frameon=False, loc="upper left")


def _plot_paired(ax: plt.Axes, summary: Mapping[str, Any]) -> None:
    comparison = summary["screen"]["specialists_vs_joint"]
    keys = ("0", "6", "combined")
    labels = ("Task 0", "Task 6", "Combined")
    wins = np.asarray([comparison[key]["wins_count"] for key in keys])
    losses = -np.asarray([comparison[key]["losses_count"] for key in keys])
    y = np.arange(3)
    ax.barh(y, wins, color=COLORS["win"], height=0.34, label="Specialist-only wins")
    ax.barh(y, losses, color=COLORS["loss"], height=0.34, label="Joint-only wins / specialist losses")
    for index, key in enumerate(keys):
        ax.text(wins[index] + 0.12, index, f"+{wins[index]}", va="center", fontsize=10, fontweight="bold", color=COLORS["win"])
        ax.text(losses[index] - 0.12, index, f"−{abs(losses[index])}", va="center", ha="right", fontsize=10, fontweight="bold", color=COLORS["loss"])
        ax.text(5.25, index, f"net {comparison[key]['net']:+d}", va="center", ha="right", fontsize=9.5, color=COLORS["text"])
    ax.axvline(0, color="#858B94", linewidth=1)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(-3.8, 5.5)
    ax.set_xlabel("Exact paired episode changes vs joint BC")
    ax.set_title("C  Task 6 gains did not offset task 0 safety failure")
    ax.grid(axis="x", color=COLORS["grid"], linewidth=0.8)
    ax.text(
        0.02,
        0.985,
        "Green: specialist-only wins   ·   Red: specialist losses",
        transform=ax.transAxes,
        va="top",
        fontsize=8.5,
        color=COLORS["muted"],
    )


def _plot_verdict(ax: plt.Axes, summary: Mapping[str, Any]) -> None:
    ax.axis("off")
    gates = summary["screen"]["gates"]
    rows = [
        ("Offline macro action-L1", "PASS", f"gain {summary['offline']['macro_gain']:.6f} ≥ {summary['offline']['min_macro_gain']:.6f}"),
        ("Combined screen", "FAIL", f"{summary['screen']['arms']['specialists']['combined']['successes']}/39 < 29/39"),
        ("Per-task screen", "FAIL", "T0 14/22 < 16/22 · T6 14/17 ≥ 12/17"),
        ("Paired safety vs joint", "FAIL", "T0 net −2 · T6 net +3"),
        ("Baseline regressions", "PASS", f"{gates['released_baseline_regressions']['observed']} ≤ 2"),
    ]
    ax.set_title("D  Preregistered decision", loc="left")
    y = 0.84
    for label, verdict, detail in rows:
        color = COLORS["pass"] if verdict == "PASS" else COLORS["fail"]
        box = FancyBboxPatch(
            (0.02, y - 0.035),
            0.14,
            0.075,
            boxstyle="round,pad=0.012,rounding_size=0.018",
            linewidth=0,
            facecolor=color,
            alpha=0.13,
            transform=ax.transAxes,
        )
        ax.add_patch(box)
        ax.text(0.09, y, verdict, ha="center", va="center", transform=ax.transAxes, color=color, fontweight="bold", fontsize=10)
        ax.text(0.19, y + 0.012, label, transform=ax.transAxes, fontsize=10.5, fontweight="bold", va="center", color=COLORS["text"])
        ax.text(0.19, y - 0.022, detail, transform=ax.transAxes, fontsize=9.1, va="center", color=COLORS["muted"])
        y -= 0.14
    ax.text(0.02, 0.07, "NO FULL ROLLOUT / STOP", transform=ax.transAxes, fontsize=18, fontweight="bold", color=COLORS["fail"])
    ax.text(0.02, 0.018, "One seed · no sweep · no retry · no 100/500-episode evaluation", transform=ax.transAxes, fontsize=9.6, color=COLORS["muted"])


def render_figure(
    output: Path,
    summary: Mapping[str, Any],
    *,
    title: str,
) -> tuple[Path, Path]:
    _configure_style()
    fig = plt.figure(figsize=(15.8, 10.8), facecolor="white")
    grid = fig.add_gridspec(2, 2, hspace=0.39, wspace=0.32)
    _plot_offline(fig.add_subplot(grid[0, 0]), summary)
    _plot_screen_counts(fig.add_subplot(grid[0, 1]), summary)
    _plot_paired(fig.add_subplot(grid[1, 0]), summary)
    _plot_verdict(fig.add_subplot(grid[1, 1]), summary)
    fig.suptitle(title, fontsize=19, fontweight="bold", y=0.985)
    fig.text(
        0.5,
        0.955,
        "Horizon 12 · exact 39-episode pairing · offline-selected checkpoints · no phase switching",
        ha="center",
        fontsize=10.5,
        color=COLORS["muted"],
    )
    fig.text(
        0.5,
        0.012,
        "The enriched screen is diagnostic, not an unbiased task-success estimate. Full rollout was not run.",
        ha="center",
        fontsize=9.3,
        color=COLORS["muted"],
    )
    fig.subplots_adjust(left=0.075, right=0.98, top=0.91, bottom=0.075)
    png_path = Path(output).with_suffix(".png")
    svg_path = Path(output).with_suffix(".svg")
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=180, bbox_inches="tight", facecolor="white")
    fig.savefig(svg_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return png_path, svg_path


def write_outputs(
    output: Path,
    summary: Mapping[str, Any],
    *,
    title: str,
) -> tuple[Path, Path, Path, Path]:
    png_path, svg_path = render_figure(output, summary, title=title)
    report_json = png_path.with_suffix(".report.json")
    report_markdown = png_path.with_suffix(".report.md")
    report_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    report_markdown.write_text(
        summary_to_markdown(summary, png_path.name), encoding="utf-8"
    )
    return png_path, svg_path, report_json, report_markdown


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    paths = {
        "training_json": Path(args.training_json),
        "task0_screen_json": Path(args.task0_screen_json),
        "task6_screen_json": Path(args.task6_screen_json),
        "joint_control_json": Path(args.joint_control_json),
        "baseline_log": Path(args.baseline_log),
    }
    payloads = {
        key: _read_json(path)
        for key, path in paths.items()
        if key != "baseline_log"
    }
    if not paths["baseline_log"].is_file():
        raise FileNotFoundError(paths["baseline_log"])
    baseline = baseline_outcomes_from_text(
        paths["baseline_log"].read_text(encoding="utf-8")
    )
    sources = {key: str(path) for key, path in paths.items()}
    hashes = {key: sha256_file(path) for key, path in paths.items()}
    summary = build_summary(
        payloads["training_json"],
        {
            0: payloads["task0_screen_json"],
            6: payloads["task6_screen_json"],
        },
        payloads["joint_control_json"],
        baseline,
        sources=sources,
        source_hashes=hashes,
    )
    for path in write_outputs(Path(args.output), summary, title=args.title):
        print(f"Saved per-task specialist final report: {path}")


if __name__ == "__main__":
    main()
