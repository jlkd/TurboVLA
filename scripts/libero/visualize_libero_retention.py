#!/usr/bin/env python3
"""Render an exact paired LIBERO-Long full-suite retention comparison."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402


EPISODE_PATTERN = re.compile(r"task=(\d+) episode=(\d+) success=(True|False)")
DEFAULT_TASK_IDS = tuple(range(10))
DEFAULT_TRAINED_TASK_IDS = (0, 6)
DEFAULT_EPISODES_PER_TASK = 50
DEFAULT_GATE_MIN_SUCCESSES = 464

COLORS = {
    "baseline": "#4C78A8",
    "candidate": "#8D99AE",
    "fixed": "#2E9D64",
    "regressed": "#D64F4F",
    "positive": "#2A9D8F",
    "negative": "#D64F4F",
    "neutral": "#8D99AE",
    "trained_span": "#FFF2CC",
    "gate": "#7A5195",
    "grid": "#E9EBEF",
    "text": "#30343B",
    "muted": "#666B73",
}


@dataclass(frozen=True)
class EvaluationRun:
    label: str
    source: str
    outcome_source: str
    ckpt_path: str
    task_suite_name: str
    outcomes: dict[int, dict[int, bool]]
    task_descriptions: dict[int, str]
    metadata: dict[str, Any]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline-log",
        default="outputs/evaluation/long_50trials_mj332.log",
        help="Exact H12 baseline log containing task/episode success lines.",
    )
    parser.add_argument(
        "--baseline-json",
        default="outputs/evaluation/long_50trials_mj332.json",
        help="Aggregate JSON paired with --baseline-log.",
    )
    parser.add_argument("--candidate-json", required=True)
    parser.add_argument(
        "--output",
        default=(
            "outputs/evaluation/subgoal_continued_bc_seed42/"
            "long_all10_50_summary.png"
        ),
        help="Output stem or PNG path; PNG, SVG, report JSON, and Markdown are written.",
    )
    parser.add_argument(
        "--title",
        default="TurboVLA LIBERO-Long: full-suite continued-BC retention",
    )
    parser.add_argument(
        "--trained-task-ids",
        default="0,6",
        help="Comma-separated tasks represented in the continued-BC training cache.",
    )
    parser.add_argument(
        "--gate-min-successes",
        type=int,
        default=DEFAULT_GATE_MIN_SUCCESSES,
        help="Minimum aggregate successes required for the retention gate.",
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


def _bool(value: Any, field: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{field} must be a boolean")
    return value


def _integer_id(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be an integer")
    return value


def _parse_task_ids(text: str) -> tuple[int, ...]:
    try:
        task_ids = tuple(int(part.strip()) for part in text.split(",") if part.strip())
    except ValueError as error:
        raise ValueError("--trained-task-ids must contain comma-separated integers") from error
    if not task_ids:
        raise ValueError("--trained-task-ids cannot be empty")
    if len(set(task_ids)) != len(task_ids):
        raise ValueError("--trained-task-ids contains duplicates")
    return task_ids


def baseline_outcomes_from_text(text: str) -> dict[int, dict[int, bool]]:
    """Extract exact task-local episode outcomes from an evaluator log."""

    outcomes: dict[int, dict[int, bool]] = {}
    for task_text, episode_text, success_text in EPISODE_PATTERN.findall(text):
        task_id = int(task_text)
        episode_id = int(episode_text)
        task_outcomes = outcomes.setdefault(task_id, {})
        if episode_id in task_outcomes:
            raise ValueError(f"baseline log contains duplicate task={task_id} episode={episode_id}")
        task_outcomes[episode_id] = success_text == "True"
    if not outcomes:
        raise ValueError("baseline log contains no task/episode success records")
    return outcomes


def _validate_declared_rate(task: Mapping[str, Any], *, source: str, task_id: int) -> None:
    episodes = int(task["episodes"])
    successes = int(task["successes"])
    if episodes <= 0:
        raise ValueError(f"{source} task {task_id} has a non-positive episode total")
    if not 0 <= successes <= episodes:
        raise ValueError(f"{source} task {task_id} has an invalid success total")
    if "success_rate" in task:
        declared = float(task["success_rate"])
        expected = successes / episodes
        if not math.isfinite(declared) or not 0.0 <= declared <= 1.0:
            raise ValueError(f"{source} task {task_id} success_rate must be finite and in [0, 1]")
        if abs(declared - expected) > 1e-9:
            raise ValueError(f"{source} task {task_id} success_rate is inconsistent")


def evaluation_run_from_payload(
    payload: Mapping[str, Any],
    *,
    label: str,
    source: str = "<memory>",
    outcome_source: str | None = None,
    external_outcomes: Mapping[int, Mapping[int, bool]] | None = None,
) -> EvaluationRun:
    """Validate aggregate task rows and, when present, exact episode outcomes."""

    raw_tasks = _sequence(payload.get("tasks"), f"{source}.tasks")
    outcomes: dict[int, dict[int, bool]] = {}
    descriptions: dict[int, str] = {}
    for task_index, raw_task in enumerate(raw_tasks):
        task = _mapping(raw_task, f"{source}.tasks[{task_index}]")
        task_id = _integer_id(task.get("task_id"), f"{source}.tasks[{task_index}].task_id")
        if task_id in outcomes:
            raise ValueError(f"{source} contains duplicate task {task_id}")
        _validate_declared_rate(task, source=source, task_id=task_id)
        descriptions[task_id] = str(task.get("task_description", ""))

        if external_outcomes is None:
            raw_episodes = _sequence(
                task.get("episode_results"),
                f"{source}.task[{task_id}].episode_results",
            )
            task_outcomes: dict[int, bool] = {}
            for episode_index, raw_episode in enumerate(raw_episodes):
                episode = _mapping(
                    raw_episode,
                    f"{source}.task[{task_id}].episode_results[{episode_index}]",
                )
                episode_id = _integer_id(
                    episode.get("episode_idx"),
                    f"{source}.task[{task_id}].episode_results[{episode_index}].episode_idx",
                )
                if episode_id in task_outcomes:
                    raise ValueError(
                        f"{source} task {task_id} contains duplicate episode {episode_id}"
                    )
                task_outcomes[episode_id] = _bool(
                    episode.get("success"),
                    f"{source}.task[{task_id}].episode[{episode_id}].success",
                )
        else:
            if task_id not in external_outcomes:
                raise ValueError(f"{source} aggregate task {task_id} is absent from the baseline log")
            task_outcomes = {}
            for raw_episode_id, success in external_outcomes[task_id].items():
                episode_id = _integer_id(
                    raw_episode_id,
                    f"baseline task {task_id} episode ID",
                )
                task_outcomes[episode_id] = _bool(
                    success,
                    f"baseline task {task_id} episode {episode_id}",
                )

        if len(task_outcomes) != int(task["episodes"]):
            raise ValueError(f"{source} task {task_id} episode total is inconsistent")
        if sum(task_outcomes.values()) != int(task["successes"]):
            raise ValueError(f"{source} task {task_id} success total is inconsistent")
        outcomes[task_id] = task_outcomes

    if external_outcomes is not None and set(outcomes) != set(external_outcomes):
        missing = sorted(set(external_outcomes) - set(outcomes))
        extra = sorted(set(outcomes) - set(external_outcomes))
        raise ValueError(f"baseline JSON/log task sets differ: missing={missing}, extra={extra}")

    total_episodes = sum(len(task_outcomes) for task_outcomes in outcomes.values())
    total_successes = sum(sum(task_outcomes.values()) for task_outcomes in outcomes.values())
    if "total_episodes" in payload and int(payload["total_episodes"]) != total_episodes:
        raise ValueError(f"{source} root total_episodes is inconsistent")
    if "total_successes" in payload and int(payload["total_successes"]) != total_successes:
        raise ValueError(f"{source} root total_successes is inconsistent")
    if "overall_success_rate" in payload:
        declared = float(payload["overall_success_rate"])
        if not math.isfinite(declared) or not 0.0 <= declared <= 1.0:
            raise ValueError(f"{source} root overall_success_rate must be finite and in [0, 1]")
        if abs(declared - total_successes / total_episodes) > 1e-9:
            raise ValueError(f"{source} root overall_success_rate is inconsistent")

    ckpt_path = str(payload.get("ckpt_path", ""))
    task_suite_name = str(payload.get("task_suite_name", ""))
    if not ckpt_path:
        raise ValueError(f"{source} lacks ckpt_path")
    if not task_suite_name:
        raise ValueError(f"{source} lacks task_suite_name")
    metadata_fields = (
        "script",
        "requested_task_ids",
        "requested_episode_ids",
        "num_trials_per_task",
        "num_open_loop_steps",
        "instruction_mode",
        "phase_source",
        "active_subgoal_scope",
        "phase_predicate_telemetry",
        "predicate_telemetry_used_for_control",
        "subgoal_task_specs",
        "seed",
        "precision",
        "dinov3_output_hidden_states",
    )
    return EvaluationRun(
        label=label,
        source=source,
        outcome_source=outcome_source or source,
        ckpt_path=ckpt_path,
        task_suite_name=task_suite_name,
        outcomes=outcomes,
        task_descriptions=descriptions,
        metadata={field: payload.get(field) for field in metadata_fields},
    )


def load_baseline_run(log_path: Path, json_path: Path) -> EvaluationRun:
    if not log_path.is_file():
        raise FileNotFoundError(log_path)
    outcomes = baseline_outcomes_from_text(log_path.read_text(encoding="utf-8"))
    return evaluation_run_from_payload(
        _read_json(json_path),
        label="Exact H12 baseline",
        source=str(json_path),
        outcome_source=str(log_path),
        external_outcomes=outcomes,
    )


def load_candidate_run(path: Path) -> EvaluationRun:
    return evaluation_run_from_payload(
        _read_json(path),
        label="Continued BC",
        source=str(path),
    )


def paired_outcome_summary(
    reference: Mapping[int, bool],
    candidate: Mapping[int, bool],
    episode_ids: Sequence[int],
) -> dict[str, Any]:
    ids = tuple(int(episode_id) for episode_id in episode_ids)
    if len(set(ids)) != len(ids):
        raise ValueError("paired comparison episode IDs contain duplicates")
    if any(episode_id not in reference for episode_id in ids):
        raise ValueError("paired comparison is missing baseline episode IDs")
    if any(episode_id not in candidate for episode_id in ids):
        raise ValueError("paired comparison is missing candidate episode IDs")
    fixed = [episode_id for episode_id in ids if not reference[episode_id] and candidate[episode_id]]
    regressed = [episode_id for episode_id in ids if reference[episode_id] and not candidate[episode_id]]
    stable_success = [episode_id for episode_id in ids if reference[episode_id] and candidate[episode_id]]
    stable_failure = [
        episode_id for episode_id in ids if not reference[episode_id] and not candidate[episode_id]
    ]
    return {
        "fixed": fixed,
        "regressed": regressed,
        "stable_success": stable_success,
        "stable_failure": stable_failure,
        "fixed_count": len(fixed),
        "regressed_count": len(regressed),
        "stable_success_count": len(stable_success),
        "stable_failure_count": len(stable_failure),
        "net": len(fixed) - len(regressed),
        "matched_episodes": len(ids),
    }


def _merge_paired(per_task: Mapping[str, Mapping[str, Any]], task_ids: Sequence[int]) -> dict[str, Any]:
    merged = {key: [] for key in ("fixed", "regressed", "stable_success", "stable_failure")}
    for task_id in task_ids:
        paired = per_task[str(task_id)]
        for key in merged:
            merged[key].extend([[task_id, episode_id] for episode_id in paired[key]])
    return {
        **merged,
        "fixed_count": len(merged["fixed"]),
        "regressed_count": len(merged["regressed"]),
        "stable_success_count": len(merged["stable_success"]),
        "stable_failure_count": len(merged["stable_failure"]),
        "net": len(merged["fixed"]) - len(merged["regressed"]),
        "matched_episodes": sum(int(per_task[str(task_id)]["matched_episodes"]) for task_id in task_ids),
    }


def _aggregate_stratum(
    task_ids: Sequence[int],
    task_summaries: Mapping[str, Mapping[str, Any]],
    per_task_paired: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    task_ids = tuple(int(task_id) for task_id in task_ids)
    episodes = sum(int(task_summaries[str(task_id)]["episodes"]) for task_id in task_ids)
    baseline_successes = sum(
        int(task_summaries[str(task_id)]["baseline_successes"]) for task_id in task_ids
    )
    candidate_successes = sum(
        int(task_summaries[str(task_id)]["candidate_successes"]) for task_id in task_ids
    )
    paired = _merge_paired(per_task_paired, task_ids)
    if candidate_successes - baseline_successes != int(paired["net"]):
        raise ValueError("paired net does not equal the aggregate success delta")
    return {
        "task_ids": list(task_ids),
        "episodes": episodes,
        "baseline_successes": baseline_successes,
        "candidate_successes": candidate_successes,
        "baseline_success_rate": baseline_successes / episodes,
        "candidate_success_rate": candidate_successes / episodes,
        "delta_successes": candidate_successes - baseline_successes,
        "delta_percentage_points": 100 * (candidate_successes - baseline_successes) / episodes,
        "paired": paired,
    }


def _validate_retention_protocol(
    baseline: EvaluationRun,
    candidate: EvaluationRun,
    *,
    task_ids: Sequence[int],
    expected_episodes_per_task: int,
) -> None:
    required_tasks = set(task_ids)
    if set(baseline.outcomes) != required_tasks:
        raise ValueError(
            f"baseline tasks {sorted(baseline.outcomes)} do not match required tasks {sorted(required_tasks)}"
        )
    if set(candidate.outcomes) != required_tasks:
        raise ValueError(
            f"candidate tasks {sorted(candidate.outcomes)} do not match required tasks {sorted(required_tasks)}"
        )
    if baseline.task_suite_name != candidate.task_suite_name:
        raise ValueError("baseline and candidate task suites differ")
    if baseline.task_suite_name != "libero_10":
        raise ValueError("full-suite retention requires task_suite_name='libero_10'")
    for field in ("num_trials_per_task", "num_open_loop_steps", "seed", "precision"):
        if baseline.metadata[field] != candidate.metadata[field]:
            raise ValueError(f"baseline and candidate differ in protocol field {field!r}")
    if candidate.metadata["instruction_mode"] != "task":
        raise ValueError("retention candidate must use instruction_mode='task'")
    if candidate.metadata["phase_source"] != "none":
        raise ValueError("retention candidate must use phase_source='none'")
    if candidate.metadata["active_subgoal_scope"] != "all":
        raise ValueError(
            "phase_source='none' retention requires active_subgoal_scope='all' as the evaluator sentinel"
        )
    if candidate.metadata.get("num_open_loop_steps") != 12:
        raise ValueError("full-suite retention requires horizon 12")
    if candidate.metadata["phase_predicate_telemetry"] is not False:
        raise ValueError("phase_source='none' retention must disable phase predicate telemetry")
    if candidate.metadata["predicate_telemetry_used_for_control"] is not False:
        raise ValueError("retention candidate must not use predicate telemetry for control")
    if candidate.metadata["subgoal_task_specs"] != {}:
        raise ValueError("phase_source='none' retention must not load subgoal task specifications")

    for run in (baseline, candidate):
        requested_tasks = run.metadata.get("requested_task_ids")
        if requested_tasks is not None:
            requested = {
                _integer_id(value, f"{run.source}.requested_task_ids")
                for value in _sequence(requested_tasks, f"{run.source}.requested_task_ids")
            }
            if requested != required_tasks:
                raise ValueError(f"{run.label} requested_task_ids do not match the evaluated task set")
        requested_episodes = run.metadata.get("requested_episode_ids")
        if requested_episodes is not None:
            requested = {
                _integer_id(value, f"{run.source}.requested_episode_ids")
                for value in _sequence(requested_episodes, f"{run.source}.requested_episode_ids")
            }
            expected_ids = set(range(expected_episodes_per_task))
            if requested != expected_ids:
                raise ValueError(f"{run.label} requested_episode_ids do not match the required episode IDs")

    for task_id in task_ids:
        baseline_ids = set(baseline.outcomes[task_id])
        candidate_ids = set(candidate.outcomes[task_id])
        expected_ids = set(range(expected_episodes_per_task))
        if len(baseline_ids) != expected_episodes_per_task:
            raise ValueError(
                f"baseline task {task_id} has {len(baseline_ids)} episodes; "
                f"expected {expected_episodes_per_task}"
            )
        if len(candidate_ids) != expected_episodes_per_task:
            raise ValueError(
                f"candidate task {task_id} has {len(candidate_ids)} episodes; "
                f"expected {expected_episodes_per_task}"
            )
        if baseline_ids != expected_ids:
            missing = sorted(expected_ids - baseline_ids)
            extra = sorted(baseline_ids - expected_ids)
            raise ValueError(
                f"baseline task {task_id} does not use exact episode IDs 0.."
                f"{expected_episodes_per_task - 1}: missing={missing}, extra={extra}"
            )
        if candidate_ids != baseline_ids:
            missing = sorted(baseline_ids - candidate_ids)
            extra = sorted(candidate_ids - baseline_ids)
            raise ValueError(
                f"candidate task {task_id} is not exactly paired: missing={missing}, extra={extra}"
            )
        baseline_description = baseline.task_descriptions.get(task_id, "")
        candidate_description = candidate.task_descriptions.get(task_id, "")
        if baseline_description and candidate_description != baseline_description:
            raise ValueError(f"baseline and candidate task descriptions differ for task {task_id}")


def build_retention_summary(
    baseline: EvaluationRun,
    candidate: EvaluationRun,
    *,
    task_ids: Sequence[int] = DEFAULT_TASK_IDS,
    trained_task_ids: Sequence[int] = DEFAULT_TRAINED_TASK_IDS,
    expected_episodes_per_task: int = DEFAULT_EPISODES_PER_TASK,
    gate_min_successes: int = DEFAULT_GATE_MIN_SUCCESSES,
) -> dict[str, Any]:
    task_ids = tuple(int(task_id) for task_id in task_ids)
    trained_task_ids = tuple(int(task_id) for task_id in trained_task_ids)
    if not task_ids or len(set(task_ids)) != len(task_ids):
        raise ValueError("task_ids must be non-empty and unique")
    if not set(trained_task_ids).issubset(task_ids):
        raise ValueError("trained_task_ids must be a subset of task_ids")
    if len(set(trained_task_ids)) != len(trained_task_ids):
        raise ValueError("trained_task_ids contains duplicates")
    if not trained_task_ids or set(trained_task_ids) == set(task_ids):
        raise ValueError("trained_task_ids and retention-only task IDs must both be non-empty")
    expected_total = len(task_ids) * expected_episodes_per_task
    if not 0 <= gate_min_successes <= expected_total:
        raise ValueError("gate_min_successes must be within the evaluated episode total")
    _validate_retention_protocol(
        baseline,
        candidate,
        task_ids=task_ids,
        expected_episodes_per_task=expected_episodes_per_task,
    )

    trained_set = set(trained_task_ids)
    other_task_ids = tuple(task_id for task_id in task_ids if task_id not in trained_set)
    tasks: dict[str, Any] = {}
    per_task_paired: dict[str, Any] = {}
    for task_id in task_ids:
        ids = tuple(sorted(baseline.outcomes[task_id]))
        paired = paired_outcome_summary(
            baseline.outcomes[task_id],
            candidate.outcomes[task_id],
            ids,
        )
        baseline_successes = sum(baseline.outcomes[task_id].values())
        candidate_successes = sum(candidate.outcomes[task_id].values())
        tasks[str(task_id)] = {
            "task_id": task_id,
            "task_description": baseline.task_descriptions[task_id],
            "continued_bc_training_task": task_id in trained_set,
            "episodes": len(ids),
            "baseline_successes": baseline_successes,
            "candidate_successes": candidate_successes,
            "baseline_success_rate": baseline_successes / len(ids),
            "candidate_success_rate": candidate_successes / len(ids),
            "delta_successes": candidate_successes - baseline_successes,
            "delta_percentage_points": 100 * (candidate_successes - baseline_successes) / len(ids),
            "paired": paired,
        }
        per_task_paired[str(task_id)] = paired

    combined = _aggregate_stratum(task_ids, tasks, per_task_paired)
    trained = _aggregate_stratum(trained_task_ids, tasks, per_task_paired)
    other = _aggregate_stratum(other_task_ids, tasks, per_task_paired)
    observed = int(combined["candidate_successes"])
    passed = observed >= gate_min_successes
    return {
        "schema_version": 1,
        "comparison": "exact task-local episode pairing",
        "task_suite_name": baseline.task_suite_name,
        "task_ids": list(task_ids),
        "expected_episode_ids": list(range(expected_episodes_per_task)),
        "continued_bc_training_task_ids": list(trained_task_ids),
        "retention_only_task_ids": list(other_task_ids),
        "expected_episodes_per_task": expected_episodes_per_task,
        "baseline": {
            "label": baseline.label,
            "source_json": baseline.source,
            "source_log": baseline.outcome_source,
            "ckpt_path": baseline.ckpt_path,
            "metadata": baseline.metadata,
        },
        "candidate": {
            "label": candidate.label,
            "source_json": candidate.source,
            "ckpt_path": candidate.ckpt_path,
            "metadata": candidate.metadata,
        },
        "tasks": tasks,
        "strata": {
            "all_tasks": combined,
            "continued_bc_training_tasks": trained,
            "retention_only_tasks": other,
        },
        "paired_vs_baseline": {
            "tasks": per_task_paired,
            "combined": combined["paired"],
        },
        "retention_gate": {
            "name": "Full-suite aggregate retention",
            "requirement": f">= {gate_min_successes}/{expected_total} successes",
            "minimum_successes": gate_min_successes,
            "denominator": expected_total,
            "observed_successes": observed,
            "margin_successes": observed - gate_min_successes,
            "passed": passed,
            "verdict": "PASS" if passed else "FAIL",
        },
        "interpretation": (
            f"Tasks {', '.join(str(task_id) for task_id in trained_task_ids)} supplied the continued-BC "
            f"cache; tasks {', '.join(str(task_id) for task_id in other_task_ids)} measure retention "
            "outside that cache. Candidate evaluation uses the normal compound task instruction with "
            "phase_source=none."
        ),
    }


def summary_to_markdown(summary: Mapping[str, Any]) -> str:
    gate = summary["retention_gate"]
    lines = [
        "# LIBERO-Long full-suite continued-BC retention",
        "",
        (
            f"**Retention gate: {gate['verdict']} — {gate['observed_successes']}/{gate['denominator']} "
            f"successes; required {gate['requirement']}.**"
        ),
        "",
        summary["interpretation"],
        "",
        "All outcome changes use exact task-local episode pairing against the H12 baseline log.",
        "",
        "| Task | Scope | Baseline | Continued BC | Delta | Fixed | Regressed | Net |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    trained_ids = set(int(task_id) for task_id in summary["continued_bc_training_task_ids"])
    for task_id in summary["task_ids"]:
        task = summary["tasks"][str(task_id)]
        paired = task["paired"]
        scope = "BC-cache task" if task_id in trained_ids else "Retention-only"
        lines.append(
            f"| Task {task_id} | {scope} | {task['baseline_successes']}/{task['episodes']} "
            f"({100 * task['baseline_success_rate']:.1f}%) | "
            f"{task['candidate_successes']}/{task['episodes']} "
            f"({100 * task['candidate_success_rate']:.1f}%) | "
            f"{task['delta_percentage_points']:+.1f} pp | {paired['fixed_count']} | "
            f"{paired['regressed_count']} | {paired['net']:+d} |"
        )

    lines.extend(
        [
            "",
            "## Aggregate strata",
            "",
            "| Stratum | Tasks | Baseline | Continued BC | Delta | Fixed | Regressed | Net |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for key, label in (
        ("all_tasks", "All tasks"),
        ("continued_bc_training_tasks", "BC-cache tasks"),
        ("retention_only_tasks", "Retention-only tasks"),
    ):
        stratum = summary["strata"][key]
        paired = stratum["paired"]
        tasks = ", ".join(str(task_id) for task_id in stratum["task_ids"])
        lines.append(
            f"| {label} | {tasks} | {stratum['baseline_successes']}/{stratum['episodes']} "
            f"({100 * stratum['baseline_success_rate']:.1f}%) | "
            f"{stratum['candidate_successes']}/{stratum['episodes']} "
            f"({100 * stratum['candidate_success_rate']:.1f}%) | "
            f"{stratum['delta_percentage_points']:+.1f} pp | {paired['fixed_count']} | "
            f"{paired['regressed_count']} | {paired['net']:+d} |"
        )
    lines.extend(
        [
            "",
            "## Provenance",
            "",
            f"- Baseline JSON: `{summary['baseline']['source_json']}`",
            f"- Baseline outcome log: `{summary['baseline']['source_log']}`",
            f"- Baseline checkpoint: `{summary['baseline']['ckpt_path']}`",
            f"- Candidate JSON: `{summary['candidate']['source_json']}`",
            f"- Candidate checkpoint: `{summary['candidate']['ckpt_path']}`",
            "- Candidate protocol: task instruction, horizon 12, phase source none.",
            "",
        ]
    )
    return "\n".join(lines)


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.titleweight": "bold",
            "axes.labelcolor": COLORS["text"],
            "axes.edgecolor": "#D2D6DC",
            "xtick.color": "#4D5158",
            "ytick.color": "#4D5158",
            "legend.frameon": False,
        }
    )


def _grid(ax, axis: str) -> None:
    ax.grid(axis=axis, color=COLORS["grid"], linewidth=1)
    ax.set_axisbelow(True)


def _shade_trained_tasks(ax, task_ids: Sequence[int], trained_ids: set[int]) -> None:
    for index, task_id in enumerate(task_ids):
        if task_id in trained_ids:
            ax.axvspan(index - 0.49, index + 0.49, color=COLORS["trained_span"], alpha=0.55, zorder=0)


def _task_tick_labels(task_ids: Sequence[int], trained_ids: set[int]) -> list[str]:
    return [f"Task {task_id}{'*' if task_id in trained_ids else ''}" for task_id in task_ids]


def _annotate_count(ax, bar, successes: int, episodes: int, *, fontsize: float = 7.4) -> None:
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 1.1,
        f"{successes}/{episodes}",
        ha="center",
        va="bottom",
        fontsize=fontsize,
        fontweight="bold",
    )


def _plot_task_rates(ax, summary: Mapping[str, Any]) -> None:
    task_ids = [int(task_id) for task_id in summary["task_ids"]]
    trained_ids = set(int(task_id) for task_id in summary["continued_bc_training_task_ids"])
    x = np.arange(len(task_ids), dtype=float)
    width = 0.34
    _shade_trained_tasks(ax, task_ids, trained_ids)
    for offset, key, label, color in (
        (-width / 2, "baseline", "Exact H12 baseline", COLORS["baseline"]),
        (width / 2, "candidate", "Continued BC", COLORS["candidate"]),
    ):
        rates = []
        for task_id in task_ids:
            task = summary["tasks"][str(task_id)]
            rates.append(100 * task[f"{key}_success_rate"])
        bars = ax.bar(x + offset, rates, width=width, color=color, label=label, zorder=3)
        for bar, task_id in zip(bars, task_ids):
            task = summary["tasks"][str(task_id)]
            _annotate_count(ax, bar, int(task[f"{key}_successes"]), int(task["episodes"]))
    ax.set_xticks(x, _task_tick_labels(task_ids, trained_ids))
    ax.set_ylim(0, 108)
    ax.set_ylabel("Success rate (%)")
    ax.set_title("A. Full 50-episode success by task", loc="left", fontsize=14)
    _grid(ax, "y")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.24), ncol=2, fontsize=8.5)


def _plot_task_deltas(ax, summary: Mapping[str, Any]) -> None:
    task_ids = [int(task_id) for task_id in summary["task_ids"]]
    trained_ids = set(int(task_id) for task_id in summary["continued_bc_training_task_ids"])
    x = np.arange(len(task_ids), dtype=float)
    deltas = np.asarray(
        [summary["tasks"][str(task_id)]["delta_percentage_points"] for task_id in task_ids],
        dtype=float,
    )
    colors = [
        COLORS["positive"] if value > 0 else COLORS["negative"] if value < 0 else COLORS["neutral"]
        for value in deltas
    ]
    _shade_trained_tasks(ax, task_ids, trained_ids)
    bars = ax.bar(x, deltas, width=0.62, color=colors, zorder=3)
    bound = max(5.0, float(np.max(np.abs(deltas)) + 4.0))
    for bar, value in zip(bars, deltas):
        offset = 0.55 if value >= 0 else -0.55
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + offset,
            f"{value:+.1f}",
            ha="center",
            va="bottom" if value >= 0 else "top",
            color=COLORS["positive"] if value >= 0 else COLORS["negative"],
            fontsize=8.3,
            fontweight="bold",
        )
    ax.axhline(0, color="#5B606A", linewidth=1)
    ax.set_ylim(-bound, bound)
    ax.set_xticks(x, _task_tick_labels(task_ids, trained_ids))
    ax.set_ylabel("Change vs baseline (percentage points)")
    ax.set_title("B. Per-task retention delta", loc="left", fontsize=14)
    _grid(ax, "y")


def _plot_paired_flips(ax, summary: Mapping[str, Any]) -> None:
    task_ids = [int(task_id) for task_id in summary["task_ids"]]
    trained_ids = set(int(task_id) for task_id in summary["continued_bc_training_task_ids"])
    y = np.arange(len(task_ids), dtype=float)
    paired = [summary["tasks"][str(task_id)]["paired"] for task_id in task_ids]
    fixes = np.asarray([row["fixed_count"] for row in paired], dtype=float)
    regressions = -np.asarray([row["regressed_count"] for row in paired], dtype=float)
    for index, task_id in enumerate(task_ids):
        if task_id in trained_ids:
            ax.axhspan(index - 0.45, index + 0.45, color=COLORS["trained_span"], alpha=0.55, zorder=0)
    ax.barh(y, fixes, color=COLORS["fixed"], height=0.58, label="Baseline failures fixed", zorder=3)
    ax.barh(
        y,
        regressions,
        color=COLORS["regressed"],
        height=0.58,
        label="Baseline successes regressed",
        zorder=3,
    )
    for index, (fixed, regressed) in enumerate(zip(fixes, -regressions)):
        if fixed:
            ax.text(fixed + 0.15, index, f"+{int(fixed)}", va="center", color=COLORS["fixed"], fontweight="bold")
        if regressed:
            ax.text(
                -regressed - 0.15,
                index,
                f"−{int(regressed)}",
                ha="right",
                va="center",
                color=COLORS["regressed"],
                fontweight="bold",
            )
    bound = max(3.0, float(max(np.max(fixes), np.max(-regressions)) + 2.0))
    ax.set_xlim(-bound, bound)
    ax.axvline(0, color="#5B606A", linewidth=1)
    ax.set_yticks(y, _task_tick_labels(task_ids, trained_ids))
    ax.invert_yaxis()
    ax.set_xlabel("Paired episode changes")
    ax.set_title("C. Exact paired flips vs H12 baseline", loc="left", fontsize=14)
    _grid(ax, "x")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=8.5)


def _plot_aggregate_gate(ax, summary: Mapping[str, Any]) -> None:
    strata = summary["strata"]
    keys = ("all_tasks", "continued_bc_training_tasks", "retention_only_tasks")
    labels = tuple(
        f"{label}\nn={strata[key]['episodes']}"
        for key, label in zip(
            keys,
            ("All tasks", "BC-cache tasks*", "Retention-only"),
        )
    )
    x = np.arange(len(keys), dtype=float)
    width = 0.34
    for offset, arm, label, color in (
        (-width / 2, "baseline", "Exact H12 baseline", COLORS["baseline"]),
        (width / 2, "candidate", "Continued BC", COLORS["candidate"]),
    ):
        rates = [100 * strata[key][f"{arm}_success_rate"] for key in keys]
        bars = ax.bar(x + offset, rates, width=width, color=color, label=label, zorder=3)
        for bar, key in zip(bars, keys):
            stratum = strata[key]
            _annotate_count(
                ax,
                bar,
                int(stratum[f"{arm}_successes"]),
                int(stratum["episodes"]),
                fontsize=8.2,
            )

    gate = summary["retention_gate"]
    gate_rate = 100 * int(gate["minimum_successes"]) / int(gate["denominator"])
    ax.hlines(
        gate_rate,
        x[0] - 0.45,
        x[0] + 0.45,
        colors=COLORS["gate"],
        linestyles="--",
        linewidth=2,
        zorder=4,
        label=f"Retention gate ({gate['minimum_successes']}/{gate['denominator']})",
    )
    verdict_color = COLORS["fixed"] if gate["passed"] else COLORS["regressed"]
    ax.text(
        0.02,
        0.08,
        (
            f"{gate['verdict']}: {gate['observed_successes']}/{gate['denominator']}  "
            f"(margin {int(gate['margin_successes']):+d})"
        ),
        transform=ax.transAxes,
        color=verdict_color,
        fontsize=12,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": verdict_color},
    )
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Success rate (%)")
    ax.set_title("D. Aggregate retention gate and task strata", loc="left", fontsize=14)
    _grid(ax, "y")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.25), ncol=2, fontsize=8.3)


def render_retention_figure(
    output: Path,
    summary: Mapping[str, Any],
    *,
    title: str = "TurboVLA LIBERO-Long: full-suite continued-BC retention",
) -> tuple[Path, Path]:
    _configure_style()
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 11.0), facecolor="white")
    _plot_task_rates(axes[0, 0], summary)
    _plot_task_deltas(axes[0, 1], summary)
    _plot_paired_flips(axes[1, 0], summary)
    _plot_aggregate_gate(axes[1, 1], summary)

    fig.suptitle(title, fontsize=20, fontweight="bold", y=0.985)
    task_count = len(summary["task_ids"])
    episodes_per_task = int(summary["expected_episodes_per_task"])
    fig.text(
        0.5,
        0.955,
        (
            f"Exact matched H12 evaluation · {task_count} tasks × {episodes_per_task} episodes · "
            "normal compound task instruction · no phase switching"
        ),
        ha="center",
        fontsize=11.2,
        color="#555B65",
    )
    fig.legend(
        handles=[Patch(facecolor=COLORS["trained_span"], edgecolor="#D9C36A", label="* Continued-BC cache task")],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.035),
        frameon=False,
        fontsize=9.5,
    )
    fig.text(
        0.5,
        0.012,
        summary["interpretation"],
        ha="center",
        fontsize=9.6,
        color=COLORS["muted"],
    )
    fig.subplots_adjust(left=0.075, right=0.98, top=0.91, bottom=0.115, hspace=0.37, wspace=0.28)

    output = Path(output)
    png_path = output.with_suffix(".png")
    svg_path = output.with_suffix(".svg")
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=180, bbox_inches="tight", facecolor="white")
    fig.savefig(svg_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return png_path, svg_path


def write_retention_outputs(
    output: Path,
    summary: Mapping[str, Any],
    *,
    title: str = "TurboVLA LIBERO-Long: full-suite continued-BC retention",
) -> tuple[Path, Path, Path, Path]:
    png_path, svg_path = render_retention_figure(output, summary, title=title)
    report_json = png_path.with_suffix(".report.json")
    report_markdown = png_path.with_suffix(".report.md")
    report_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    report_markdown.write_text(summary_to_markdown(summary), encoding="utf-8")
    return png_path, svg_path, report_json, report_markdown


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    baseline = load_baseline_run(Path(args.baseline_log), Path(args.baseline_json))
    candidate = load_candidate_run(Path(args.candidate_json))
    summary = build_retention_summary(
        baseline,
        candidate,
        trained_task_ids=_parse_task_ids(args.trained_task_ids),
        gate_min_successes=args.gate_min_successes,
    )
    paths = write_retention_outputs(Path(args.output), summary, title=args.title)
    for path in paths:
        print(f"Saved retention report: {path}")


if __name__ == "__main__":
    main()
