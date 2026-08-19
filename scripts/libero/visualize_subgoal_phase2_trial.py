#!/usr/bin/env python3
"""Report full contextual and same-checkpoint causal subgoal phase-scope trials."""

from __future__ import annotations

import argparse
import json
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


BASELINE_PATTERN = re.compile(r"task=(\d+) episode=(\d+) success=(True|False)")
CAUSAL_SCOPES = ("none", "phase2_only", "all")
CAUSAL_SCOPE_LABELS = {
    "none": "Scope: none",
    "phase2_only": "Scope: phase 2 only",
    "all": "Scope: all phases",
}
COLORS = {
    "baseline": "#4C78A8",
    "context": "#8D99AE",
    "none": "#6C757D",
    "phase2_only": "#2A9D8F",
    "all": "#E07A5F",
    "fixed": "#2E9D64",
    "regressed": "#D64F4F",
    "grid": "#E9EBEF",
    "text": "#30343B",
    "muted": "#666B73",
}
CAUSAL_INVARIANT_FIELDS = (
    "script",
    "task_suite_name",
    "requested_task_ids",
    "requested_episode_ids",
    "num_trials_per_task",
    "num_open_loop_steps",
    "instruction_mode",
    "phase_source",
    "completion_threshold",
    "completion_confirmations",
    "phase_predicate_telemetry",
    "predicate_telemetry_used_for_control",
    "subgoal_task_specs",
    "seed",
    "precision",
    "dinov3_output_hidden_states",
)


@dataclass(frozen=True)
class EvaluationRun:
    label: str
    role: str
    scope: str | None
    ckpt_path: str
    phase_source: str
    active_subgoal_scope: str | None
    predicate_telemetry_used_for_control: bool
    outcomes: dict[int, dict[int, bool]]
    metadata: dict[str, Any]
    source: str


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-log", required=True)
    parser.add_argument("--context-control-json", required=True)
    parser.add_argument("--scope-none-json")
    parser.add_argument("--scope-phase2-only-json")
    parser.add_argument("--scope-all-json")
    parser.add_argument(
        "--output",
        default="outputs/evaluation/subgoal_phase2_trial/phase2_trial_summary.png",
        help="Output stem or PNG path; PNG, SVG, JSON, and Markdown are written.",
    )
    parser.add_argument(
        "--title",
        default="Full H12 evaluation: contextual endpoint and causal phase-scope trial",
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


def baseline_outcomes_from_text(text: str) -> dict[int, dict[int, bool]]:
    outcomes: dict[int, dict[int, bool]] = {}
    for task_text, episode_text, success_text in BASELINE_PATTERN.findall(text):
        task_id = int(task_text)
        episode_id = int(episode_text)
        task_outcomes = outcomes.setdefault(task_id, {})
        if episode_id in task_outcomes:
            raise ValueError(f"baseline contains duplicate task={task_id} episode={episode_id}")
        task_outcomes[episode_id] = success_text == "True"
    if not outcomes:
        raise ValueError("baseline log contains no task/episode outcomes")
    return outcomes


def evaluation_run_from_payload(
    payload: Mapping[str, Any],
    *,
    label: str,
    role: str,
    scope: str | None = None,
    source: str = "<memory>",
) -> EvaluationRun:
    if role not in {"context", "causal"}:
        raise ValueError(f"unknown run role {role!r}")
    if role == "causal" and scope not in CAUSAL_SCOPES:
        raise ValueError(f"causal scope must be one of {CAUSAL_SCOPES}")
    if role == "context" and scope is not None:
        raise ValueError("contextual endpoint cannot have a causal scope")

    phase_source = str(payload.get("phase_source", ""))
    active_scope = payload.get("active_subgoal_scope")
    if active_scope is not None:
        active_scope = str(active_scope)
    predicate_control = payload.get("predicate_telemetry_used_for_control")
    if not isinstance(predicate_control, bool):
        raise ValueError(f"{source} lacks a boolean predicate_telemetry_used_for_control")
    if role == "causal":
        if phase_source != "oracle":
            raise ValueError(f"causal scope {scope} must use phase_source='oracle'")
        if active_scope != scope:
            raise ValueError(
                f"causal scope binding {scope!r} does not match active_subgoal_scope={active_scope!r}"
            )
        if payload.get("phase_predicate_telemetry") is not True or predicate_control is not True:
            raise ValueError("causal phase-scope arms must use the identical oracle latch and telemetry")
        if payload.get("instruction_mode") != "task":
            raise ValueError("causal phase-scope arms must use instruction_mode='task'")

    raw_tasks = _sequence(payload.get("tasks"), f"{source}.tasks")
    outcomes: dict[int, dict[int, bool]] = {}
    for task_index, raw_task in enumerate(raw_tasks):
        task = _mapping(raw_task, f"{source}.tasks[{task_index}]")
        task_id = int(task["task_id"])
        if task_id in outcomes:
            raise ValueError(f"{source} contains duplicate task {task_id}")
        rows = _sequence(task.get("episode_results"), f"{source}.task[{task_id}].episode_results")
        task_outcomes: dict[int, bool] = {}
        for row_index, raw_row in enumerate(rows):
            row = _mapping(raw_row, f"{source}.task[{task_id}].episode_results[{row_index}]")
            episode_id = int(row["episode_idx"])
            if episode_id in task_outcomes:
                raise ValueError(f"{source} task {task_id} contains duplicate episode {episode_id}")
            task_outcomes[episode_id] = bool(row["success"])
            if role == "causal":
                replans = _sequence(
                    row.get("replans"),
                    f"{source}.task[{task_id}].episode[{episode_id}].replans",
                )
                if not replans:
                    raise ValueError(
                        f"{source} task {task_id} episode {episode_id} has no replan provenance"
                    )
                for replan_index, raw_replan in enumerate(replans):
                    replan = _mapping(
                        raw_replan,
                        f"{source}.task[{task_id}].episode[{episode_id}].replans[{replan_index}]",
                    )
                    if replan.get("phase_source") != "oracle":
                        raise ValueError("causal replan does not use the oracle phase source")
                    if replan.get("active_subgoal_scope") != scope:
                        raise ValueError("causal replan active_subgoal_scope disagrees with the root config")
                    if replan.get("predicate_telemetry_used_for_control") is not True:
                        raise ValueError("causal replan does not use oracle predicate telemetry for control")
                    phase = int(replan["phase"])
                    expected_conditioning = (
                        scope == "all" or (scope == "phase2_only" and phase == 1)
                    )
                    if replan.get("apply_subgoal_conditioning") is not expected_conditioning:
                        raise ValueError(
                            f"causal scope {scope!r} has inconsistent apply_subgoal_conditioning "
                            f"at task={task_id} episode={episode_id} replan={replan_index}"
                        )
        if not task_outcomes:
            raise ValueError(f"{source} task {task_id} has no episode outcomes")
        if "episodes" in task and int(task["episodes"]) != len(task_outcomes):
            raise ValueError(f"{source} task {task_id} episode total is inconsistent")
        if "successes" in task and int(task["successes"]) != sum(task_outcomes.values()):
            raise ValueError(f"{source} task {task_id} success total is inconsistent")
        outcomes[task_id] = task_outcomes
    total_episodes = sum(len(task_outcomes) for task_outcomes in outcomes.values())
    total_successes = sum(sum(task_outcomes.values()) for task_outcomes in outcomes.values())
    if "total_episodes" in payload and int(payload["total_episodes"]) != total_episodes:
        raise ValueError(f"{source} root total_episodes is inconsistent")
    if "total_successes" in payload and int(payload["total_successes"]) != total_successes:
        raise ValueError(f"{source} root total_successes is inconsistent")

    ckpt_path = str(payload.get("ckpt_path", ""))
    if not ckpt_path:
        raise ValueError(f"{source} lacks ckpt_path")
    metadata = {field: payload.get(field) for field in CAUSAL_INVARIANT_FIELDS}
    return EvaluationRun(
        label=label,
        role=role,
        scope=scope,
        ckpt_path=ckpt_path,
        phase_source=phase_source,
        active_subgoal_scope=active_scope,
        predicate_telemetry_used_for_control=predicate_control,
        outcomes=outcomes,
        metadata=metadata,
        source=source,
    )


def load_evaluation_run(
    path: Path,
    *,
    label: str,
    role: str,
    scope: str | None = None,
) -> EvaluationRun:
    return evaluation_run_from_payload(
        _read_json(path),
        label=label,
        role=role,
        scope=scope,
        source=str(path),
    )


def paired_outcome_summary(
    reference: Mapping[int, bool],
    candidate: Mapping[int, bool],
    episode_ids: Sequence[int],
) -> dict[str, Any]:
    ids = tuple(int(episode_id) for episode_id in episode_ids)
    if any(episode_id not in reference for episode_id in ids):
        raise ValueError("paired comparison is missing reference episode IDs")
    if any(episode_id not in candidate for episode_id in ids):
        raise ValueError("paired comparison is missing candidate episode IDs")
    fixed = [episode_id for episode_id in ids if not reference[episode_id] and candidate[episode_id]]
    regressed = [episode_id for episode_id in ids if reference[episode_id] and not candidate[episode_id]]
    stable_success = [episode_id for episode_id in ids if reference[episode_id] and candidate[episode_id]]
    stable_failure = [episode_id for episode_id in ids if not reference[episode_id] and not candidate[episode_id]]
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


def _validate_full_coverage(
    run: EvaluationRun,
    baseline: Mapping[int, Mapping[int, bool]],
    task_ids: Sequence[int],
    expected_episodes_per_task: int,
) -> None:
    expected_tasks = set(task_ids)
    if set(run.outcomes) != expected_tasks:
        raise ValueError(
            f"{run.label} tasks {sorted(run.outcomes)} do not match required tasks {sorted(expected_tasks)}"
        )
    for task_id in task_ids:
        if task_id not in baseline:
            raise ValueError(f"baseline lacks task {task_id}")
        baseline_ids = set(baseline[task_id])
        run_ids = set(run.outcomes[task_id])
        if len(run_ids) != expected_episodes_per_task:
            raise ValueError(
                f"{run.label} task {task_id} has {len(run_ids)} episodes; "
                f"expected {expected_episodes_per_task}"
            )
        if len(baseline_ids) != expected_episodes_per_task:
            raise ValueError(
                f"baseline task {task_id} has {len(baseline_ids)} episodes; "
                f"expected {expected_episodes_per_task}"
            )
        if run_ids != baseline_ids:
            missing = sorted(baseline_ids - run_ids)
            extra = sorted(run_ids - baseline_ids)
            raise ValueError(
                f"{run.label} task {task_id} is not exactly paired: missing={missing}, extra={extra}"
            )


def validate_causal_trial(runs: Mapping[str, EvaluationRun]) -> None:
    if set(runs) != set(CAUSAL_SCOPES):
        raise ValueError(f"causal trial requires exactly scopes {CAUSAL_SCOPES}")
    reference = runs["none"]
    reference_checkpoint = os.path.abspath(os.path.normpath(reference.ckpt_path))
    for scope in CAUSAL_SCOPES:
        run = runs[scope]
        if run.role != "causal" or run.scope != scope:
            raise ValueError(f"run bound to {scope!r} has inconsistent role/scope metadata")
        checkpoint = os.path.abspath(os.path.normpath(run.ckpt_path))
        if checkpoint != reference_checkpoint:
            raise ValueError("causal trial arms do not use the same checkpoint")
        for field in CAUSAL_INVARIANT_FIELDS:
            if run.metadata[field] != reference.metadata[field]:
                raise ValueError(
                    f"causal trial differs outside active_subgoal_scope: field {field!r} "
                    f"is inconsistent between none and {scope}"
                )
        if run.outcomes.keys() != reference.outcomes.keys():
            raise ValueError("causal trial task sets differ")
        for task_id in reference.outcomes:
            if set(run.outcomes[task_id]) != set(reference.outcomes[task_id]):
                raise ValueError(f"causal trial episode IDs differ for task {task_id}")


def _baseline_arm_summary(
    baseline: Mapping[int, Mapping[int, bool]],
    task_ids: Sequence[int],
) -> dict[str, Any]:
    tasks: dict[str, Any] = {}
    total_episodes = 0
    total_successes = 0
    for task_id in task_ids:
        episodes = len(baseline[task_id])
        successes = sum(baseline[task_id].values())
        tasks[str(task_id)] = {
            "episodes": episodes,
            "successes": successes,
            "success_rate": successes / episodes,
        }
        total_episodes += episodes
        total_successes += successes
    return {
        "label": "Exact H12 baseline",
        "tasks": tasks,
        "combined": {
            "episodes": total_episodes,
            "successes": total_successes,
            "success_rate": total_successes / total_episodes,
        },
    }


def _merge_task_comparisons(per_task: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    merged_ids = {key: [] for key in ("fixed", "regressed", "stable_success", "stable_failure")}
    matched = 0
    for task_text, comparison in per_task.items():
        task_id = int(task_text)
        matched += int(comparison["matched_episodes"])
        for key in merged_ids:
            merged_ids[key].extend([[task_id, episode_id] for episode_id in comparison[key]])
    return {
        **merged_ids,
        "fixed_count": len(merged_ids["fixed"]),
        "regressed_count": len(merged_ids["regressed"]),
        "stable_success_count": len(merged_ids["stable_success"]),
        "stable_failure_count": len(merged_ids["stable_failure"]),
        "net": len(merged_ids["fixed"]) - len(merged_ids["regressed"]),
        "matched_episodes": matched,
    }


def _run_summary(
    run: EvaluationRun,
    baseline: Mapping[int, Mapping[int, bool]],
    task_ids: Sequence[int],
) -> dict[str, Any]:
    tasks: dict[str, Any] = {}
    comparisons: dict[str, Any] = {}
    total_episodes = 0
    total_successes = 0
    for task_id in task_ids:
        ids = tuple(sorted(run.outcomes[task_id]))
        successes = sum(run.outcomes[task_id].values())
        tasks[str(task_id)] = {
            "episodes": len(ids),
            "successes": successes,
            "success_rate": successes / len(ids),
        }
        comparisons[str(task_id)] = paired_outcome_summary(
            baseline[task_id], run.outcomes[task_id], ids
        )
        total_episodes += len(ids)
        total_successes += successes
    return {
        "label": run.label,
        "source": run.source,
        "ckpt_path": run.ckpt_path,
        "phase_source": run.phase_source,
        "active_subgoal_scope": run.active_subgoal_scope,
        "predicate_telemetry_used_for_control": run.predicate_telemetry_used_for_control,
        "tasks": tasks,
        "combined": {
            "episodes": total_episodes,
            "successes": total_successes,
            "success_rate": total_successes / total_episodes,
        },
        "vs_exact_h12_baseline": {
            "tasks": comparisons,
            "combined": _merge_task_comparisons(comparisons),
        },
    }


def _direct_comparison_summary(
    reference: EvaluationRun,
    candidate: EvaluationRun,
    task_ids: Sequence[int],
) -> dict[str, Any]:
    per_task: dict[str, Any] = {}
    for task_id in task_ids:
        ids = tuple(sorted(reference.outcomes[task_id]))
        per_task[str(task_id)] = paired_outcome_summary(
            reference.outcomes[task_id], candidate.outcomes[task_id], ids
        )
    return {
        "reference": reference.scope,
        "candidate": candidate.scope,
        "tasks": per_task,
        "combined": _merge_task_comparisons(per_task),
    }


def _gate_criterion(
    name: str,
    observed: Any,
    requirement: str,
    passed: bool,
) -> dict[str, Any]:
    return {
        "name": name,
        "observed": observed,
        "requirement": requirement,
        "passed": bool(passed),
    }


def evaluate_predeclared_gates(
    causal: Mapping[str, Any],
    baseline_summary: Mapping[str, Any],
    task_ids: Sequence[int],
) -> dict[str, Any]:
    """Evaluate the fixed primary gate and two predeclared secondary claims."""

    if causal.get("status") != "complete":
        raise ValueError("predeclared gates require a complete three-arm causal trial")
    phase2_vs_none = causal["direct_vs_none"]["phase2_only"]
    primary_combined = phase2_vs_none["combined"]
    primary_task_nets = {
        str(task_id): int(phase2_vs_none["tasks"][str(task_id)]["net"])
        for task_id in task_ids
    }
    primary_criteria = [
        _gate_criterion(
            "Phase2-only wins over scope none",
            int(primary_combined["fixed_count"]),
            ">= 4 B-only wins",
            int(primary_combined["fixed_count"]) >= 4,
        ),
        _gate_criterion(
            "Phase2-only losses to scope none",
            int(primary_combined["regressed_count"]),
            "<= 1 A-only loss",
            int(primary_combined["regressed_count"]) <= 1,
        ),
        _gate_criterion(
            "Combined paired net versus scope none",
            int(primary_combined["net"]),
            ">= +3",
            int(primary_combined["net"]) >= 3,
        ),
        _gate_criterion(
            "Per-task paired nets versus scope none",
            primary_task_nets,
            "every task >= 0",
            all(value >= 0 for value in primary_task_nets.values()),
        ),
    ]

    phase2_vs_baseline = causal["arms"]["phase2_only"]["vs_exact_h12_baseline"]["combined"]
    baseline_combined = baseline_summary["combined"]
    known_failures = int(baseline_combined["episodes"] - baseline_combined["successes"])
    baseline_successes = int(baseline_combined["successes"])
    baseline_criteria = [
        _gate_criterion(
            "Original-baseline failures fixed",
            {
                "count": int(phase2_vs_baseline["fixed_count"]),
                "denominator": known_failures,
            },
            f">= 4/{known_failures}",
            int(phase2_vs_baseline["fixed_count"]) >= 4,
        ),
        _gate_criterion(
            "Original-baseline successes regressed",
            {
                "count": int(phase2_vs_baseline["regressed_count"]),
                "denominator": baseline_successes,
            },
            f"<= 2/{baseline_successes}",
            int(phase2_vs_baseline["regressed_count"]) <= 2,
        ),
    ]

    phase2_vs_all = causal["direct_phase2_only_vs_all"]
    harmful_combined = phase2_vs_all["combined"]
    harmful_task_nets = {
        str(task_id): int(phase2_vs_all["tasks"][str(task_id)]["net"])
        for task_id in task_ids
    }
    harmful_criteria = [
        _gate_criterion(
            "Phase2-only paired net versus all phases",
            int(harmful_combined["net"]),
            ">= +2",
            int(harmful_combined["net"]) >= 2,
        ),
        _gate_criterion(
            "Per-task paired nets versus all phases",
            harmful_task_nets,
            "every task >= 0",
            all(value >= 0 for value in harmful_task_nets.values()),
        ),
    ]

    def gate(label: str, criteria: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        passed = all(bool(criterion["passed"]) for criterion in criteria)
        return {
            "label": label,
            "verdict": "PASS" if passed else "FAIL",
            "criteria": list(criteria),
        }

    return {
        "primary_phase2_only_vs_none": gate(
            "Primary: phase2_only must beat scope none safely",
            primary_criteria,
        ),
        "secondary_vs_original_baseline": gate(
            "Secondary: useful and safe versus the original H12 baseline",
            baseline_criteria,
        ),
        "secondary_phase1_harmful": gate(
            "Secondary: phase-1 conditioning is harmful",
            harmful_criteria,
        ),
    }


def build_trial_summary(
    baseline: Mapping[int, Mapping[int, bool]],
    context_control: EvaluationRun,
    causal_runs: Mapping[str, EvaluationRun] | None = None,
    *,
    task_ids: Sequence[int] = (0, 6),
    expected_episodes_per_task: int = 50,
) -> dict[str, Any]:
    task_ids = tuple(int(task_id) for task_id in task_ids)
    _validate_full_coverage(
        context_control,
        baseline,
        task_ids,
        expected_episodes_per_task,
    )
    baseline_summary = _baseline_arm_summary(baseline, task_ids)
    context_summary = _run_summary(context_control, baseline, task_ids)
    causal_runs = dict(causal_runs or {})
    causal: dict[str, Any]
    if causal_runs:
        validate_causal_trial(causal_runs)
        for run in causal_runs.values():
            _validate_full_coverage(run, baseline, task_ids, expected_episodes_per_task)
        causal = {
            "status": "complete",
            "checkpoint": causal_runs["none"].ckpt_path,
            "common_phase_source": "oracle",
            "only_varied_field": "active_subgoal_scope",
            "arms": {
                scope: _run_summary(causal_runs[scope], baseline, task_ids)
                for scope in CAUSAL_SCOPES
            },
            "direct_vs_none": {
                scope: _direct_comparison_summary(
                    causal_runs["none"], causal_runs[scope], task_ids
                )
                for scope in ("phase2_only", "all")
            },
            "direct_phase2_only_vs_all": _direct_comparison_summary(
                causal_runs["all"], causal_runs["phase2_only"], task_ids
            ),
        }
        causal["predeclared_gates"] = evaluate_predeclared_gates(
            causal,
            baseline_summary,
            task_ids,
        )
    else:
        causal = {
            "status": "pending",
            "required_scopes": list(CAUSAL_SCOPES),
            "common_phase_source": "oracle",
            "only_varied_field": "active_subgoal_scope",
        }
    return {
        "schema_version": 1,
        "task_ids": list(task_ids),
        "expected_episodes_per_task": expected_episodes_per_task,
        "pairing": "exact task and episode IDs",
        "contextual_endpoint": {
            "interpretation": "different-checkpoint contextual endpoint; descriptive, not causal",
            "provenance_note": (
                "Legacy artifact has no active_subgoal_scope field; no causal scope is inferred."
                if context_control.active_subgoal_scope is None
                else "Recorded active_subgoal_scope is retained only as contextual provenance."
            ),
            "baseline": baseline_summary,
            "continued_bc": context_summary,
        },
        "causal_same_checkpoint_trial": causal,
    }


def summary_to_markdown(summary: Mapping[str, Any]) -> str:
    task_ids = [int(task_id) for task_id in summary["task_ids"]]
    contextual = summary["contextual_endpoint"]
    baseline = contextual["baseline"]
    control = contextual["continued_bc"]
    lines = [
        "# Full H12 contextual endpoint and causal phase-scope trial",
        "",
        "All comparisons use exact task/episode pairing.",
        "",
        "## Continued-BC contextual endpoint",
        "",
        "This endpoint uses a different checkpoint and is descriptive, not a causal phase-conditioning ablation.",
        contextual["provenance_note"],
        "",
        "| Task | Exact H12 baseline | Continued BC | Fixed | Regressed | Net |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for task_id in task_ids:
        task_text = str(task_id)
        baseline_task = baseline["tasks"][task_text]
        control_task = control["tasks"][task_text]
        paired = control["vs_exact_h12_baseline"]["tasks"][task_text]
        lines.append(
            f"| Task {task_id} | {baseline_task['successes']}/{baseline_task['episodes']} "
            f"({100 * baseline_task['success_rate']:.1f}%) | "
            f"{control_task['successes']}/{control_task['episodes']} "
            f"({100 * control_task['success_rate']:.1f}%) | "
            f"{paired['fixed_count']} | {paired['regressed_count']} | {paired['net']:+d} |"
        )
    base_combined = baseline["combined"]
    control_combined = control["combined"]
    paired_combined = control["vs_exact_h12_baseline"]["combined"]
    lines.append(
        f"| Combined | {base_combined['successes']}/{base_combined['episodes']} "
        f"({100 * base_combined['success_rate']:.1f}%) | "
        f"{control_combined['successes']}/{control_combined['episodes']} "
        f"({100 * control_combined['success_rate']:.1f}%) | "
        f"{paired_combined['fixed_count']} | {paired_combined['regressed_count']} | "
        f"{paired_combined['net']:+d} |"
    )

    causal = summary["causal_same_checkpoint_trial"]
    lines.extend(["", "## Same-checkpoint causal phase-scope trial", ""])
    if causal["status"] != "complete":
        lines.append(
            "Pending all three oracle-latched runs: `active_subgoal_scope=none`, "
            "`phase2_only`, and `all`."
        )
    else:
        lines.extend(
            [
                f"Checkpoint held fixed: `{causal['checkpoint']}`.",
                "Oracle phase latching is identical; only `active_subgoal_scope` changes.",
                "",
                "| Task | Scope none | Phase 2 only | All phases |",
                "|---|---:|---:|---:|",
            ]
        )
        arms = causal["arms"]
        for task_id in task_ids:
            task_text = str(task_id)
            cells = []
            for scope in CAUSAL_SCOPES:
                task = arms[scope]["tasks"][task_text]
                cells.append(f"{task['successes']}/{task['episodes']} ({100 * task['success_rate']:.1f}%)")
            lines.append(f"| Task {task_id} | " + " | ".join(cells) + " |")
        cells = []
        for scope in CAUSAL_SCOPES:
            combined = arms[scope]["combined"]
            cells.append(
                f"{combined['successes']}/{combined['episodes']} "
                f"({100 * combined['success_rate']:.1f}%)"
            )
        lines.append("| Combined | " + " | ".join(cells) + " |")
        lines.extend(
            [
                "",
                "### Paired flips versus exact H12 baseline",
                "",
                "| Scope | Task | Fixed | Regressed | Net |",
                "|---|---|---:|---:|---:|",
            ]
        )
        for scope in CAUSAL_SCOPES:
            comparison = arms[scope]["vs_exact_h12_baseline"]
            for task_id in task_ids:
                paired = comparison["tasks"][str(task_id)]
                lines.append(
                    f"| {CAUSAL_SCOPE_LABELS[scope]} | Task {task_id} | "
                    f"{paired['fixed_count']} | {paired['regressed_count']} | {paired['net']:+d} |"
                )
            paired = comparison["combined"]
            lines.append(
                f"| {CAUSAL_SCOPE_LABELS[scope]} | Combined | {paired['fixed_count']} | "
                f"{paired['regressed_count']} | {paired['net']:+d} |"
            )
        lines.extend(
            [
                "",
                "### Direct paired changes versus scope none",
                "",
                "| Candidate | Task | Wins | Losses | Net |",
                "|---|---|---:|---:|---:|",
            ]
        )
        for scope in ("phase2_only", "all"):
            comparison = causal["direct_vs_none"][scope]
            for task_id in task_ids:
                paired = comparison["tasks"][str(task_id)]
                lines.append(
                    f"| {CAUSAL_SCOPE_LABELS[scope]} | Task {task_id} | "
                    f"{paired['fixed_count']} | {paired['regressed_count']} | {paired['net']:+d} |"
                )
            paired = comparison["combined"]
            lines.append(
                f"| {CAUSAL_SCOPE_LABELS[scope]} | Combined | {paired['fixed_count']} | "
                f"{paired['regressed_count']} | {paired['net']:+d} |"
            )
        lines.extend(["", "## Predeclared gate verdicts", ""])
        for gate in causal["predeclared_gates"].values():
            lines.extend(
                [
                    f"### {gate['label']}",
                    "",
                    "| Criterion | Observed | Requirement | Verdict |",
                    "|---|---:|---:|---|",
                ]
            )
            for criterion in gate["criteria"]:
                observed = criterion["observed"]
                if isinstance(observed, Mapping):
                    if set(observed) == {"count", "denominator"}:
                        observed_text = f"{observed['count']}/{observed['denominator']}"
                    else:
                        observed_text = ", ".join(
                            f"Task {task_id}: {int(value):+d}"
                            for task_id, value in observed.items()
                        )
                elif isinstance(observed, int):
                    observed_text = f"{observed:+d}" if "net" in criterion["name"].lower() else str(observed)
                else:
                    observed_text = str(observed)
                lines.append(
                    f"| {criterion['name']} | {observed_text} | {criterion['requirement']} | "
                    f"{'Pass' if criterion['passed'] else '**Fail**'} |"
                )
            lines.extend(["", f"**Verdict: {gate['verdict']}.**", ""])
    lines.extend(
        [
            "",
            "Oracle latching is privileged diagnostic control, not deployable tracker evidence.",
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


def _annotate_rate(ax, bar, successes: int, episodes: int) -> None:
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 1.5,
        f"{successes}/{episodes}",
        ha="center",
        va="bottom",
        fontsize=8.8,
        fontweight="bold",
    )


def _plot_context_rates(ax, summary: Mapping[str, Any], task_ids: Sequence[int]) -> None:
    contextual = summary["contextual_endpoint"]
    x = np.arange(len(task_ids), dtype=float)
    width = 0.32
    for offset, key, label, color in (
        (-width / 2, "baseline", "Exact H12 baseline", COLORS["baseline"]),
        (width / 2, "continued_bc", "Continued BC (context)", COLORS["context"]),
    ):
        rates = [100 * contextual[key]["tasks"][str(task_id)]["success_rate"] for task_id in task_ids]
        bars = ax.bar(x + offset, rates, width=width, color=color, label=label, zorder=3)
        for bar, task_id in zip(bars, task_ids):
            task = contextual[key]["tasks"][str(task_id)]
            _annotate_rate(ax, bar, task["successes"], task["episodes"])
    ax.set_xticks(x, [f"Task {task_id}\nfull n=50" for task_id in task_ids])
    ax.set_ylim(0, 108)
    ax.set_ylabel("Success rate (%)")
    ax.set_title("A. Contextual full-task success", loc="left", fontsize=14)
    _grid(ax, "y")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.24), ncol=2, fontsize=8.7)


def _plot_diverging_rows(
    ax,
    rows: Sequence[tuple[str, Mapping[str, Any]]],
    *,
    title: str,
    positive_label: str,
    negative_label: str,
) -> None:
    y = np.arange(len(rows), dtype=float)
    positives = np.asarray([row[1]["fixed_count"] for row in rows], dtype=float)
    negatives = -np.asarray([row[1]["regressed_count"] for row in rows], dtype=float)
    ax.barh(y, positives, color=COLORS["fixed"], height=0.58, label=positive_label, zorder=3)
    ax.barh(y, negatives, color=COLORS["regressed"], height=0.58, label=negative_label, zorder=3)
    for index, (positive, negative) in enumerate(zip(positives, -negatives)):
        if positive:
            ax.text(positive + 0.15, index, f"+{int(positive)}", va="center", color=COLORS["fixed"], fontweight="bold")
        if negative:
            ax.text(-negative - 0.15, index, f"−{int(negative)}", ha="right", va="center", color=COLORS["regressed"], fontweight="bold")
    bound = max(3.0, float(max(np.max(positives), np.max(-negatives)) + 2.0))
    ax.set_xlim(-bound, bound)
    ax.axvline(0, color="#5B606A", linewidth=1)
    ax.set_yticks(y, [row[0] for row in rows])
    ax.invert_yaxis()
    ax.set_xlabel("Paired episode changes")
    ax.set_title(title, loc="left", fontsize=14)
    _grid(ax, "x")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.25), ncol=2, fontsize=8.5)


def _plot_pending(ax, title: str) -> None:
    ax.set_title(title, loc="left", fontsize=14)
    ax.text(
        0.5,
        0.57,
        "Awaiting the complete three-arm trial",
        ha="center",
        va="center",
        transform=ax.transAxes,
        fontsize=13,
        fontweight="bold",
        color=COLORS["text"],
    )
    ax.text(
        0.5,
        0.41,
        "Same learned checkpoint + oracle latch\nactive_subgoal_scope = none / phase2_only / all",
        ha="center",
        va="center",
        transform=ax.transAxes,
        fontsize=10,
        color=COLORS["muted"],
    )
    ax.set_axis_off()


def render_trial_figure(
    output: Path,
    summary: Mapping[str, Any],
    *,
    title: str = "Full H12 evaluation: contextual endpoint and causal phase-scope trial",
) -> tuple[Path, Path]:
    task_ids = [int(task_id) for task_id in summary["task_ids"]]
    _configure_style()
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.2), facecolor="white")
    ax_context_rates, ax_context_flips = axes[0]
    ax_causal_rates, ax_causal_flips = axes[1]

    _plot_context_rates(ax_context_rates, summary, task_ids)
    control_comparison = summary["contextual_endpoint"]["continued_bc"]["vs_exact_h12_baseline"]
    context_rows = [
        (f"Task {task_id}  n=50", control_comparison["tasks"][str(task_id)])
        for task_id in task_ids
    ]
    context_rows.append(("Combined  n=100", control_comparison["combined"]))
    _plot_diverging_rows(
        ax_context_flips,
        context_rows,
        title="B. Contextual paired flips vs exact H12",
        positive_label="Baseline failures fixed",
        negative_label="Baseline successes regressed",
    )

    causal = summary["causal_same_checkpoint_trial"]
    if causal["status"] != "complete":
        _plot_pending(ax_causal_rates, "C. Causal same-checkpoint success")
        _plot_pending(ax_causal_flips, "D. Causal paired changes vs scope none")
    else:
        x = np.arange(len(task_ids), dtype=float)
        width = 0.23
        offsets = (-width, 0.0, width)
        for offset, scope in zip(offsets, CAUSAL_SCOPES):
            arm = causal["arms"][scope]
            rates = [100 * arm["tasks"][str(task_id)]["success_rate"] for task_id in task_ids]
            bars = ax_causal_rates.bar(
                x + offset,
                rates,
                width=width,
                color=COLORS[scope],
                label=CAUSAL_SCOPE_LABELS[scope],
                zorder=3,
            )
            for bar, task_id in zip(bars, task_ids):
                task = arm["tasks"][str(task_id)]
                _annotate_rate(ax_causal_rates, bar, task["successes"], task["episodes"])
        ax_causal_rates.set_xticks(x, [f"Task {task_id}\nfull n=50" for task_id in task_ids])
        ax_causal_rates.set_ylim(0, 108)
        ax_causal_rates.set_ylabel("Success rate (%)")
        ax_causal_rates.set_title("C. Causal same-checkpoint success (oracle latch)", loc="left", fontsize=14)
        _grid(ax_causal_rates, "y")
        ax_causal_rates.legend(loc="lower center", bbox_to_anchor=(0.5, -0.25), ncol=3, fontsize=8.3)

        causal_rows: list[tuple[str, Mapping[str, Any]]] = []
        for scope in ("phase2_only", "all"):
            comparison = causal["direct_vs_none"][scope]
            short = "Phase 2 only" if scope == "phase2_only" else "All phases"
            for task_id in task_ids:
                causal_rows.append(
                    (f"{short} · Task {task_id}", comparison["tasks"][str(task_id)])
                )
            causal_rows.append((f"{short} · combined", comparison["combined"]))
        _plot_diverging_rows(
            ax_causal_flips,
            causal_rows,
            title="D. Causal paired changes vs scope none",
            positive_label="Scope-none failures fixed",
            negative_label="Scope-none successes lost",
        )

    fig.suptitle(title, fontsize=19.5, fontweight="bold", y=0.985)
    fig.text(
        0.5,
        0.945,
        "Top: Continued BC is a different-checkpoint contextual endpoint.  Bottom: learned checkpoint and "
        "oracle latch held fixed; only active_subgoal_scope changes.",
        ha="center",
        fontsize=10.8,
        color=COLORS["muted"],
    )
    fig.text(
        0.5,
        0.02,
        "Full 50 episodes/task; exact task/episode pairing against the reproduced H12 baseline. "
        "Oracle phase latching is privileged diagnostic control, not deployable tracker evidence.",
        ha="center",
        fontsize=9.4,
        color=COLORS["muted"],
    )
    fig.subplots_adjust(left=0.09, right=0.985, top=0.89, bottom=0.10, hspace=0.45, wspace=0.34)

    output = Path(output)
    png_path = output.with_suffix(".png")
    svg_path = output.with_suffix(".svg")
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=180, bbox_inches="tight", facecolor="white")
    fig.savefig(svg_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return png_path, svg_path


def write_trial_outputs(
    output: Path,
    summary: Mapping[str, Any],
    *,
    title: str = "Full H12 evaluation: contextual endpoint and causal phase-scope trial",
) -> tuple[Path, Path, Path, Path]:
    png_path, svg_path = render_trial_figure(output, summary, title=title)
    stem = output.with_suffix("")
    json_path = Path(f"{stem}.report.json")
    markdown_path = Path(f"{stem}.report.md")
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    markdown_path.write_text(summary_to_markdown(summary), encoding="utf-8")
    return png_path, svg_path, json_path, markdown_path


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    baseline_path = Path(args.baseline_log)
    if not baseline_path.is_file():
        raise FileNotFoundError(baseline_path)
    baseline = baseline_outcomes_from_text(baseline_path.read_text(encoding="utf-8"))
    context = load_evaluation_run(
        Path(args.context_control_json),
        label="Continued BC contextual endpoint",
        role="context",
    )
    scope_paths = {
        "none": args.scope_none_json,
        "phase2_only": args.scope_phase2_only_json,
        "all": args.scope_all_json,
    }
    provided = {scope: path for scope, path in scope_paths.items() if path}
    if provided and set(provided) != set(CAUSAL_SCOPES):
        missing = sorted(set(CAUSAL_SCOPES) - set(provided))
        raise ValueError(f"provide all three causal scope JSONs together; missing={missing}")
    causal_runs = {
        scope: load_evaluation_run(
            Path(path),
            label=CAUSAL_SCOPE_LABELS[scope],
            role="causal",
            scope=scope,
        )
        for scope, path in provided.items()
    }
    summary = build_trial_summary(baseline, context, causal_runs)
    paths = write_trial_outputs(Path(args.output), summary, title=args.title)
    for path in paths:
        print(f"Saved phase-scope trial output: {path}")


if __name__ == "__main__":
    main()
