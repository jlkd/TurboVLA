#!/usr/bin/env python3
"""Compare routed action-head refinements with the released and global-BC policies."""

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


EPISODE_PATTERN = re.compile(r"task=(\d+) episode=(\d+) success=(True|False)")
ALL_TASK_IDS = tuple(range(10))
TARGET_TASK_IDS = (0, 6)
RETENTION_TASK_IDS = tuple(task_id for task_id in ALL_TASK_IDS if task_id not in TARGET_TASK_IDS)
SCREEN_EPISODE_IDS = {
    0: tuple(range(8)) + (10, 14, 18, 19, 21, 23, 27, 32, 39, 40, 41, 42, 45, 49),
    6: tuple(range(8)) + (11, 15, 27, 29, 32, 35, 49),
}
OFFLINE_ALPHA_EVIDENCE = (
    {"alpha": 0.0, "task0_l1": 0.0681243527144915, "task6_l1": 0.06879665995115433},
    {"alpha": 0.625, "task0_l1": 0.06715125838444026, "task6_l1": 0.06730327623338177},
    {"alpha": 0.75, "task0_l1": 0.06696108259971412, "task6_l1": 0.0670516561626424},
    {"alpha": 1.0, "task0_l1": 0.06673846432650095, "task6_l1": 0.06661309621833192},
)

COLORS = {
    "baseline": "#4C78A8",
    "global_bc": "#8D99AE",
    "routed_0": "#2A9D8F",
    "routed_1": "#E07A5F",
    "fixed": "#2E9D64",
    "regressed": "#D64F4F",
    "gate": "#7A5195",
    "grid": "#E9EBEF",
    "text": "#30343B",
    "muted": "#666B73",
}


@dataclass(frozen=True)
class EvaluationRun:
    label: str
    source: str
    ckpt_path: str
    outcomes: dict[int, dict[int, bool]]
    descriptions: dict[int, str]
    metadata: dict[str, Any]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-log", default="outputs/evaluation/long_50trials_mj332.log")
    parser.add_argument("--baseline-json", default="outputs/evaluation/long_50trials_mj332.json")
    parser.add_argument(
        "--global-bc-json",
        default="outputs/evaluation/subgoal_continued_bc_seed42/long_all10_50.json",
    )
    parser.add_argument(
        "--routed-json",
        action="append",
        required=True,
        metavar="ALPHA=PATH",
        help="Repeatable materialized interpolation scale and target-task result JSON.",
    )
    parser.add_argument(
        "--routed-smoke-json",
        action="append",
        default=[],
        metavar="ALPHA=PATH",
        help="Optional repeatable off-scope episode-0 smoke JSON matching --routed-json.",
    )
    parser.add_argument(
        "--routed-offscope-json",
        action="append",
        default=[],
        metavar="ALPHA=PATH",
        help=(
            "Optional repeatable measured 8-task x 50-episode off-scope result JSON. "
            "When omitted, retention is composed from the exact released-base route."
        ),
    )
    parser.add_argument(
        "--parity-repeat-json",
        action="append",
        default=[],
        metavar="ARM=PATH",
        help=(
            "Optional repeatable BASE=PATH or ROUTED=PATH binding for a paired follow-up "
            "diagnostic. Repeat runs never replace the primary split result."
        ),
    )
    parser.add_argument(
        "--output",
        default="outputs/evaluation/routed_action_head_comparison/routed_action_head_summary.png",
        help="Output stem or PNG path; PNG, SVG, report JSON, and Markdown are written.",
    )
    parser.add_argument(
        "--title",
        default="TurboVLA LIBERO-Long: routed action-head refinement",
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


def _parse_bindings(values: Sequence[str], field: str) -> dict[float, Path]:
    bindings: dict[float, Path] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"{field} must use ALPHA=PATH bindings")
        alpha_text, path_text = value.split("=", 1)
        try:
            alpha = float(alpha_text)
        except ValueError as error:
            raise ValueError(f"{field} alpha must be numeric") from error
        if not math.isfinite(alpha) or not 0.0 <= alpha <= 1.0:
            raise ValueError(f"{field} alpha must be in [0, 1]")
        if alpha in bindings:
            raise ValueError(f"{field} contains duplicate alpha {alpha}")
        if not path_text:
            raise ValueError(f"{field} path cannot be empty")
        bindings[alpha] = Path(path_text)
    return bindings


def _parse_repeat_bindings(values: Sequence[str]) -> dict[str, list[Path]]:
    bindings = {"base": [], "routed": []}
    for value in values:
        if "=" not in value:
            raise ValueError("--parity-repeat-json must use BASE=PATH or ROUTED=PATH")
        arm_text, path_text = value.split("=", 1)
        arm = arm_text.strip().lower()
        if arm not in bindings:
            raise ValueError("--parity-repeat-json arm must be BASE or ROUTED")
        if not path_text:
            raise ValueError("--parity-repeat-json path cannot be empty")
        bindings[arm].append(Path(path_text))
    if values and any(not paths for paths in bindings.values()):
        raise ValueError("--parity-repeat-json requires at least one BASE and one ROUTED run")
    return bindings


def baseline_outcomes_from_text(text: str) -> dict[int, dict[int, bool]]:
    outcomes: dict[int, dict[int, bool]] = {}
    for task_text, episode_text, success_text in EPISODE_PATTERN.findall(text):
        task_id = int(task_text)
        episode_id = int(episode_text)
        task = outcomes.setdefault(task_id, {})
        if episode_id in task:
            raise ValueError(f"baseline contains duplicate task={task_id} episode={episode_id}")
        task[episode_id] = success_text == "True"
    if not outcomes:
        raise ValueError("baseline log contains no task/episode outcomes")
    return outcomes


def _validate_task_totals(
    task: Mapping[str, Any],
    outcomes: Mapping[int, bool],
    *,
    source: str,
    task_id: int,
) -> None:
    episodes = int(task["episodes"])
    successes = int(task["successes"])
    if episodes != len(outcomes):
        raise ValueError(f"{source} task {task_id} episode total is inconsistent")
    if successes != sum(outcomes.values()):
        raise ValueError(f"{source} task {task_id} success total is inconsistent")
    if "success_rate" in task:
        rate = float(task["success_rate"])
        if not math.isfinite(rate) or abs(rate - successes / episodes) > 1e-9:
            raise ValueError(f"{source} task {task_id} success_rate is inconsistent")


def evaluation_run_from_payload(
    payload: Mapping[str, Any],
    *,
    label: str,
    source: str = "<memory>",
    external_outcomes: Mapping[int, Mapping[int, bool]] | None = None,
) -> EvaluationRun:
    raw_tasks = _sequence(payload.get("tasks"), f"{source}.tasks")
    outcomes: dict[int, dict[int, bool]] = {}
    descriptions: dict[int, str] = {}
    for task_index, raw_task in enumerate(raw_tasks):
        task = _mapping(raw_task, f"{source}.tasks[{task_index}]")
        task_id = _strict_int(task.get("task_id"), f"{source}.tasks[{task_index}].task_id")
        if task_id in outcomes:
            raise ValueError(f"{source} contains duplicate task {task_id}")
        descriptions[task_id] = str(task.get("task_description", ""))
        if external_outcomes is None:
            rows = _sequence(task.get("episode_results"), f"{source}.task[{task_id}].episode_results")
            task_outcomes: dict[int, bool] = {}
            for row_index, raw_row in enumerate(rows):
                row = _mapping(raw_row, f"{source}.task[{task_id}].episode_results[{row_index}]")
                episode_id = _strict_int(
                    row.get("episode_idx"),
                    f"{source}.task[{task_id}].episode_results[{row_index}].episode_idx",
                )
                if episode_id in task_outcomes:
                    raise ValueError(f"{source} task {task_id} contains duplicate episode {episode_id}")
                task_outcomes[episode_id] = _strict_bool(
                    row.get("success"),
                    f"{source}.task[{task_id}].episode[{episode_id}].success",
                )
        else:
            if task_id not in external_outcomes:
                raise ValueError(f"baseline JSON task {task_id} is absent from its outcome log")
            task_outcomes = dict(external_outcomes[task_id])
        _validate_task_totals(task, task_outcomes, source=source, task_id=task_id)
        outcomes[task_id] = task_outcomes
    if external_outcomes is not None and set(outcomes) != set(external_outcomes):
        raise ValueError("baseline JSON and log task sets differ")
    total_episodes = sum(len(task) for task in outcomes.values())
    total_successes = sum(sum(task.values()) for task in outcomes.values())
    if "total_episodes" in payload and int(payload["total_episodes"]) != total_episodes:
        raise ValueError(f"{source} root total_episodes is inconsistent")
    if "total_successes" in payload and int(payload["total_successes"]) != total_successes:
        raise ValueError(f"{source} root total_successes is inconsistent")
    if "overall_success_rate" in payload:
        rate = float(payload["overall_success_rate"])
        if not math.isfinite(rate) or abs(rate - total_successes / total_episodes) > 1e-9:
            raise ValueError(f"{source} root overall_success_rate is inconsistent")
    ckpt_path = str(payload.get("ckpt_path", ""))
    if not ckpt_path:
        raise ValueError(f"{source} lacks ckpt_path")
    metadata_fields = (
        "task_suite_name",
        "requested_task_ids",
        "requested_episode_ids",
        "num_trials_per_task",
        "num_open_loop_steps",
        "instruction_mode",
        "phase_source",
        "active_subgoal_scope",
        "seed",
        "precision",
    )
    return EvaluationRun(
        label=label,
        source=source,
        ckpt_path=ckpt_path,
        outcomes=outcomes,
        descriptions=descriptions,
        metadata={field: payload.get(field) for field in metadata_fields},
    )


def load_baseline(log_path: Path, json_path: Path) -> EvaluationRun:
    if not log_path.is_file():
        raise FileNotFoundError(log_path)
    outcomes = baseline_outcomes_from_text(log_path.read_text(encoding="utf-8"))
    run = evaluation_run_from_payload(
        _read_json(json_path),
        label="Released H12 baseline",
        source=str(json_path),
        external_outcomes=outcomes,
    )
    return EvaluationRun(
        label=run.label,
        source=run.source,
        ckpt_path=run.ckpt_path,
        outcomes=run.outcomes,
        descriptions=run.descriptions,
        metadata={**run.metadata, "episode_outcome_log": str(log_path)},
    )


def load_run(path: Path, label: str) -> EvaluationRun:
    return evaluation_run_from_payload(_read_json(path), label=label, source=str(path))


def summarize_parity_repeats(
    paths_by_arm: Mapping[str, Sequence[Path]],
    *,
    baseline_ckpt_path: str,
    routed_ckpt_path: str,
) -> dict[str, Any] | None:
    if not any(paths_by_arm.values()):
        return None
    if set(paths_by_arm) != {"base", "routed"} or any(
        not paths_by_arm[arm] for arm in ("base", "routed")
    ):
        raise ValueError("parity repeats require nonempty base and routed arms")
    expected_ckpts = {"base": baseline_ckpt_path, "routed": routed_ckpt_path}
    point: tuple[int, int] | None = None
    arms: dict[str, Any] = {}
    for arm in ("base", "routed"):
        rows = []
        for path in paths_by_arm[arm]:
            payload = _read_json(path)
            run = evaluation_run_from_payload(payload, label=f"Parity repeat {arm}", source=str(path))
            if run.ckpt_path != expected_ckpts[arm]:
                raise ValueError(f"parity repeat {arm} checkpoint differs from its primary arm")
            if (
                run.metadata["task_suite_name"] != "libero_10"
                or run.metadata["num_open_loop_steps"] != 12
                or run.metadata["seed"] != 7
                or run.metadata["precision"] != "bf16"
                or run.metadata["instruction_mode"] != "task"
                or run.metadata["phase_source"] != "none"
            ):
                raise ValueError(f"parity repeat {path} does not match the H12 protocol")
            if len(run.outcomes) != 1:
                raise ValueError(f"parity repeat {path} must contain exactly one task")
            task_id = next(iter(run.outcomes))
            if len(run.outcomes[task_id]) != 1:
                raise ValueError(f"parity repeat {path} must contain exactly one episode")
            episode_id = next(iter(run.outcomes[task_id]))
            current_point = (task_id, episode_id)
            if point is None:
                point = current_point
            elif current_point != point:
                raise ValueError("all parity repeats must target the same task and episode")
            raw_task = _mapping(_sequence(payload["tasks"], f"{path}.tasks")[0], f"{path}.task")
            raw_episode = _mapping(
                _sequence(raw_task["episode_results"], f"{path}.episode_results")[0],
                f"{path}.episode",
            )
            action_steps = _strict_int(raw_episode.get("action_steps"), f"{path}.action_steps")
            rows.append(
                {
                    "source": str(path),
                    "success": run.outcomes[task_id][episode_id],
                    "action_steps": action_steps,
                }
            )
        arms[arm] = {
            "trials": len(rows),
            "successes": sum(row["success"] for row in rows),
            "action_steps": [row["action_steps"] for row in rows],
            "runs": rows,
        }
    assert point is not None
    both_all_success = all(arms[arm]["successes"] == arms[arm]["trials"] for arm in arms)
    identical_steps = len(
        {step for arm in arms.values() for step in arm["action_steps"]}
    ) == 1
    return {
        "task_id": point[0],
        "episode_id": point[1],
        "arms": arms,
        "both_arms_all_success": both_all_success,
        "all_action_steps_identical": identical_steps,
        "interpretation": (
            "The lone primary-split regression was not reproduced in alternating repeats. "
            "This is a diagnostic only and does not replace the primary score or gate verdict."
            if both_all_success and identical_steps
            else "Repeat behavior differed; the primary score and gate verdict remain authoritative."
        ),
        "primary_score_unchanged": True,
    }


def paired_summary(
    reference: Mapping[int, Mapping[int, bool]],
    candidate: Mapping[int, Mapping[int, bool]],
    task_ids: Sequence[int],
    episode_ids: Mapping[int, Sequence[int]] | None = None,
) -> dict[str, Any]:
    per_task: dict[str, Any] = {}
    combined = {key: [] for key in ("fixed", "regressed", "stable_success", "stable_failure")}
    for task_id in task_ids:
        ids = tuple(episode_ids[task_id] if episode_ids is not None else sorted(reference[task_id]))
        if any(episode_id not in reference[task_id] for episode_id in ids):
            raise ValueError(f"reference lacks requested task {task_id} episode IDs")
        if task_id not in candidate or any(episode_id not in candidate[task_id] for episode_id in ids):
            raise ValueError(f"candidate lacks requested task {task_id} episode IDs")
        categories = {
            "fixed": [
                episode_id
                for episode_id in ids
                if not reference[task_id][episode_id] and candidate[task_id][episode_id]
            ],
            "regressed": [
                episode_id
                for episode_id in ids
                if reference[task_id][episode_id] and not candidate[task_id][episode_id]
            ],
            "stable_success": [
                episode_id
                for episode_id in ids
                if reference[task_id][episode_id] and candidate[task_id][episode_id]
            ],
            "stable_failure": [
                episode_id
                for episode_id in ids
                if not reference[task_id][episode_id] and not candidate[task_id][episode_id]
            ],
        }
        item = {
            **categories,
            "fixed_count": len(categories["fixed"]),
            "regressed_count": len(categories["regressed"]),
            "stable_success_count": len(categories["stable_success"]),
            "stable_failure_count": len(categories["stable_failure"]),
            "net": len(categories["fixed"]) - len(categories["regressed"]),
            "matched_episodes": len(ids),
        }
        per_task[str(task_id)] = item
        for key, values in categories.items():
            combined[key].extend([[task_id, episode_id] for episode_id in values])
    merged = {
        **combined,
        "fixed_count": len(combined["fixed"]),
        "regressed_count": len(combined["regressed"]),
        "stable_success_count": len(combined["stable_success"]),
        "stable_failure_count": len(combined["stable_failure"]),
        "net": len(combined["fixed"]) - len(combined["regressed"]),
        "matched_episodes": sum(item["matched_episodes"] for item in per_task.values()),
    }
    return {"tasks": per_task, "combined": merged}


def _validate_protocol(
    baseline: EvaluationRun,
    global_bc: EvaluationRun,
    routed: Mapping[float, EvaluationRun],
    smokes: Mapping[float, EvaluationRun],
    offscope: Mapping[float, EvaluationRun],
    *,
    episodes_per_task: int,
) -> None:
    expected_ids = set(range(episodes_per_task))
    if set(baseline.outcomes) != set(ALL_TASK_IDS):
        raise ValueError("baseline must contain all ten LIBERO-Long tasks")
    if set(global_bc.outcomes) != set(ALL_TASK_IDS):
        raise ValueError("global continued BC must contain all ten LIBERO-Long tasks")
    for run in (baseline, global_bc, *routed.values(), *smokes.values(), *offscope.values()):
        if run.metadata["task_suite_name"] != "libero_10":
            raise ValueError(f"{run.label} must use task_suite_name='libero_10'")
        if run.metadata["num_open_loop_steps"] != 12:
            raise ValueError(f"{run.label} must use horizon 12")
        if run.metadata["seed"] != 7 or run.metadata["precision"] != "bf16":
            raise ValueError(f"{run.label} must use seed 7 and BF16")
    for run in (global_bc, *routed.values(), *smokes.values(), *offscope.values()):
        if run.metadata["instruction_mode"] != "task" or run.metadata["phase_source"] != "none":
            raise ValueError(f"{run.label} must use task instructions and phase_source='none'")
    for task_id in ALL_TASK_IDS:
        if set(baseline.outcomes[task_id]) != expected_ids:
            raise ValueError(f"baseline task {task_id} does not contain exact episode IDs")
        if set(global_bc.outcomes[task_id]) != expected_ids:
            raise ValueError(f"global continued BC task {task_id} does not contain exact episode IDs")
    for alpha, run in routed.items():
        if set(run.outcomes) != set(TARGET_TASK_IDS):
            raise ValueError(f"routed alpha {alpha:g} must contain exactly tasks 0 and 6")
        for task_id in TARGET_TASK_IDS:
            if set(run.outcomes[task_id]) != expected_ids:
                raise ValueError(f"routed alpha {alpha:g} task {task_id} is not exactly paired")
            if run.descriptions[task_id] != baseline.descriptions[task_id]:
                raise ValueError(f"routed alpha {alpha:g} task {task_id} description differs")
    for alpha, smoke in smokes.items():
        if alpha not in routed:
            raise ValueError(f"smoke alpha {alpha:g} has no routed target run")
        if set(smoke.outcomes) != set(RETENTION_TASK_IDS):
            raise ValueError(f"smoke alpha {alpha:g} must contain all eight retention-only tasks")
        for task_id in RETENTION_TASK_IDS:
            if set(smoke.outcomes[task_id]) != {0}:
                raise ValueError(f"smoke alpha {alpha:g} task {task_id} must contain only episode 0")
    for alpha, run in offscope.items():
        if alpha not in routed:
            raise ValueError(f"off-scope alpha {alpha:g} has no routed target run")
        if run.ckpt_path != routed[alpha].ckpt_path:
            raise ValueError(f"off-scope alpha {alpha:g} checkpoint differs from target run")
        if set(run.outcomes) != set(RETENTION_TASK_IDS):
            raise ValueError(f"off-scope alpha {alpha:g} must contain exactly the eight retention tasks")
        for task_id in RETENTION_TASK_IDS:
            if set(run.outcomes[task_id]) != expected_ids:
                raise ValueError(f"off-scope alpha {alpha:g} task {task_id} is not exactly paired")
            if run.descriptions[task_id] != baseline.descriptions[task_id]:
                raise ValueError(f"off-scope alpha {alpha:g} task {task_id} description differs")


def _arm_summary(outcomes: Mapping[int, Mapping[int, bool]], task_ids: Sequence[int]) -> dict[str, Any]:
    episodes = sum(len(outcomes[task_id]) for task_id in task_ids)
    successes = sum(sum(outcomes[task_id].values()) for task_id in task_ids)
    return {
        "task_ids": list(task_ids),
        "episodes": episodes,
        "successes": successes,
        "success_rate": successes / episodes,
    }


def _criteria(name: str, observed: Any, requirement: str, passed: bool) -> dict[str, Any]:
    return {
        "name": name,
        "observed": observed,
        "requirement": requirement,
        "passed": bool(passed),
    }


def _gate(label: str, criteria: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    passed = all(bool(item["passed"]) for item in criteria)
    return {"label": label, "verdict": "PASS" if passed else "FAIL", "criteria": list(criteria)}


def _offline_evidence() -> dict[str, Any]:
    rows = []
    for source in OFFLINE_ALPHA_EVIDENCE:
        row = dict(source)
        row["macro_l1"] = (row["task0_l1"] + row["task6_l1"]) / 2
        rows.append(row)
    base_loss = rows[0]["macro_l1"]
    full_loss = rows[-1]["macro_l1"]
    for row in rows:
        row["full_gain_retained"] = (
            0.0 if row["alpha"] == 0.0 else (base_loss - row["macro_l1"]) / (base_loss - full_loss)
        )
    selected = next(row for row in rows if row["full_gain_retained"] >= 0.8)
    return {
        "source": "independent BF16-autocast replay of the audited direct-state validation cache",
        "cache_split": "demos 40-49; 473 samples; equal-task macro masked action L1",
        "selection_rule": "smallest audited alpha retaining >=80% of alpha=1 gain, with both tasks improved",
        "rows": rows,
        "selected_alpha": selected["alpha"],
    }


def build_summary(
    baseline: EvaluationRun,
    global_bc: EvaluationRun,
    routed: Mapping[float, EvaluationRun],
    smokes: Mapping[float, EvaluationRun] | None = None,
    offscope: Mapping[float, EvaluationRun] | None = None,
    *,
    episodes_per_task: int = 50,
    retention_gate_min_successes: int = 464,
) -> dict[str, Any]:
    routed = dict(sorted(routed.items()))
    smokes = dict(smokes or {})
    offscope = dict(offscope or {})
    if not routed:
        raise ValueError("at least one routed run is required")
    _validate_protocol(
        baseline,
        global_bc,
        routed,
        smokes,
        offscope,
        episodes_per_task=episodes_per_task,
    )
    method_outcomes: dict[str, dict[int, dict[int, bool]]] = {
        "baseline": baseline.outcomes,
        "global_bc": global_bc.outcomes,
    }
    method_metadata: dict[str, Any] = {
        "baseline": {
            "label": baseline.label,
            "source": baseline.source,
            "episode_outcome_source": baseline.metadata.get("episode_outcome_log"),
            "ckpt_path": baseline.ckpt_path,
        },
        "global_bc": {
            "label": global_bc.label,
            "source": global_bc.source,
            "ckpt_path": global_bc.ckpt_path,
        },
    }
    for alpha, run in routed.items():
        key = f"routed_alpha_{alpha:g}"
        composite = {
            task_id: (
                run.outcomes[task_id]
                if task_id in TARGET_TASK_IDS
                else offscope[alpha].outcomes[task_id]
                if alpha in offscope
                else baseline.outcomes[task_id]
            )
            for task_id in ALL_TASK_IDS
        }
        method_outcomes[key] = composite
        method_metadata[key] = {
            "label": f"Routed α={alpha:g}",
            "alpha": alpha,
            "selection_role": (
                "offline-selected interpolation"
                if math.isclose(alpha, 0.75)
                else "hard-route endpoint follow-up"
                if math.isclose(alpha, 1.0)
                else "additional routed ablation"
            ),
            "source": run.source,
            "ckpt_path": run.ckpt_path,
            "target_tasks_measured": True,
            "retention_tasks_measured": alpha in offscope,
            "retention_tasks_composed_from_exact_base_route": alpha not in offscope,
            "offscope_full_source": offscope[alpha].source if alpha in offscope else None,
            "offscope_smoke_source": smokes[alpha].source if alpha in smokes else None,
        }

    strata_ids = {
        "target_tasks": TARGET_TASK_IDS,
        "retention_only_tasks": RETENTION_TASK_IDS,
        "composed_all_tasks": ALL_TASK_IDS,
    }
    methods: dict[str, Any] = {}
    for key, outcomes in method_outcomes.items():
        methods[key] = {
            **method_metadata[key],
            "tasks": {
                str(task_id): _arm_summary(outcomes, (task_id,))
                for task_id in ALL_TASK_IDS
            },
            "strata": {
                stratum: _arm_summary(outcomes, task_ids)
                for stratum, task_ids in strata_ids.items()
            },
        }
    comparisons: dict[str, Any] = {}
    for key, outcomes in method_outcomes.items():
        if key == "baseline":
            continue
        comparisons[f"{key}_vs_baseline"] = {
            stratum: paired_summary(baseline.outcomes, outcomes, task_ids)
            for stratum, task_ids in strata_ids.items()
        }
        if key.startswith("routed_"):
            comparisons[f"{key}_vs_global_bc"] = {
                stratum: paired_summary(global_bc.outcomes, outcomes, task_ids)
                for stratum, task_ids in strata_ids.items()
            }

    gates: dict[str, Any] = {}
    for alpha, run in routed.items():
        key = f"routed_alpha_{alpha:g}"
        screen_base = paired_summary(
            baseline.outcomes,
            run.outcomes,
            TARGET_TASK_IDS,
            SCREEN_EPISODE_IDS,
        )
        screen_global = paired_summary(
            global_bc.outcomes,
            run.outcomes,
            TARGET_TASK_IDS,
            SCREEN_EPISODE_IDS,
        )
        smoke_matches = None
        if alpha in smokes:
            smoke_matches = sum(
                smokes[alpha].outcomes[task_id][0] == baseline.outcomes[task_id][0]
                for task_id in RETENTION_TASK_IDS
            )
        screen_criteria = [
            _criteria(
                "Baseline failures fixed",
                screen_base["combined"]["fixed_count"],
                ">= 4/21",
                screen_base["combined"]["fixed_count"] >= 4,
            ),
            _criteria(
                "Baseline sentinels regressed",
                screen_base["combined"]["regressed_count"],
                "<= 1/16",
                screen_base["combined"]["regressed_count"] <= 1,
            ),
            _criteria(
                "Net versus baseline",
                screen_base["combined"]["net"],
                ">= +3",
                screen_base["combined"]["net"] >= 3,
            ),
            _criteria(
                "Per-target-task nets versus baseline",
                {task: screen_base["tasks"][str(task)]["net"] for task in TARGET_TASK_IDS},
                "both >= 0",
                all(screen_base["tasks"][str(task)]["net"] >= 0 for task in TARGET_TASK_IDS),
            ),
            _criteria(
                "Direct paired net versus global BC",
                screen_global["combined"]["net"],
                ">= -2",
                screen_global["combined"]["net"] >= -2,
            ),
            _criteria(
                "Per-target-task nets versus global BC",
                {task: screen_global["tasks"][str(task)]["net"] for task in TARGET_TASK_IDS},
                "both >= -2",
                all(screen_global["tasks"][str(task)]["net"] >= -2 for task in TARGET_TASK_IDS),
            ),
        ]
        if smoke_matches is not None:
            screen_criteria.append(
                _criteria("Off-scope episode-0 parity", smoke_matches, "8/8", smoke_matches == 8)
            )

        full_base = comparisons[f"{key}_vs_baseline"]["target_tasks"]["combined"]
        full_global = comparisons[f"{key}_vs_global_bc"]["target_tasks"]["combined"]
        composed_successes = methods[key]["strata"]["composed_all_tasks"]["successes"]
        target_criteria = [
            _criteria("Target net versus baseline", full_base["net"], ">= +3", full_base["net"] >= 3),
            _criteria(
                "Target baseline successes regressed",
                full_base["regressed_count"],
                "<= 2/79",
                full_base["regressed_count"] <= 2,
            ),
            _criteria(
                "Per-target-task nets versus baseline",
                {
                    task: comparisons[f"{key}_vs_baseline"]["target_tasks"]["tasks"][str(task)]["net"]
                    for task in TARGET_TASK_IDS
                },
                "both >= 0",
                all(
                    comparisons[f"{key}_vs_baseline"]["target_tasks"]["tasks"][str(task)]["net"] >= 0
                    for task in TARGET_TASK_IDS
                ),
            ),
            _criteria(
                "Direct target net versus global BC",
                full_global["net"],
                ">= -3",
                full_global["net"] >= -3,
            ),
            _criteria(
                "Per-target-task nets versus global BC",
                {
                    task: comparisons[f"{key}_vs_global_bc"]["target_tasks"]["tasks"][str(task)]["net"]
                    for task in TARGET_TASK_IDS
                },
                "both >= -2",
                all(
                    comparisons[f"{key}_vs_global_bc"]["target_tasks"]["tasks"][str(task)]["net"] >= -2
                    for task in TARGET_TASK_IDS
                ),
            ),
        ]
        retention_criteria = [
            _criteria(
                (
                    "Measured split full-suite successes"
                    if alpha in offscope
                    else "Composed full-suite successes"
                ),
                composed_successes,
                f">= {retention_gate_min_successes}/500",
                composed_successes >= retention_gate_min_successes,
            ),
        ]
        if alpha in offscope:
            offscope_pair = comparisons[f"{key}_vs_baseline"]["retention_only_tasks"]["combined"]
            retention_criteria.append(
                _criteria(
                    "Measured off-scope exact route parity",
                    {
                        "matches": offscope_pair["stable_success_count"]
                        + offscope_pair["stable_failure_count"],
                        "mismatches": offscope_pair["fixed_count"]
                        + offscope_pair["regressed_count"],
                    },
                    "400 matches, 0 mismatches",
                    offscope_pair["fixed_count"] == 0 and offscope_pair["regressed_count"] == 0,
                )
            )
        retention_label = (
            "Measured split full-suite retention" if alpha in offscope else "Derived full-suite retention"
        )
        screen_gate = _gate("Enriched 37-episode screen", screen_criteria)
        target_gate = _gate("Measured full target-task comparison", target_criteria)
        retention_gate = _gate(retention_label, retention_criteria)
        all_gates_pass = all(
            gate["verdict"] == "PASS" for gate in (screen_gate, target_gate, retention_gate)
        )
        overall_decision = (
            "STRICT-GATE FAIL"
            if not all_gates_pass
            else "ACCEPT"
            if alpha in offscope
            else "CONDITIONAL"
        )
        gates[key] = {
            "overall_decision": overall_decision,
            "screen": screen_gate,
            "target_full": target_gate,
            "composed_retention": retention_gate,
            "screen_vs_baseline": screen_base,
            "screen_vs_global_bc": screen_global,
            "offscope_full_status": (
                f"measured at 50 episodes on each retention task: {offscope[alpha].source}"
                if alpha in offscope
                else "not evaluated; composed from the exact base route"
            ),
            "offscope_vs_baseline": (
                comparisons[f"{key}_vs_baseline"]["retention_only_tasks"]
                if alpha in offscope
                else None
            ),
        }

    fully_measured_keys = [
        key
        for key, method in methods.items()
        if not key.startswith("routed_") or method["retention_tasks_measured"]
    ]
    best_observed_key = max(
        fully_measured_keys,
        key=lambda key: methods[key]["strata"]["composed_all_tasks"]["successes"],
    )
    best_observed = methods[best_observed_key]["strata"]["composed_all_tasks"]
    return {
        "schema_version": 1,
        "title": "Routed action-head refinement",
        "protocol": {
            "suite": "libero_10",
            "horizon": 12,
            "seed": 7,
            "precision": "bf16",
            "instruction_mode": "task",
            "phase_source": "none",
            "target_task_ids": list(TARGET_TASK_IDS),
            "retention_only_task_ids": list(RETENTION_TASK_IDS),
            "episodes_per_full_task": episodes_per_task,
            "pairing": "exact task-local episode IDs",
        },
        "offline_alpha_evidence": _offline_evidence(),
        "methods": methods,
        "comparisons": comparisons,
        "gates": gates,
        "best_observed_full_suite": {
            "method_key": best_observed_key,
            "label": methods[best_observed_key]["label"],
            "successes": best_observed["successes"],
            "episodes": best_observed["episodes"],
            "success_rate": best_observed["success_rate"],
            "eligibility": "all 500 episodes measured, possibly in matched target/off-scope splits",
        },
        "caveats": [
            "Routed target-task rates are measured over 50 episodes per task.",
            (
                "A routed arm without an off-scope input has retention-only and 500-episode totals composed "
                "from the released baseline because the hard route uses the base action head outside tasks 0 "
                "and 6. An arm with an off-scope input is measured in matched 100+400 episode splits."
            ),
            (
                "Episode-0 smoke coverage checks one rollout for each retention-only task but does not "
                "replace 400 rollouts."
            ),
            (
                "The offline alpha curve uses direct-state expert snapshots and is selection evidence, "
                "not an on-policy success predictor."
            ),
            (
                "Alpha 0.75 was selected by the offline rule. Alpha 1 is a subsequent hard-endpoint "
                "follow-up, not an independent confirmation of that selection rule."
            ),
            (
                "Instruction-gated routing is a closed-set engineering mechanism, not evidence of general "
                "continual learning."
            ),
        ],
    }


def summary_to_markdown(summary: Mapping[str, Any]) -> str:
    has_composed = any(
        method.get("retention_tasks_composed_from_exact_base_route", False)
        for method in summary["methods"].values()
    )
    has_measured = any(
        method.get("retention_tasks_measured", False)
        for method in summary["methods"].values()
    )
    scope_sentence = "Target-task results are measured. "
    if has_measured:
        scope_sentence += "Arms with an off-scope source are measured in matched 100+400 episode splits. "
    if has_composed:
        scope_sentence += "Other routed retention/all-suite values are explicitly composed, not measured."
    lines = [
        "# Routed action-head refinement",
        "",
        scope_sentence.strip(),
        "",
        "## Offline alpha selection",
        "",
        summary["offline_alpha_evidence"]["selection_rule"],
        "",
        "| α | Task 0 L1 | Task 6 L1 | Macro L1 | Full gain retained |",
        "|---:|---:|---:|---:|---:|",
    ]
    for row in summary["offline_alpha_evidence"]["rows"]:
        lines.append(
            f"| {row['alpha']:g} | {row['task0_l1']:.8f} | {row['task6_l1']:.8f} | "
            f"{row['macro_l1']:.8f} | {100 * row['full_gain_retained']:.1f}% |"
        )
    lines.extend(
        [
            "",
            "## Success and retention strata",
            "",
            "| Method | Target tasks | Retention-only | All tasks |",
            "|---|---:|---:|---:|",
        ]
    )

    for method in summary["methods"].values():
        cells = []
        for stratum in ("target_tasks", "retention_only_tasks", "composed_all_tasks"):
            item = method["strata"][stratum]
            marker = (
                "†"
                if method.get("retention_tasks_composed_from_exact_base_route", False)
                and stratum != "target_tasks"
                else ""
            )
            cells.append(f"{item['successes']}/{item['episodes']} ({100 * item['success_rate']:.1f}%){marker}")
        lines.append(f"| {method['label']} | " + " | ".join(cells) + " |")
    if has_composed:
        lines.extend(["", "† Composed from the exact released-base route; not a measured full routed run."])
    lines.append("")

    diagnostic = summary.get("parity_repeat_diagnostic")
    if diagnostic is not None:
        base = diagnostic["arms"]["base"]
        routed = diagnostic["arms"]["routed"]
        lines.extend(
            [
                "## Non-replacing parity diagnostic",
                "",
                f"Task {diagnostic['task_id']} episode {diagnostic['episode_id']}: "
                f"base {base['successes']}/{base['trials']} and routed "
                f"{routed['successes']}/{routed['trials']} successes. "
                f"Action steps: base {base['action_steps']}; routed {routed['action_steps']}.",
                "",
                diagnostic["interpretation"],
                "",
            ]
        )

    best = summary["best_observed_full_suite"]
    lines.extend(
        [
            "## Best observed full-suite result",
            "",
            f"{best['label']}: **{best['successes']}/{best['episodes']}** "
            f"({100 * best['success_rate']:.1f}%), using measured matched splits.",
            "",
            "Best observed does not override the predeclared strict gates below.",
            "",
        ]
    )

    lines.extend(
        [
            "## Measured target-task paired outcomes",
            "",
            "| Method | Reference | Task | Wins/fixes | Losses/regressions | Net |",
            "|---|---|---|---:|---:|---:|",
        ]
    )
    for key, method in summary["methods"].items():
        if not key.startswith("routed_"):
            continue
        for reference_key, reference_label in (("baseline", "Released baseline"), ("global_bc", "Global BC")):
            comparison = summary["comparisons"][f"{key}_vs_{reference_key}"]["target_tasks"]
            for task_id in (*TARGET_TASK_IDS, "combined"):
                paired = comparison["combined"] if task_id == "combined" else comparison["tasks"][str(task_id)]
                task_label = "Combined" if task_id == "combined" else f"Task {task_id}"
                lines.append(
                    f"| {method['label']} | {reference_label} | {task_label} | "
                    f"{paired['fixed_count']} | {paired['regressed_count']} | {paired['net']:+d} |"
                )

    lines.extend(["", "## Gate audit", ""])
    for key, gates in summary["gates"].items():
        lines.append(f"### {summary['methods'][key]['label']}")
        lines.append("")
        lines.append(f"**Overall decision: {gates['overall_decision']}.**")
        lines.append("")
        for gate_name in ("screen", "target_full", "composed_retention"):
            gate = gates[gate_name]
            lines.append(f"**{gate['label']}: {gate['verdict']}.**")
            lines.append("")
            lines.append("| Criterion | Observed | Requirement | Result |")
            lines.append("|---|---|---|---:|")
            for criterion in gate["criteria"]:
                observed = criterion["observed"]
                if isinstance(observed, Mapping):
                    if all(str(field).isdigit() for field in observed):
                        observed_text = ", ".join(
                            f"Task {task}: {value:+d}" for task, value in observed.items()
                        )
                    else:
                        observed_text = ", ".join(
                            f"{str(field).replace('_', ' ').title()}: {value}"
                            for field, value in observed.items()
                        )
                else:
                    observed_text = str(observed)
                lines.append(
                    f"| {criterion['name']} | {observed_text} | {criterion['requirement']} | "
                    f"{'Pass' if criterion['passed'] else '**Fail**'} |"
                )
            lines.append("")
        lines.append(f"Off-scope full status: {gates['offscope_full_status']}.")
        if gates["offscope_vs_baseline"] is not None:
            paired = gates["offscope_vs_baseline"]["combined"]
            fixed = ", ".join(f"T{task} E{episode}" for task, episode in paired["fixed"]) or "none"
            regressed = (
                ", ".join(f"T{task} E{episode}" for task, episode in paired["regressed"])
                or "none"
            )
            lines.append(
                f"Measured off-scope paired differences versus released baseline: "
                f"fixed {fixed}; regressed {regressed}."
            )
        lines.append("")

    lines.extend(["## Caveats", ""])
    lines.extend(f"- {caveat}" for caveat in summary["caveats"])
    lines.extend(["", "## Sources", ""])
    for method in summary["methods"].values():
        lines.append(f"- {method['label']}: `{method['source']}`")
        if method.get("episode_outcome_source"):
            lines.append(f"  - Exact paired outcomes: `{method['episode_outcome_source']}`")
        if method.get("offscope_full_source"):
            lines.append(f"  - Measured off-scope split: `{method['offscope_full_source']}`")
        if method.get("offscope_smoke_source"):
            lines.append(f"  - Off-scope smoke: `{method['offscope_smoke_source']}`")
    if diagnostic is not None:
        for arm in ("base", "routed"):
            for row in diagnostic["arms"][arm]["runs"]:
                lines.append(f"- Parity repeat ({arm}): `{row['source']}`")
    lines.append("")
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


def _method_keys(summary: Mapping[str, Any]) -> list[str]:
    return list(summary["methods"])


def _method_color(key: str, routed_index: int = 0) -> str:
    if key in ("baseline", "global_bc"):
        return COLORS[key]
    return COLORS[f"routed_{min(routed_index, 1)}"]


def _annotate_bar(
    ax,
    bar,
    successes: int,
    episodes: int,
    fontsize: float = 7.7,
    vertical_offset: float = 1.1,
) -> None:
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + vertical_offset,
        f"{successes}/{episodes}",
        ha="center",
        va="bottom",
        fontsize=fontsize,
        fontweight="bold",
    )


def _plot_target_rates(ax, summary: Mapping[str, Any]) -> None:
    keys = _method_keys(summary)
    groups = ("0", "6", "combined")
    labels = ("Task 0\nn=50", "Task 6\nn=50", "Target combined\nn=100")
    x = np.arange(len(groups), dtype=float)
    width = min(0.2, 0.78 / len(keys))
    offsets = (np.arange(len(keys)) - (len(keys) - 1) / 2) * width
    route_index = 0
    for method_index, (offset, key) in enumerate(zip(offsets, keys)):
        method = summary["methods"][key]
        items = [method["tasks"]["0"], method["tasks"]["6"], method["strata"]["target_tasks"]]
        color = _method_color(key, route_index)
        route_index += int(key.startswith("routed_"))
        bars = ax.bar(
            x + offset,
            [100 * item["success_rate"] for item in items],
            width=width,
            color=color,
            label=method["label"],
            zorder=3,
        )
        for bar, item in zip(bars, items):
            _annotate_bar(
                ax,
                bar,
                item["successes"],
                item["episodes"],
                fontsize=6.6,
                vertical_offset=1.1 + 2.5 * (method_index % 2),
            )
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Success rate (%)")
    ax.set_title("A. Measured target-task success", loc="left", fontsize=14)
    _grid(ax, "y")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.28), ncol=2, fontsize=8.1)


def _plot_strata_rates(ax, summary: Mapping[str, Any]) -> None:
    keys = _method_keys(summary)
    strata = ("target_tasks", "retention_only_tasks", "composed_all_tasks")
    labels = ("Target\nn=100", "Retention-only\nn=400", "All tasks\nn=500")
    x = np.arange(len(strata), dtype=float)
    width = min(0.2, 0.78 / len(keys))
    offsets = (np.arange(len(keys)) - (len(keys) - 1) / 2) * width
    route_index = 0
    for method_index, (offset, key) in enumerate(zip(offsets, keys)):
        method = summary["methods"][key]
        items = [method["strata"][stratum] for stratum in strata]
        color = _method_color(key, route_index)
        route_index += int(key.startswith("routed_"))
        bars = ax.bar(
            x + offset,
            [100 * item["success_rate"] for item in items],
            width=width,
            color=color,
            label=method["label"]
            + (
                " (* retention/all composed)"
                if method.get("retention_tasks_composed_from_exact_base_route", False)
                else ""
            ),
            zorder=3,
        )
        if method.get("retention_tasks_composed_from_exact_base_route", False):
            bars[1].set_hatch("///")
            bars[2].set_hatch("///")
        for bar, item in zip(bars, items):
            _annotate_bar(
                ax,
                bar,
                item["successes"],
                item["episodes"],
                fontsize=6.6,
                vertical_offset=1.1 + 2.5 * (method_index % 2),
            )
    ax.axhline(100 * 464 / 500, color=COLORS["gate"], linestyle="--", linewidth=1.5, label="464/500 gate")
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Success rate (%)")
    ax.set_title("B. Retention trade-off by stratum", loc="left", fontsize=14)
    _grid(ax, "y")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.31), ncol=2, fontsize=7.8)


def _diverging_rows(
    ax,
    rows: Sequence[tuple[str, Mapping[str, Any]]],
    *,
    title: str,
    positive_label: str,
    negative_label: str,
) -> None:
    y = np.arange(len(rows), dtype=float)
    positive = np.asarray([row[1]["fixed_count"] for row in rows], dtype=float)
    negative = -np.asarray([row[1]["regressed_count"] for row in rows], dtype=float)
    ax.barh(y, positive, color=COLORS["fixed"], height=0.58, label=positive_label, zorder=3)
    ax.barh(y, negative, color=COLORS["regressed"], height=0.58, label=negative_label, zorder=3)
    for index, (fixed, regressed, row) in enumerate(zip(positive, -negative, rows)):
        if fixed:
            ax.text(fixed + 0.18, index, f"+{int(fixed)}", va="center", color=COLORS["fixed"], fontweight="bold")
        if regressed:
            ax.text(
                -regressed - 0.18,
                index,
                f"−{int(regressed)}",
                ha="right",
                va="center",
                color=COLORS["regressed"],
                fontweight="bold",
            )
        ax.text(
            0.99,
            index,
            f"net {int(row[1]['net']):+d}",
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=8.2,
            color=COLORS["muted"],
        )
    bound = max(3.0, float(max(np.max(positive), np.max(-negative)) + 8.0))
    ax.set_xlim(-bound, bound)
    ax.axvline(0, color="#5B606A", linewidth=1)
    ax.set_yticks(y, [row[0] for row in rows])
    ax.invert_yaxis()
    ax.set_xlabel("Paired episode changes")
    ax.set_title(title, loc="left", fontsize=14)
    _grid(ax, "x")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.20), ncol=2, fontsize=8.3)


def _plot_vs_baseline(ax, summary: Mapping[str, Any]) -> None:
    rows = []
    for key, method in summary["methods"].items():
        if key == "baseline":
            continue
        comparison = summary["comparisons"][f"{key}_vs_baseline"]
        short_label = "Global BC" if key == "global_bc" else f"α={method['alpha']:g}"
        for stratum, label in (
            ("target_tasks", "Target (100)"),
            ("retention_only_tasks", "Retention (400)"),
            ("composed_all_tasks", "All (500)"),
        ):
            suffix = (
                " composed"
                if method.get("retention_tasks_composed_from_exact_base_route", False)
                and stratum != "target_tasks"
                else ""
            )
            rows.append((f"{short_label} · {label}{suffix}", comparison[stratum]["combined"]))
    _diverging_rows(
        ax,
        rows,
        title="C. Paired fixes and regressions vs released baseline",
        positive_label="Baseline failures fixed",
        negative_label="Baseline successes regressed",
    )


def _plot_vs_global(ax, summary: Mapping[str, Any]) -> None:
    rows = []
    for key, method in summary["methods"].items():
        if not key.startswith("routed_"):
            continue
        comparison = summary["comparisons"][f"{key}_vs_global_bc"]
        for stratum, label in (
            ("target_tasks", "Target (100)"),
            ("retention_only_tasks", "Retention (400)"),
            ("composed_all_tasks", "All (500)"),
        ):
            suffix = (
                "* composed"
                if method.get("retention_tasks_composed_from_exact_base_route", False)
                and stratum != "target_tasks"
                else ""
            )
            rows.append((f"α={method['alpha']:g} · {label}{suffix}", comparison[stratum]["combined"]))
    _diverging_rows(
        ax,
        rows,
        title="D. Routed wins and losses vs global continued BC",
        positive_label="Routed-only successes",
        negative_label="Global-BC-only successes",
    )


def _plot_offline_alpha(ax, summary: Mapping[str, Any]) -> None:
    rows = summary["offline_alpha_evidence"]["rows"]
    alpha = np.asarray([row["alpha"] for row in rows], dtype=float)
    for field, label, color, marker in (
        ("task0_l1", "Task 0", COLORS["baseline"], "o"),
        ("task6_l1", "Task 6", COLORS["global_bc"], "s"),
        ("macro_l1", "Equal-task macro", COLORS["routed_0"], "D"),
    ):
        ax.plot(alpha, [row[field] for row in rows], marker=marker, color=color, linewidth=2, label=label)
    selected = float(summary["offline_alpha_evidence"]["selected_alpha"])
    ax.axvline(selected, color=COLORS["gate"], linestyle="--", linewidth=1.8)
    selected_row = next(row for row in rows if row["alpha"] == selected)
    ax.text(
        selected + 0.015,
        max(row["task6_l1"] for row in rows),
        f"selected α={selected:g}\n{100 * selected_row['full_gain_retained']:.1f}% of full gain",
        color=COLORS["gate"],
        fontsize=9,
        fontweight="bold",
        va="top",
    )
    ax.set_xlabel("Materialized action-head interpolation α")
    ax.set_ylabel("Held-out masked action L1 (lower is better)")
    ax.set_title("E. Offline-only alpha selection", loc="left", fontsize=14)
    _grid(ax, "both")
    ax.legend(loc="best", fontsize=8.3)


def _plot_verdicts(ax, summary: Mapping[str, Any]) -> None:
    ax.set_title("F. Result status and scope", loc="left", fontsize=14)
    ax.set_axis_off()
    y = 0.88
    for key, gates in summary["gates"].items():
        method = summary["methods"][key]
        decision = gates["overall_decision"]
        screen = gates["screen"]["verdict"]
        target = gates["target_full"]["verdict"]
        retention = gates["composed_retention"]["verdict"]
        color = COLORS["fixed"] if decision == "ACCEPT" else COLORS["regressed"]
        if decision == "CONDITIONAL":
            color = COLORS["gate"]
        ax.text(
            0.02,
            y,
            f"{method['label']} — {method['selection_role']}",
            fontsize=12.5,
            fontweight="bold",
            color=COLORS["text"],
        )
        ax.text(
            0.02,
            y - 0.10,
            f"{decision}  ·  Screen {screen}  ·  target gate {target}  ·  retention {retention}",
            fontsize=10.5,
            color=color,
            fontweight="bold",
        )
        target_comparison = summary["comparisons"][f"{key}_vs_baseline"]["target_tasks"]["combined"]
        global_comparison = summary["comparisons"][f"{key}_vs_global_bc"]["target_tasks"]["combined"]
        best = summary["best_observed_full_suite"]
        best_text = (
            f"  Best observed: {best['successes']}/{best['episodes']}."
            if best["method_key"] == key
            else ""
        )
        ax.text(
            0.02,
            y - 0.19,
            (
                f"Target vs base: {target_comparison['fixed_count']} fixes, "
                f"{target_comparison['regressed_count']} regressions, net {target_comparison['net']:+d}.  "
                f"Target net vs global BC: {global_comparison['net']:+d}.{best_text}"
            ),
            fontsize=9.4,
            color=COLORS["muted"],
        )
        y -= 0.30
    composed_labels = [
        method["label"]
        for method in summary["methods"].values()
        if method.get("retention_tasks_composed_from_exact_base_route", False)
    ]
    measured_labels = [
        method["label"]
        for method in summary["methods"].values()
        if method.get("retention_tasks_measured", False)
    ]
    scope_lines = []
    diagnostic = summary.get("parity_repeat_diagnostic")
    if diagnostic is not None:
        base = diagnostic["arms"]["base"]
        routed = diagnostic["arms"]["routed"]
        steps = sorted(set(base["action_steps"] + routed["action_steps"]))
        step_text = str(steps[0]) if len(steps) == 1 else str(steps)
        scope_lines.append(
            f"Non-replacing T{diagnostic['task_id']} E{diagnostic['episode_id']} diagnostic: "
            f"base {base['successes']}/{base['trials']}, routed "
            f"{routed['successes']}/{routed['trials']}; {step_text} steps."
        )
    if measured_labels:
        scope_lines.append(f"Measured target+off-scope splits: {', '.join(measured_labels)}.")
    if composed_labels:
        scope_lines.append(f"* Composed from exact base route: {', '.join(composed_labels)}.")
    ax.text(0.02, 0.06, "\n".join(scope_lines), fontsize=9.2, color=COLORS["muted"], va="bottom")


def render_figure(
    output: Path,
    summary: Mapping[str, Any],
    *,
    title: str = "TurboVLA LIBERO-Long: routed action-head refinement",
) -> tuple[Path, Path]:
    _configure_style()
    fig = plt.figure(figsize=(17.5, 15.0), facecolor="white")
    grid = fig.add_gridspec(3, 2, height_ratios=(1.0, 1.35, 1.0), hspace=0.48, wspace=0.42)
    _plot_target_rates(fig.add_subplot(grid[0, 0]), summary)
    _plot_strata_rates(fig.add_subplot(grid[0, 1]), summary)
    _plot_vs_baseline(fig.add_subplot(grid[1, 0]), summary)
    _plot_vs_global(fig.add_subplot(grid[1, 1]), summary)
    _plot_offline_alpha(fig.add_subplot(grid[2, 0]), summary)
    _plot_verdicts(fig.add_subplot(grid[2, 1]), summary)

    fig.suptitle(title, fontsize=20, fontweight="bold", y=0.988)
    composed_labels = [
        method["label"]
        for method in summary["methods"].values()
        if method.get("retention_tasks_composed_from_exact_base_route", False)
    ]
    fig.text(
        0.5,
        0.963,
        (
            "Exact H12 pairing · target tasks 0/6 measured at 50 episodes each · "
            "normal task instruction · no phase switching"
        ),
        ha="center",
        fontsize=11.1,
        color="#555B65",
    )
    fig.text(
        0.5,
        0.012,
        (
            (
                f"Caveat: retention/all-suite values for {', '.join(composed_labels)} are composed, not measured. "
                if composed_labels
                else ""
            )
            + "Offline direct-state L1 is selection evidence, not on-policy proof."
        ),
        ha="center",
        fontsize=9.5,
        color=COLORS["muted"],
    )
    fig.subplots_adjust(left=0.08, right=0.985, top=0.925, bottom=0.075)
    output = Path(output)
    png_path = output.with_suffix(".png")
    svg_path = output.with_suffix(".svg")
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=180, bbox_inches="tight", facecolor="white")
    fig.savefig(svg_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return png_path, svg_path


def write_outputs(
    output: Path,
    summary: Mapping[str, Any],
    *,
    title: str = "TurboVLA LIBERO-Long: routed action-head refinement",
) -> tuple[Path, Path, Path, Path]:
    png_path, svg_path = render_figure(output, summary, title=title)
    report_json = png_path.with_suffix(".report.json")
    report_markdown = png_path.with_suffix(".report.md")
    report_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    report_markdown.write_text(summary_to_markdown(summary), encoding="utf-8")
    return png_path, svg_path, report_json, report_markdown


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    routed_paths = _parse_bindings(args.routed_json, "--routed-json")
    smoke_paths = _parse_bindings(args.routed_smoke_json, "--routed-smoke-json")
    offscope_paths = _parse_bindings(args.routed_offscope_json, "--routed-offscope-json")
    repeat_paths = _parse_repeat_bindings(args.parity_repeat_json)
    baseline = load_baseline(Path(args.baseline_log), Path(args.baseline_json))
    global_bc = load_run(Path(args.global_bc_json), "Global continued BC")
    routed = {
        alpha: load_run(path, f"Routed α={alpha:g}")
        for alpha, path in routed_paths.items()
    }
    smokes = {
        alpha: load_run(path, f"Routed α={alpha:g} off-scope smoke")
        for alpha, path in smoke_paths.items()
    }
    offscope = {
        alpha: load_run(path, f"Routed α={alpha:g} measured off-scope")
        for alpha, path in offscope_paths.items()
    }
    summary = build_summary(baseline, global_bc, routed, smokes, offscope)
    if any(repeat_paths.values()):
        best_key = summary["best_observed_full_suite"]["method_key"]
        if not best_key.startswith("routed_"):
            raise ValueError("parity repeats require a fully measured routed arm")
        diagnostic = summarize_parity_repeats(
            repeat_paths,
            baseline_ckpt_path=baseline.ckpt_path,
            routed_ckpt_path=summary["methods"][best_key]["ckpt_path"],
        )
        summary["parity_repeat_diagnostic"] = diagnostic
        summary["caveats"].append(diagnostic["interpretation"])
    for path in write_outputs(Path(args.output), summary, title=args.title):
        print(f"Saved routed action-head report: {path}")


if __name__ == "__main__":
    main()
