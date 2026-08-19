#!/usr/bin/env python3
"""Visualize offline and matched online results for the TurboVLA subgoal tracker."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


EPISODE_PATTERN = re.compile(r"task=(\d+) episode=(\d+) success=(True|False)")

METHOD_ORDER = ("baseline", "control", "learned", "oracle")
METHOD_LABELS = {
    "baseline": "H12 baseline",
    "control": "Continued BC",
    "learned": "Learned tracker",
    "oracle": "Learned + oracle phase (diagnostic)",
}
COLORS = {
    "baseline": "#4C78A8",
    "control": "#8D99AE",
    "learned": "#2A9D8F",
    "oracle": "#E07A5F",
    "fixed": "#2E9D64",
    "regressed": "#D64F4F",
    "grid": "#E9EBEF",
    "text": "#30343B",
    "muted": "#666B73",
}
STATUS_ORDER = ("on_time", "delayed", "early", "miss", "no_transition")
STATUS_LABELS = {
    "on_time": "On time",
    "delayed": "Delayed",
    "early": "Early",
    "miss": "Missed",
    "no_transition": "No GT transition",
}
STATUS_COLORS = {
    "on_time": "#2E9D64",
    "delayed": "#4C78A8",
    "early": "#D64F4F",
    "miss": "#E9A23B",
    "no_transition": "#B8BDC7",
}


@dataclass(frozen=True)
class TrainingRun:
    label: str
    arm: str
    steps: tuple[int, ...]
    action_l1: tuple[float, ...]
    first_auroc: tuple[float, ...]
    first_auprc: tuple[float, ...]
    best_step: int
    threshold: float
    status_counts: dict[int, dict[str, int]]


@dataclass(frozen=True)
class RolloutRun:
    method: str
    task_id: int
    outcomes: dict[int, bool]
    source: str


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--learned-training-json", required=True)
    parser.add_argument("--control-training-json", required=True)
    parser.add_argument(
        "--baseline-log",
        default="outputs/evaluation/long_50trials_mj332.log",
        help="Exact H12 baseline log containing task/episode success lines.",
    )
    rollout_help = "Repeatable TASK_ID=PATH binding; PATH alone also loads all tasks in that JSON."
    parser.add_argument(
        "--control-rollout-json",
        "--control-rollout",
        action="append",
        default=[],
        metavar="[TASK_ID=]PATH",
        help=rollout_help,
    )
    parser.add_argument(
        "--learned-rollout-json",
        "--learned-rollout",
        action="append",
        default=[],
        metavar="[TASK_ID=]PATH",
        help=rollout_help,
    )
    parser.add_argument(
        "--oracle-rollout-json",
        "--oracle-rollout",
        action="append",
        default=[],
        metavar="[TASK_ID=]PATH",
        help=rollout_help,
    )
    parser.add_argument(
        "--output",
        default="outputs/evaluation/long_subgoal_tracker_summary.png",
        help="Output stem or PNG path; a sibling SVG is always written.",
    )
    parser.add_argument(
        "--title",
        default="TurboVLA LIBERO-Long: learned subgoal tracking",
    )
    return parser.parse_args(argv)


def _read_json(path: Path) -> Mapping[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"{path} must contain a JSON object")
    return payload


def _as_mapping(value: Any, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{field} must be an object")
    return value


def _as_sequence(value: Any, field: str) -> Sequence[Any]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"{field} must be an array")
    return value


def _bounded_metric(value: Any, field: str) -> float:
    metric = float(value)
    if math.isfinite(metric) and not 0.0 <= metric <= 1.0:
        raise ValueError(f"{field} must be in [0, 1] or NaN, got {metric}")
    if math.isinf(metric):
        raise ValueError(f"{field} cannot be infinite")
    return metric


def training_run_from_payload(
    payload: Mapping[str, Any],
    label: str,
    *,
    expected_arm: str | None = None,
) -> TrainingRun:
    """Validate the current ``train_subgoal.py`` report schema."""

    args = _as_mapping(payload.get("args", {}), "args")
    arm = str(args.get("arm", ""))
    if expected_arm is not None and arm != expected_arm:
        raise ValueError(f"{label} training report expected arm {expected_arm!r}, got {arm!r}")

    history = _as_sequence(payload.get("history"), "history")
    if not history:
        raise ValueError(f"{label} training history is empty")
    steps: list[int] = []
    action_l1: list[float] = []
    first_auroc: list[float] = []
    first_auprc: list[float] = []
    for index, raw_row in enumerate(history):
        row = _as_mapping(raw_row, f"history[{index}]")
        step = int(row["step"])
        if steps and step <= steps[-1]:
            raise ValueError(f"{label} history steps must be strictly increasing")
        action = float(row["action_l1"])
        if not math.isfinite(action) or action < 0.0:
            raise ValueError(f"history[{index}].action_l1 must be finite and non-negative")
        first = _as_mapping(row.get("completion_first"), f"history[{index}].completion_first")
        steps.append(step)
        action_l1.append(action)
        first_auroc.append(_bounded_metric(first.get("auroc"), f"history[{index}].completion_first.auroc"))
        first_auprc.append(_bounded_metric(first.get("auprc"), f"history[{index}].completion_first.auprc"))

    best_step = int(payload["best_step"])
    if best_step not in steps:
        raise ValueError(f"{label} best_step={best_step} does not appear in history")
    best = _as_mapping(payload.get("best_validation"), "best_validation")
    selected = _as_mapping(best.get("first_subgoal_threshold"), "best_validation.first_subgoal_threshold")
    threshold = float(selected["threshold"])
    if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError(f"selected threshold must be finite and in [0, 1], got {threshold}")

    per_episode = _as_sequence(selected.get("per_episode"), "first_subgoal_threshold.per_episode")
    status_by_task: dict[int, Counter[str]] = {}
    seen_episodes: set[tuple[int, int]] = set()
    for index, raw_episode in enumerate(per_episode):
        episode = _as_mapping(raw_episode, f"first_subgoal_threshold.per_episode[{index}]")
        task_id = int(episode["task_id"])
        demo_id = int(episode["demo_id"])
        key = (task_id, demo_id)
        if key in seen_episodes:
            raise ValueError(f"duplicate validation episode {key}")
        seen_episodes.add(key)
        status = str(episode["status"])
        if status not in STATUS_ORDER:
            raise ValueError(f"unknown threshold status {status!r} for episode {key}")
        status_by_task.setdefault(task_id, Counter())[status] += 1
    declared_episodes = selected.get("episodes")
    if declared_episodes is not None and int(declared_episodes) != len(per_episode):
        raise ValueError(
            "first_subgoal_threshold.episodes does not match the number of per_episode records"
        )

    normalized_counts = {
        task_id: {status: int(counts.get(status, 0)) for status in STATUS_ORDER}
        for task_id, counts in sorted(status_by_task.items())
    }
    return TrainingRun(
        label=label,
        arm=arm,
        steps=tuple(steps),
        action_l1=tuple(action_l1),
        first_auroc=tuple(first_auroc),
        first_auprc=tuple(first_auprc),
        best_step=best_step,
        threshold=threshold,
        status_counts=normalized_counts,
    )


def load_training_run(path: Path, label: str, *, expected_arm: str) -> TrainingRun:
    return training_run_from_payload(_read_json(path), label, expected_arm=expected_arm)


def baseline_outcomes_from_text(text: str) -> dict[int, dict[int, bool]]:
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


def load_baseline_log(path: Path) -> dict[int, dict[int, bool]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return baseline_outcomes_from_text(path.read_text(encoding="utf-8"))


def rollout_runs_from_payload(
    payload: Mapping[str, Any],
    method: str,
    *,
    source: str = "<memory>",
    expected_task_id: int | None = None,
) -> list[RolloutRun]:
    if method not in {"control", "learned", "oracle"}:
        raise ValueError(f"unknown rollout method {method!r}")
    tasks = _as_sequence(payload.get("tasks"), f"{source}.tasks")
    runs: list[RolloutRun] = []
    for index, raw_task in enumerate(tasks):
        task = _as_mapping(raw_task, f"{source}.tasks[{index}]")
        task_id = int(task["task_id"])
        if expected_task_id is not None and task_id != expected_task_id:
            continue
        episode_rows = _as_sequence(task.get("episode_results"), f"{source}.tasks[{index}].episode_results")
        outcomes: dict[int, bool] = {}
        for row_index, raw_episode in enumerate(episode_rows):
            episode = _as_mapping(raw_episode, f"{source}.tasks[{index}].episode_results[{row_index}]")
            episode_id = int(episode["episode_idx"])
            if episode_id in outcomes:
                raise ValueError(f"{source} task {task_id} contains duplicate episode {episode_id}")
            outcomes[episode_id] = bool(episode["success"])
        if not outcomes:
            raise ValueError(f"{source} task {task_id} has no episode_results")
        if "episodes" in task and int(task["episodes"]) != len(outcomes):
            raise ValueError(f"{source} task {task_id} episode count does not match episode_results")
        successes = sum(outcomes.values())
        if "successes" in task and int(task["successes"]) != successes:
            raise ValueError(f"{source} task {task_id} success count does not match episode_results")
        runs.append(RolloutRun(method=method, task_id=task_id, outcomes=outcomes, source=source))
    if expected_task_id is not None and not runs:
        raise ValueError(f"{source} does not contain requested task {expected_task_id}")
    return runs


def parse_rollout_binding(value: str) -> tuple[int | None, Path]:
    task_text, separator, path_text = str(value).partition("=")
    if not separator:
        return None, Path(value)
    if not task_text or not path_text:
        raise ValueError(f"invalid rollout binding {value!r}; expected TASK_ID=PATH")
    try:
        task_id = int(task_text)
    except ValueError as exc:
        raise ValueError(f"invalid task id in rollout binding {value!r}") from exc
    if task_id < 0:
        raise ValueError(f"rollout task id must be non-negative, got {task_id}")
    return task_id, Path(path_text)


def load_rollout_collection(values: Sequence[str], method: str) -> dict[int, RolloutRun]:
    collection: dict[int, RolloutRun] = {}
    for value in values:
        expected_task_id, path = parse_rollout_binding(value)
        payload = _read_json(path)
        for run in rollout_runs_from_payload(
            payload,
            method,
            source=str(path),
            expected_task_id=expected_task_id,
        ):
            if run.task_id in collection:
                raise ValueError(f"duplicate {method} rollout for task {run.task_id}")
            collection[run.task_id] = run
    return collection


def shared_matched_episode_ids(
    baseline: Mapping[int, bool],
    candidates: Mapping[str, Mapping[int, bool]],
) -> tuple[int, ...]:
    """Return exact IDs shared by the baseline and every available candidate."""

    if not baseline:
        raise ValueError("baseline outcomes are empty")
    baseline_ids = set(baseline)
    shared = set(baseline_ids)
    for label, outcomes in candidates.items():
        if not outcomes:
            raise ValueError(f"{label} outcomes are empty")
        missing = set(outcomes) - baseline_ids
        if missing:
            raise ValueError(f"{label} has episode IDs absent from the exact baseline: {sorted(missing)}")
        shared.intersection_update(outcomes)
    if not shared:
        raise ValueError("available rollout methods have no shared matched episode IDs")
    return tuple(sorted(shared))


def paired_flip_counts(
    baseline: Mapping[int, bool],
    candidate: Mapping[int, bool],
    episode_ids: Sequence[int],
) -> dict[str, tuple[int, ...]]:
    ids = tuple(int(item) for item in episode_ids)
    missing_baseline = [item for item in ids if item not in baseline]
    missing_candidate = [item for item in ids if item not in candidate]
    if missing_baseline or missing_candidate:
        raise ValueError(
            f"paired comparison is missing IDs: baseline={missing_baseline}, candidate={missing_candidate}"
        )
    return {
        "fixed": tuple(item for item in ids if not baseline[item] and candidate[item]),
        "regressed": tuple(item for item in ids if baseline[item] and not candidate[item]),
        "stable_success": tuple(item for item in ids if baseline[item] and candidate[item]),
        "stable_failure": tuple(item for item in ids if not baseline[item] and not candidate[item]),
    }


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


def _grid(ax, axis: str = "both") -> None:
    ax.grid(axis=axis, color=COLORS["grid"], linewidth=1)
    ax.set_axisbelow(True)


def _plot_action_curves(ax, runs: Sequence[TrainingRun]) -> None:
    for run, method in zip(runs, ("control", "learned")):
        color = COLORS[method]
        ax.plot(
            run.steps,
            run.action_l1,
            color=color,
            marker="o",
            markersize=4.5,
            linewidth=2.2,
            label=run.label,
        )
        best_index = run.steps.index(run.best_step)
        ax.scatter(
            [run.best_step],
            [run.action_l1[best_index]],
            s=68,
            facecolor="white",
            edgecolor=color,
            linewidth=2.2,
            zorder=4,
        )
    ax.set_xlabel("Training step")
    ax.set_ylabel("Validation action L1 ↓")
    ax.set_title("A. Offline action reconstruction", loc="left", fontsize=14.5)
    _grid(ax)
    ax.legend(loc="best")


def _plot_completion_curves(ax, runs: Sequence[TrainingRun]) -> None:
    for run, method in zip(runs, ("control", "learned")):
        color = COLORS[method]
        ax.plot(
            run.steps,
            run.first_auroc,
            color=color,
            marker="o",
            markersize=4,
            linewidth=2.1,
            label=f"{run.label} · AUROC",
        )
        ax.plot(
            run.steps,
            run.first_auprc,
            color=color,
            linestyle="--",
            marker="s",
            markersize=3.5,
            linewidth=1.9,
            label=f"{run.label} · AUPRC",
        )
    ax.set_ylim(0.0, 1.03)
    ax.set_xlabel("Training step")
    ax.set_ylabel("First-query score ↑")
    ax.set_title("B. Offline first-subgoal discrimination", loc="left", fontsize=14.5)
    _grid(ax)
    ax.legend(loc="lower right", fontsize=8.5, ncol=2)


def _plot_threshold_statuses(ax, runs: Sequence[TrainingRun]) -> None:
    rows: list[tuple[str, dict[str, int]]] = []
    for run in runs:
        for task_id, counts in sorted(run.status_counts.items()):
            rows.append((f"{run.label} · Task {task_id} · τ={run.threshold:.2f}", counts))
    if not rows:
        ax.text(0.5, 0.5, "No selected-threshold episode records", ha="center", va="center")
        ax.set_axis_off()
        return

    y = np.arange(len(rows))
    left = np.zeros(len(rows), dtype=float)
    for status in STATUS_ORDER:
        values = np.asarray([counts.get(status, 0) for _, counts in rows], dtype=float)
        ax.barh(
            y,
            values,
            left=left,
            height=0.62,
            color=STATUS_COLORS[status],
            edgecolor="white",
            linewidth=0.8,
            label=STATUS_LABELS[status],
        )
        for row_index, (value, start) in enumerate(zip(values, left)):
            if value:
                text_color = COLORS["text"] if status == "no_transition" else "white"
                ax.text(
                    start + value / 2,
                    row_index,
                    str(int(value)),
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    fontweight="bold",
                    color=text_color,
                )
        left += values
    ax.set_xlim(0, max(left) * 1.03 if max(left) else 1)
    ax.set_yticks(y, [label for label, _ in rows])
    ax.invert_yaxis()
    ax.set_xlabel("Validation episodes")
    ax.set_title("C. Selected-threshold episode timing", loc="left", fontsize=14.5)
    _grid(ax, "x")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=3, fontsize=8.2)


def _target_task_ids(
    runs: Sequence[TrainingRun],
    baseline: Mapping[int, Mapping[int, bool]],
    rollouts: Mapping[str, Mapping[int, RolloutRun]],
) -> list[int]:
    task_ids = {task_id for run in runs for task_id in run.status_counts}
    task_ids.update(task_id for method_runs in rollouts.values() for task_id in method_runs)
    if not task_ids:
        task_ids.update(baseline)
    missing = task_ids - set(baseline)
    if missing:
        raise ValueError(f"exact baseline log is missing target tasks: {sorted(missing)}")
    return sorted(task_ids)


def _task_candidates(
    task_id: int,
    rollouts: Mapping[str, Mapping[int, RolloutRun]],
) -> dict[str, Mapping[int, bool]]:
    return {
        method: method_runs[task_id].outcomes
        for method, method_runs in rollouts.items()
        if task_id in method_runs
    }


def _plot_online_success(
    ax,
    task_ids: Sequence[int],
    baseline: Mapping[int, Mapping[int, bool]],
    rollouts: Mapping[str, Mapping[int, RolloutRun]],
) -> dict[int, tuple[int, ...]]:
    shared_by_task: dict[int, tuple[int, ...]] = {}
    available_methods = [
        method
        for method in METHOD_ORDER
        if method == "baseline" or any(task_id in rollouts.get(method, {}) for task_id in task_ids)
    ]
    offsets = {
        method: offset
        for method, offset in zip(
            available_methods,
            np.linspace(-0.30, 0.30, num=len(available_methods)) if len(available_methods) > 1 else [0.0],
        )
    }
    width = min(0.22, 0.72 / max(1, len(available_methods)))
    centers = np.arange(len(task_ids), dtype=float)
    legend_handles: dict[str, Any] = {}

    for task_position, task_id in enumerate(task_ids):
        candidates = _task_candidates(task_id, rollouts)
        shared = shared_matched_episode_ids(baseline[task_id], candidates)
        shared_by_task[task_id] = shared
        outcomes_by_method: dict[str, Mapping[int, bool]] = {"baseline": baseline[task_id], **candidates}
        for method in available_methods:
            outcomes = outcomes_by_method.get(method)
            if outcomes is None:
                continue
            successes = sum(bool(outcomes[episode_id]) for episode_id in shared)
            rate = 100.0 * successes / len(shared)
            bar = ax.bar(
                task_position + offsets[method],
                rate,
                width=width,
                color=COLORS[method],
                edgecolor="white",
                linewidth=1,
                hatch="///" if method == "oracle" else None,
                label=METHOD_LABELS[method],
                zorder=3,
            )[0]
            legend_handles.setdefault(method, bar)
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                rate + 1.4,
                f"{successes}/{len(shared)}",
                ha="center",
                va="bottom",
                fontsize=8.3,
                fontweight="bold",
                rotation=0 if len(available_methods) <= 3 else 28,
            )
    ax.set_ylim(0, 108)
    ax.set_xticks(
        centers,
        [f"Task {task_id}\nshared n={len(shared_by_task[task_id])}" for task_id in task_ids],
    )
    ax.set_ylabel("Success rate (%)")
    ax.set_title("D. Enriched matched-screen success", loc="left", fontsize=14.5)
    _grid(ax, "y")
    ax.legend(
        [legend_handles[method] for method in available_methods if method in legend_handles],
        [METHOD_LABELS[method] for method in available_methods if method in legend_handles],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.29),
        ncol=2,
        fontsize=8.5,
    )
    if all(not _task_candidates(task_id, rollouts) for task_id in task_ids):
        ax.text(
            0.99,
            0.96,
            "New control / learned / oracle rollouts pending",
            transform=ax.transAxes,
            ha="right",
            va="top",
            color=COLORS["muted"],
            fontsize=9,
        )
    return shared_by_task


def _plot_paired_flips(
    ax,
    task_ids: Sequence[int],
    baseline: Mapping[int, Mapping[int, bool]],
    rollouts: Mapping[str, Mapping[int, RolloutRun]],
    shared_by_task: Mapping[int, Sequence[int]],
) -> None:
    rows: list[tuple[str, dict[str, tuple[int, ...]], int]] = []
    for task_id in task_ids:
        for method in ("control", "learned", "oracle"):
            run = rollouts.get(method, {}).get(task_id)
            if run is None:
                continue
            shared = shared_by_task[task_id]
            rows.append(
                (
                    f"Task {task_id} · {METHOD_LABELS[method]} · matched n={len(shared)}",
                    paired_flip_counts(baseline[task_id], run.outcomes, shared),
                    len(shared),
                )
            )
    ax.set_title("E. Paired outcome flips vs exact H12 baseline", loc="left", fontsize=14.5)
    if not rows:
        ax.text(
            0.5,
            0.54,
            "Awaiting matched rollout JSONs",
            ha="center",
            va="center",
            fontsize=13,
            fontweight="bold",
            color=COLORS["text"],
        )
        ax.text(
            0.5,
            0.37,
            "Pairing will use exact task/episode IDs from the baseline log.",
            ha="center",
            va="center",
            fontsize=10,
            color=COLORS["muted"],
        )
        ax.set_axis_off()
        return

    y = np.arange(len(rows))
    fixes = np.asarray([len(flips["fixed"]) for _, flips, _ in rows], dtype=float)
    regressions = -np.asarray([len(flips["regressed"]) for _, flips, _ in rows], dtype=float)
    ax.barh(y, fixes, color=COLORS["fixed"], height=0.62, label="Baseline failures fixed")
    ax.barh(y, regressions, color=COLORS["regressed"], height=0.62, label="Baseline successes regressed")
    for row_index, (fixed, regressed) in enumerate(zip(fixes, -regressions)):
        if fixed:
            ax.text(fixed + 0.18, row_index, f"+{int(fixed)}", va="center", color=COLORS["fixed"], fontweight="bold")
        if regressed:
            ax.text(
                -regressed - 0.18,
                row_index,
                f"−{int(regressed)}",
                ha="right",
                va="center",
                color=COLORS["regressed"],
                fontweight="bold",
            )
    bound = max(3.0, float(max(np.max(fixes), np.max(-regressions)) + 2.0))
    ax.set_xlim(-bound, bound)
    ax.axvline(0, color="#5B606A", linewidth=1)
    ax.set_yticks(y, [label for label, _, _ in rows])
    ax.invert_yaxis()
    ax.set_xlabel("Paired episode changes")
    _grid(ax, "x")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2, fontsize=8.5)


def render_tracker_figure(
    output: Path,
    control_training: TrainingRun,
    learned_training: TrainingRun,
    baseline: Mapping[int, Mapping[int, bool]],
    rollouts: Mapping[str, Mapping[int, RolloutRun]] | None = None,
    *,
    title: str = "TurboVLA LIBERO-Long: learned subgoal tracking",
) -> tuple[Path, Path]:
    """Render both PNG and SVG; candidate rollout mappings may be empty."""

    rollouts = {method: dict((rollouts or {}).get(method, {})) for method in ("control", "learned", "oracle")}
    training_runs = (control_training, learned_training)
    task_ids = _target_task_ids(training_runs, baseline, rollouts)
    if not task_ids:
        raise ValueError("no target tasks are available to plot")

    _configure_style()
    fig = plt.figure(figsize=(17.5, 13.2), facecolor="white")
    grid = fig.add_gridspec(3, 2, height_ratios=(1.0, 1.0, 0.82), hspace=0.50, wspace=0.30)
    ax_action = fig.add_subplot(grid[0, 0])
    ax_completion = fig.add_subplot(grid[0, 1])
    ax_status = fig.add_subplot(grid[1, 0])
    ax_success = fig.add_subplot(grid[1, 1])
    ax_pairs = fig.add_subplot(grid[2, :])

    _plot_action_curves(ax_action, training_runs)
    _plot_completion_curves(ax_completion, training_runs)
    _plot_threshold_statuses(ax_status, training_runs)
    shared_by_task = _plot_online_success(ax_success, task_ids, baseline, rollouts)
    _plot_paired_flips(ax_pairs, task_ids, baseline, rollouts, shared_by_task)

    fig.suptitle(title, fontsize=20, fontweight="bold", y=0.985)
    fig.text(
        0.5,
        0.955,
        "Offline validation uses frozen native-256 cached conditions; online panels use an enriched matched H12 "
        "cohort: 21 baseline failures + 16 sentinels (not a full-task estimate).",
        ha="center",
        fontsize=11.2,
        color="#555B65",
    )
    fig.text(
        0.5,
        0.015,
        "Caveat: offline features and predicate labels come from the audited direct-state cache, "
        "not closed-loop rollouts. "
        "Hatched arm = learned-conditioned checkpoint with simulator-predicate (oracle) phase switching; "
        "diagnostic only—not deployment evidence.",
        ha="center",
        fontsize=9.8,
        color=COLORS["muted"],
    )
    fig.subplots_adjust(left=0.08, right=0.98, top=0.915, bottom=0.085)

    output = Path(output)
    png_path = output.with_suffix(".png")
    svg_path = output.with_suffix(".svg")
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=180, bbox_inches="tight", facecolor="white")
    fig.savefig(svg_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return png_path, svg_path


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    control_training = load_training_run(
        Path(args.control_training_json),
        "Continued BC",
        expected_arm="continued_bc",
    )
    learned_training = load_training_run(
        Path(args.learned_training_json),
        "Learned tracker",
        expected_arm="learned_tracker",
    )
    baseline = load_baseline_log(Path(args.baseline_log))
    rollouts = {
        "control": load_rollout_collection(args.control_rollout_json, "control"),
        "learned": load_rollout_collection(args.learned_rollout_json, "learned"),
        "oracle": load_rollout_collection(args.oracle_rollout_json, "oracle"),
    }
    png_path, svg_path = render_tracker_figure(
        Path(args.output),
        control_training,
        learned_training,
        baseline,
        rollouts,
        title=args.title,
    )
    print(f"Saved tracker visualization: {png_path}")
    print(f"Saved tracker visualization: {svg_path}")


if __name__ == "__main__":
    main()
