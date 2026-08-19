#!/usr/bin/env python3
"""Visualize learned closed-loop subgoal-phase telemetry on an enriched screen."""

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
from matplotlib.lines import Line2D  # noqa: E402


BASELINE_PATTERN = re.compile(r"task=(\d+) episode=(\d+) success=(True|False)")
CATEGORY_ORDER = (
    "false_early",
    "valid_success",
    "valid_failure",
    "reached_missed",
    "no_reach_no_switch",
)
CATEGORY_LABELS = {
    "false_early": "False-early switch",
    "valid_success": "Valid switch + success",
    "valid_failure": "Valid switch + failure",
    "reached_missed": "Reached first; no switch",
    "no_reach_no_switch": "No reach; no switch",
}
CATEGORY_COLORS = {
    "false_early": "#D64F4F",
    "valid_success": "#2E9D64",
    "valid_failure": "#E9A23B",
    "reached_missed": "#4C78A8",
    "no_reach_no_switch": "#A7ADB8",
}
TEXT = "#30343B"
MUTED = "#666B73"
GRID = "#E9EBEF"


@dataclass(frozen=True)
class OfflineSummary:
    first_auroc: float
    first_auprc: float
    threshold: float
    episodes: int
    early: int
    misses: int


@dataclass(frozen=True)
class TelemetryEpisode:
    episode_id: int
    success: bool
    first_reached_step: int | None
    phase_switch_step: int | None
    category: str
    switch_delay_actions: int | None


@dataclass(frozen=True)
class TaskTelemetry:
    task_id: int
    first_predicate: str
    episodes: tuple[TelemetryEpisode, ...]
    source: str


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--learned-training-json", required=True)
    parser.add_argument("--baseline-log", required=True)
    parser.add_argument(
        "--learned-rollout-json",
        action="append",
        required=True,
        metavar="PATH",
        help="Repeat for each learned closed-loop rollout JSON.",
    )
    parser.add_argument(
        "--output",
        default="outputs/evaluation/long_subgoal_tracker_phase_telemetry.png",
        help="Output stem or PNG path; a sibling SVG is always written.",
    )
    parser.add_argument(
        "--title",
        default="Attention-conditioned tracker: offline-to-closed-loop phase telemetry",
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


def _optional_step(value: Any, field: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field} must be a non-negative integer or null")
    return value


def classify_phase_episode(
    first_reached_step: int | None,
    phase_switch_step: int | None,
    success: bool,
) -> tuple[str, int | None]:
    """Return one mutually exclusive phase category and a valid-switch delay."""

    if phase_switch_step is not None and (
        first_reached_step is None or phase_switch_step < first_reached_step
    ):
        return "false_early", None
    if first_reached_step is None:
        return "no_reach_no_switch", None
    if phase_switch_step is None:
        return "reached_missed", None
    delay = phase_switch_step - first_reached_step
    return ("valid_success" if success else "valid_failure"), delay


def offline_summary_from_payload(payload: Mapping[str, Any]) -> OfflineSummary:
    best = _mapping(payload.get("best_validation"), "best_validation")
    first = _mapping(best.get("completion_first"), "best_validation.completion_first")
    timing = _mapping(
        best.get("first_subgoal_threshold"),
        "best_validation.first_subgoal_threshold",
    )
    summary = OfflineSummary(
        first_auroc=float(first["auroc"]),
        first_auprc=float(first["auprc"]),
        threshold=float(timing["threshold"]),
        episodes=int(timing["episodes"]),
        early=int(timing["early"]),
        misses=int(timing["misses"]),
    )
    if not all(
        math.isfinite(value) and 0.0 <= value <= 1.0
        for value in (summary.first_auroc, summary.first_auprc, summary.threshold)
    ):
        raise ValueError("offline AUROC, AUPRC, and threshold must be finite values in [0, 1]")
    if min(summary.episodes, summary.early, summary.misses) < 0:
        raise ValueError("offline timing counts must be non-negative")
    if summary.early + summary.misses > summary.episodes:
        raise ValueError("offline early + miss counts exceed episode count")
    return summary


def telemetry_runs_from_payload(
    payload: Mapping[str, Any],
    *,
    source: str = "<memory>",
) -> list[TaskTelemetry]:
    if payload.get("phase_source") != "learned":
        raise ValueError(f"{source} must be a learned phase-source rollout")
    if payload.get("phase_predicate_telemetry") is not True:
        raise ValueError(f"{source} must include phase predicate telemetry")
    if payload.get("predicate_telemetry_used_for_control") is not False:
        raise ValueError(f"{source} predicate telemetry must be observational, not control input")

    specs = _mapping(payload.get("subgoal_task_specs"), f"{source}.subgoal_task_specs")
    tasks = _sequence(payload.get("tasks"), f"{source}.tasks")
    runs: list[TaskTelemetry] = []
    for task_index, raw_task in enumerate(tasks):
        task = _mapping(raw_task, f"{source}.tasks[{task_index}]")
        task_id = int(task["task_id"])
        spec = _mapping(specs.get(str(task_id)), f"{source}.subgoal_task_specs[{task_id}]")
        predicate_names = _sequence(spec.get("predicate_names"), f"task {task_id} predicate_names")
        if len(predicate_names) < 2 or not all(isinstance(item, str) for item in predicate_names):
            raise ValueError(f"task {task_id} must declare at least two predicate names")
        first_predicate = str(predicate_names[0])
        rows = _sequence(task.get("episode_results"), f"task {task_id} episode_results")
        episodes: list[TelemetryEpisode] = []
        seen_ids: set[int] = set()
        for row_index, raw_row in enumerate(rows):
            row = _mapping(raw_row, f"task {task_id} episode_results[{row_index}]")
            episode_id = int(row["episode_idx"])
            if episode_id in seen_ids:
                raise ValueError(f"task {task_id} contains duplicate episode {episode_id}")
            seen_ids.add(episode_id)
            first_steps = _mapping(row.get("first_satisfied_step"), "first_satisfied_step")
            if first_predicate not in first_steps:
                raise ValueError(f"task {task_id} episode {episode_id} lacks {first_predicate!r} telemetry")
            first_reached = _optional_step(first_steps[first_predicate], "first_satisfied_step")
            phase_switch = _optional_step(row.get("phase_switch_step"), "phase_switch_step")
            success = bool(row["success"])
            category, delay = classify_phase_episode(first_reached, phase_switch, success)
            episodes.append(
                TelemetryEpisode(
                    episode_id=episode_id,
                    success=success,
                    first_reached_step=first_reached,
                    phase_switch_step=phase_switch,
                    category=category,
                    switch_delay_actions=delay,
                )
            )
        if not episodes:
            raise ValueError(f"task {task_id} has no episode telemetry")
        if "episodes" in task and int(task["episodes"]) != len(episodes):
            raise ValueError(f"task {task_id} episode count does not match episode_results")
        if "successes" in task and int(task["successes"]) != sum(item.success for item in episodes):
            raise ValueError(f"task {task_id} success count does not match episode_results")
        runs.append(
            TaskTelemetry(
                task_id=task_id,
                first_predicate=first_predicate,
                episodes=tuple(sorted(episodes, key=lambda item: item.episode_id)),
                source=source,
            )
        )
    return runs


def load_telemetry_collection(paths: Sequence[Path]) -> dict[int, TaskTelemetry]:
    collection: dict[int, TaskTelemetry] = {}
    for path in paths:
        for run in telemetry_runs_from_payload(_read_json(path), source=str(path)):
            if run.task_id in collection:
                raise ValueError(f"duplicate learned telemetry for task {run.task_id}")
            collection[run.task_id] = run
    if not collection:
        raise ValueError("no learned telemetry runs were loaded")
    return collection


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
        raise ValueError("baseline log contains no episode outcomes")
    return outcomes


def cohort_composition(
    runs: Mapping[int, TaskTelemetry],
    baseline: Mapping[int, Mapping[int, bool]],
) -> tuple[int, int]:
    failures = 0
    sentinels = 0
    for task_id, run in runs.items():
        if task_id not in baseline:
            raise ValueError(f"baseline lacks task {task_id}")
        for episode in run.episodes:
            if episode.episode_id not in baseline[task_id]:
                raise ValueError(f"baseline lacks task={task_id} episode={episode.episode_id}")
            if baseline[task_id][episode.episode_id]:
                sentinels += 1
            else:
                failures += 1
    return failures, sentinels


def category_counts(run: TaskTelemetry) -> Counter[str]:
    counts = Counter(episode.category for episode in run.episodes)
    unknown = set(counts) - set(CATEGORY_ORDER)
    if unknown:
        raise ValueError(f"unknown telemetry categories: {sorted(unknown)}")
    return counts


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.titleweight": "bold",
            "axes.labelcolor": TEXT,
            "axes.edgecolor": "#D2D6DC",
            "xtick.color": "#4D5158",
            "ytick.color": "#4D5158",
            "legend.frameon": False,
        }
    )


def render_phase_telemetry_figure(
    output: Path,
    offline: OfflineSummary,
    runs: Mapping[int, TaskTelemetry],
    baseline: Mapping[int, Mapping[int, bool]],
    *,
    title: str = "Attention-conditioned tracker: offline-to-closed-loop phase telemetry",
) -> tuple[Path, Path]:
    if not runs:
        raise ValueError("at least one task telemetry run is required")
    task_ids = tuple(sorted(runs))
    failures, sentinels = cohort_composition(runs, baseline)
    total_episodes = sum(len(runs[task_id].episodes) for task_id in task_ids)
    false_early_total = sum(category_counts(runs[task_id])["false_early"] for task_id in task_ids)

    _configure_style()
    fig, (ax_categories, ax_delay) = plt.subplots(1, 2, figsize=(13.2, 6.1), facecolor="white")
    y = np.arange(len(task_ids), dtype=float)

    left = np.zeros(len(task_ids), dtype=float)
    for category in CATEGORY_ORDER:
        values = np.asarray([category_counts(runs[task_id])[category] for task_id in task_ids], dtype=float)
        bars = ax_categories.barh(
            y,
            values,
            left=left,
            height=0.56,
            color=CATEGORY_COLORS[category],
            edgecolor="white",
            linewidth=1,
            label=CATEGORY_LABELS[category],
            zorder=3,
        )
        for bar, value in zip(bars, values):
            if value:
                ax_categories.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_y() + bar.get_height() / 2,
                    str(int(value)),
                    ha="center",
                    va="center",
                    color="white" if category != "no_reach_no_switch" else TEXT,
                    fontsize=9,
                    fontweight="bold",
                )
        left += values
    ax_categories.set_yticks(
        y,
        [f"Task {task_id}  (n={len(runs[task_id].episodes)})" for task_id in task_ids],
    )
    ax_categories.invert_yaxis()
    ax_categories.set_xlabel("Episodes")
    ax_categories.set_title("A. Learned closed-loop phase outcomes", loc="left", fontsize=14)
    ax_categories.grid(axis="x", color=GRID, linewidth=1)
    ax_categories.set_axisbelow(True)
    ax_categories.set_xlim(0, max(left) + 1)
    ax_categories.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=8.5)

    valid_delays: list[list[int]] = []
    for task_id in task_ids:
        valid = [
            episode
            for episode in runs[task_id].episodes
            if episode.category in {"valid_success", "valid_failure"}
        ]
        delays = [int(episode.switch_delay_actions) for episode in valid if episode.switch_delay_actions is not None]
        if not delays:
            raise ValueError(f"task {task_id} has no valid-switch delays")
        valid_delays.append(delays)
    positions = np.arange(len(task_ids), dtype=float)
    ax_delay.boxplot(
        valid_delays,
        orientation="horizontal",
        positions=positions,
        widths=0.42,
        showfliers=False,
        patch_artist=True,
        boxprops={"facecolor": "#E8F2EF", "edgecolor": "#5A7770", "linewidth": 1.2},
        whiskerprops={"color": "#5A7770", "linewidth": 1.2},
        capprops={"color": "#5A7770", "linewidth": 1.2},
        medianprops={"color": TEXT, "linewidth": 2},
    )
    for task_position, task_id in enumerate(task_ids):
        valid = [
            episode
            for episode in runs[task_id].episodes
            if episode.category in {"valid_success", "valid_failure"}
        ]
        valid = sorted(valid, key=lambda episode: (int(episode.switch_delay_actions), episode.episode_id))
        jitter = np.linspace(-0.12, 0.12, num=len(valid)) if len(valid) > 1 else np.asarray([0.0])
        for offset, episode in zip(jitter, valid):
            ax_delay.scatter(
                int(episode.switch_delay_actions),
                task_position + offset,
                s=38,
                marker="o" if episode.success else "X",
                color=CATEGORY_COLORS["valid_success" if episode.success else "valid_failure"],
                edgecolor="white",
                linewidth=0.7,
                zorder=4,
            )
        delays = np.asarray([int(episode.switch_delay_actions) for episode in valid], dtype=float)
        ax_delay.text(
            float(np.max(delays)) + 2,
            task_position,
            f"median {np.median(delays):g}; range {int(np.min(delays))}–{int(np.max(delays))}",
            va="center",
            fontsize=8.7,
            color=MUTED,
        )
    max_delay = max(max(values) for values in valid_delays)
    ax_delay.axvline(0, color="#777D86", linestyle="--", linewidth=1)
    ax_delay.set_xlim(-2, max_delay + 25)
    ax_delay.set_yticks(
        positions,
        [f"Task {task_id}  (valid n={len(valid_delays[index])})" for index, task_id in enumerate(task_ids)],
    )
    ax_delay.invert_yaxis()
    ax_delay.set_xlabel("Switch delay after first-predicate reach (action steps)")
    ax_delay.set_title("B. Valid-switch delay distribution", loc="left", fontsize=14)
    ax_delay.grid(axis="x", color=GRID, linewidth=1)
    ax_delay.set_axisbelow(True)
    ax_delay.legend(
        handles=[
            Line2D([0], [0], marker="o", linestyle="", color=CATEGORY_COLORS["valid_success"], label="Success"),
            Line2D([0], [0], marker="X", linestyle="", color=CATEGORY_COLORS["valid_failure"], label="Failure"),
        ],
        loc="lower right",
        fontsize=8.5,
    )

    per_task_false = "; ".join(
        f"T{task_id} {category_counts(runs[task_id])['false_early']}/{len(runs[task_id].episodes)}"
        for task_id in task_ids
    )
    fig.suptitle(title, fontsize=18.5, fontweight="bold", y=0.975)
    fig.text(
        0.5,
        0.915,
        f"Offline validation: AUROC {offline.first_auroc:.3f}, AUPRC {offline.first_auprc:.3f}, "
        f"early {offline.early}/{offline.episodes}, missed {offline.misses}/{offline.episodes}.  "
        f"Closed loop: false-early {false_early_total}/{total_episodes} ({per_task_false}).",
        ha="center",
        fontsize=10.5,
        color=MUTED,
    )
    fig.text(
        0.5,
        0.02,
        f"Enriched cohort: {failures} baseline failures + {sentinels} sentinels; not a full-task estimate. "
        "Predicate telemetry is observational for learned control. Main-figure oracle phase is simulator-driven "
        "and diagnostic only.",
        ha="center",
        fontsize=9.1,
        color=MUTED,
    )
    fig.subplots_adjust(left=0.085, right=0.985, top=0.84, bottom=0.24, wspace=0.32)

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
    offline = offline_summary_from_payload(_read_json(Path(args.learned_training_json)))
    runs = load_telemetry_collection([Path(value) for value in args.learned_rollout_json])
    baseline_path = Path(args.baseline_log)
    if not baseline_path.is_file():
        raise FileNotFoundError(baseline_path)
    baseline = baseline_outcomes_from_text(baseline_path.read_text(encoding="utf-8"))
    png_path, svg_path = render_phase_telemetry_figure(
        Path(args.output),
        offline,
        runs,
        baseline,
        title=args.title,
    )
    print(f"Saved phase telemetry visualization: {png_path}")
    print(f"Saved phase telemetry visualization: {svg_path}")


if __name__ == "__main__":
    main()
