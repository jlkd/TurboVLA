"""Visualize matched horizon and oracle-subgoal ablations for LIBERO-Long."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np


EPISODE_PATTERN = re.compile(r"task=(\d+) episode=(\d+) success=(True|False)")

COLORS = {
    "baseline": "#4C78A8",
    "horizon6": "#9AA0A6",
    "decomposed": "#E07A5F",
    "guided": "#2A9D8F",
    "fixed": "#2E9D64",
    "regressed": "#D64F4F",
    "never": "#B8BDC7",
    "switched_failed": "#E9A23B",
    "switched_succeeded": "#3A9D5D",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline-log",
        default="outputs/evaluation/long_50trials_mj332.log",
    )
    parser.add_argument(
        "--horizon6-log",
        default="outputs/evaluation/long_tasks0_6_horizon6_50trials_mj332.log",
    )
    parser.add_argument(
        "--task0-decomposed-json",
        default="outputs/evaluation/long_task0_oracle_subgoals_horizon12_50trials_mj332.json",
    )
    parser.add_argument(
        "--task0-guided-json",
        default="outputs/evaluation/long_task0_oracle_after_soup_horizon12_50trials_mj332.json",
    )
    parser.add_argument(
        "--task6-guided-json",
        default="outputs/evaluation/long_task6_oracle_after_mug_horizon12_50trials_mj332.json",
    )
    parser.add_argument(
        "--task6-baseline-video-dir",
        default="outputs/evaluation/visualizations_mujoco332/long_task6_horizon12_matched/long/libero_10",
    )
    parser.add_argument(
        "--task6-guided-video-dir",
        default="outputs/evaluation/visualizations_mujoco332/long_task6_oracle_after_mug_horizon12/long/libero_10",
    )
    parser.add_argument(
        "--output",
        default="outputs/evaluation/long_subgoal_ablation_summary.png",
    )
    parser.add_argument(
        "--paired-output",
        default="outputs/evaluation/long_task6_oracle_paired_examples.png",
    )
    return parser.parse_args()


def outcomes_from_log(path: Path, task_id: int) -> dict[int, bool]:
    outcomes = {
        int(episode): success == "True"
        for task, episode, success in EPISODE_PATTERN.findall(path.read_text(encoding="utf-8"))
        if int(task) == task_id
    }
    _validate_outcomes(outcomes, f"{path} task {task_id}")
    return outcomes


def episodes_from_json(path: Path) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    tasks = payload.get("tasks", [])
    if len(tasks) != 1:
        raise ValueError(f"expected exactly one task in {path}, found {len(tasks)}")
    episodes = tasks[0].get("episode_results", [])
    outcomes = {int(item["episode_idx"]): bool(item["success"]) for item in episodes}
    _validate_outcomes(outcomes, str(path))
    return episodes


def outcomes_from_episodes(episodes: list[dict]) -> dict[int, bool]:
    return {int(item["episode_idx"]): bool(item["success"]) for item in episodes}


def _validate_outcomes(outcomes: dict[int, bool], label: str) -> None:
    expected = set(range(50))
    if set(outcomes) != expected:
        missing = sorted(expected - set(outcomes))
        extra = sorted(set(outcomes) - expected)
        raise ValueError(f"{label} must contain episodes 0..49; missing={missing}, extra={extra}")


def paired_counts(reference: dict[int, bool], candidate: dict[int, bool]) -> dict[str, list[int]]:
    return {
        "fixed": [index for index in range(50) if not reference[index] and candidate[index]],
        "regressed": [index for index in range(50) if reference[index] and not candidate[index]],
        "stable_success": [index for index in range(50) if reference[index] and candidate[index]],
        "stable_failure": [index for index in range(50) if not reference[index] and not candidate[index]],
    }


def phase_counts(episodes: list[dict]) -> tuple[int, int, int]:
    switched = [item for item in episodes if item.get("phase_switch_step") is not None]
    switched_succeeded = sum(bool(item["success"]) for item in switched)
    switched_failed = len(switched) - switched_succeeded
    never_switched = len(episodes) - len(switched)
    return never_switched, switched_failed, switched_succeeded


def _label_bar(ax, bar, text: str, y_offset: float = 1.4) -> None:
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + y_offset,
        text,
        ha="center",
        va="bottom",
        fontsize=10,
        fontweight="bold",
    )


def plot_summary(
    output: Path,
    baseline: dict[int, dict[int, bool]],
    horizon6: dict[int, dict[int, bool]],
    oracle_episodes: dict[str, list[dict]],
) -> None:
    oracle_outcomes = {name: outcomes_from_episodes(items) for name, items in oracle_episodes.items()}

    success_rows = [
        ("H12\nbaseline", 0, baseline[0], COLORS["baseline"]),
        ("H6", 0, horizon6[0], COLORS["horizon6"]),
        ("Fully\ndecomposed", 0, oracle_outcomes["task0_decomposed"], COLORS["decomposed"]),
        ("Context\nguided", 0, oracle_outcomes["task0_guided"], COLORS["guided"]),
        ("H12\nbaseline", 6, baseline[6], COLORS["baseline"]),
        ("H6", 6, horizon6[6], COLORS["horizon6"]),
        ("Context\nguided", 6, oracle_outcomes["task6_guided"], COLORS["guided"]),
    ]
    positions = np.asarray([0, 1, 2, 3, 5, 6, 7], dtype=float)
    rates = np.asarray([100.0 * sum(row[2].values()) / 50 for row in success_rows])

    comparison_rows = [
        ("Task 0 · H6", paired_counts(baseline[0], horizon6[0])),
        ("Task 0 · fully decomposed", paired_counts(baseline[0], oracle_outcomes["task0_decomposed"])),
        ("Task 0 · context guided", paired_counts(baseline[0], oracle_outcomes["task0_guided"])),
        ("Task 6 · H6", paired_counts(baseline[6], horizon6[6])),
        ("Task 6 · context guided", paired_counts(baseline[6], oracle_outcomes["task6_guided"])),
    ]
    phase_rows = [
        ("Task 0 · fully decomposed", phase_counts(oracle_episodes["task0_decomposed"])),
        ("Task 0 · context guided", phase_counts(oracle_episodes["task0_guided"])),
        ("Task 6 · context guided", phase_counts(oracle_episodes["task6_guided"])),
    ]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.titleweight": "bold",
            "axes.labelcolor": "#30343B",
            "axes.edgecolor": "#D2D6DC",
            "xtick.color": "#4D5158",
            "ytick.color": "#4D5158",
        }
    )
    fig = plt.figure(figsize=(17, 10.5), facecolor="white")
    grid = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], hspace=0.42, wspace=0.38)
    ax_success = fig.add_subplot(grid[0, :])
    ax_pairs = fig.add_subplot(grid[1, 0])
    ax_phase = fig.add_subplot(grid[1, 1])

    bars = ax_success.bar(
        positions,
        rates,
        width=0.72,
        color=[row[3] for row in success_rows],
        edgecolor="white",
        linewidth=1.2,
    )
    for bar, row in zip(bars, success_rows):
        successes = sum(row[2].values())
        _label_bar(ax_success, bar, f"{successes}/50")
    ax_success.set_ylim(0, 108)
    ax_success.set_ylabel("Success rate (%)")
    ax_success.set_xticks(positions, [row[0] for row in success_rows])
    ax_success.set_title("A. Matched success rates", loc="left", fontsize=15)
    ax_success.grid(axis="y", color="#E9EBEF", linewidth=1)
    ax_success.set_axisbelow(True)
    ax_success.axvline(4, color="#D9DCE2", linewidth=1.2)
    ax_success.text(
        1.5,
        103.5,
        "Task 0 · soup + tomato (oracle: soup → tomato)",
        ha="center",
        fontsize=11.5,
        fontweight="bold",
    )
    ax_success.text(
        6.0,
        103.5,
        "Task 6 · mug + pudding (oracle: mug → pudding)",
        ha="center",
        fontsize=11.5,
        fontweight="bold",
    )

    y_positions = np.arange(len(comparison_rows))
    fixes = np.asarray([len(item[1]["fixed"]) for item in comparison_rows])
    regressions = -np.asarray([len(item[1]["regressed"]) for item in comparison_rows])
    ax_pairs.barh(y_positions, fixes, color=COLORS["fixed"], height=0.6, label="Baseline failures fixed")
    ax_pairs.barh(y_positions, regressions, color=COLORS["regressed"], height=0.6, label="Baseline successes regressed")
    for y, fixed, regressed in zip(y_positions, fixes, -regressions):
        if fixed:
            ax_pairs.text(fixed + 0.35, y, f"+{fixed}", va="center", fontweight="bold", color=COLORS["fixed"])
        if regressed:
            ax_pairs.text(
                -regressed - 0.35,
                y,
                f"−{regressed}",
                ha="right",
                va="center",
                fontweight="bold",
                color=COLORS["regressed"],
            )
        if not fixed and not regressed:
            ax_pairs.text(0.35, y, "0", va="center", color="#666A73")
    bound = max(5, int(max(max(fixes), max(-regressions)) + 4))
    ax_pairs.set_xlim(-bound, bound)
    ax_pairs.axvline(0, color="#5B606A", linewidth=1)
    ax_pairs.set_yticks(y_positions, [item[0] for item in comparison_rows])
    ax_pairs.invert_yaxis()
    ax_pairs.set_xlabel("Paired episode changes")
    ax_pairs.set_title("B. Outcome flips vs H12 baseline", loc="left", fontsize=15)
    ax_pairs.grid(axis="x", color="#ECEEF2", linewidth=1)
    ax_pairs.set_axisbelow(True)
    ax_pairs.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.25),
        ncol=2,
        frameon=False,
        fontsize=8.5,
    )

    phase_y = np.arange(len(phase_rows))
    never = np.asarray([row[1][0] for row in phase_rows])
    switched_failed = np.asarray([row[1][1] for row in phase_rows])
    switched_succeeded = np.asarray([row[1][2] for row in phase_rows])
    phase_parts = [
        (never, COLORS["never"], "Never reached switch"),
        (switched_failed, COLORS["switched_failed"], "Switched, then failed"),
        (switched_succeeded, COLORS["switched_succeeded"], "Switched and succeeded"),
    ]
    left = np.zeros(len(phase_rows), dtype=int)
    for values, color, label in phase_parts:
        ax_phase.barh(phase_y, values, left=left, height=0.62, color=color, edgecolor="white", label=label)
        for y, value, start in zip(phase_y, values, left):
            if value:
                text_color = "white" if color != COLORS["never"] else "#363A42"
                ax_phase.text(
                    start + value / 2,
                    y,
                    str(value),
                    ha="center",
                    va="center",
                    fontweight="bold",
                    color=text_color,
                )
        left += values
    ax_phase.set_xlim(0, 50)
    ax_phase.set_yticks(phase_y, [row[0] for row in phase_rows])
    ax_phase.invert_yaxis()
    ax_phase.set_xlabel("Episodes (n=50)")
    ax_phase.set_title("C. Phase reachability", loc="left", fontsize=15)
    ax_phase.grid(axis="x", color="#ECEEF2", linewidth=1)
    ax_phase.set_axisbelow(True)
    ax_phase.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.25),
        ncol=3,
        frameon=False,
        fontsize=8.5,
    )

    fig.suptitle(
        "TurboVLA LIBERO-Long: replanning horizon and persistent subgoal guidance",
        fontsize=20,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.945,
        "Horizon 12 retained. Oracle modes switch instructions only at 12-step replans using simulator predicates.",
        ha="center",
        fontsize=11.5,
        color="#555B65",
    )
    fig.subplots_adjust(bottom=0.15)
    fig.text(
        0.5,
        0.012,
        "Diagnostic only—not benchmark scores. "
        "Task 6's phase-2 singleton prompt was absent from the 40 training instructions.",
        ha="center",
        fontsize=10.5,
        color="#666B73",
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, bbox_inches="tight", facecolor="white")
    fig.savefig(output.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _video_path(video_dir: Path, task_id: int, episode_idx: int, success: bool) -> Path:
    suffix = "success" if success else "failure"
    path = video_dir / f"task{task_id:02d}_ep{episode_idx:03d}_{suffix}.mp4"
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _read_video_frames(path: Path, indices: list[int]) -> list[np.ndarray]:
    reader = imageio.get_reader(path)
    try:
        frame_count = reader.count_frames()
        return [reader.get_data(min(max(index, 0), frame_count - 1)) for index in indices]
    finally:
        reader.close()


def plot_paired_examples(
    output: Path,
    baseline_outcomes: dict[int, bool],
    guided_episodes: list[dict],
    baseline_video_dir: Path,
    guided_video_dir: Path,
) -> None:
    guided_outcomes = outcomes_from_episodes(guided_episodes)
    changes = paired_counts(baseline_outcomes, guided_outcomes)
    if not changes["fixed"] or not changes["regressed"]:
        raise ValueError("paired example visualization requires at least one fix and one regression")
    examples = [
        (changes["fixed"][0], "Oracle fix"),
        (changes["regressed"][0], "Oracle regression"),
    ]
    episode_by_id = {int(item["episode_idx"]): item for item in guided_episodes}

    fig, axes = plt.subplots(4, 3, figsize=(15.5, 10.5), facecolor="white")
    column_titles = (
        "Initial observation",
        "At guided switch step (time-aligned)",
        "Final recorded frame",
    )
    for column, title in enumerate(column_titles):
        axes[0, column].set_title(title, fontsize=13, fontweight="bold", pad=10)

    for example_index, (episode_idx, change_label) in enumerate(examples):
        episode = episode_by_id[episode_idx]
        switch_step = int(episode["phase_switch_step"])
        baseline_success = baseline_outcomes[episode_idx]
        guided_success = guided_outcomes[episode_idx]
        baseline_path = _video_path(baseline_video_dir, 6, episode_idx, baseline_success)
        guided_path = _video_path(guided_video_dir, 6, episode_idx, guided_success)
        baseline_frames = _read_video_frames(baseline_path, [0, switch_step, 10**9])
        guided_frames = _read_video_frames(guided_path, [0, switch_step, 10**9])

        rows = (
            (baseline_frames, f"Episode {episode_idx} baseline\n{'success' if baseline_success else 'failure'}"),
            (guided_frames, f"Episode {episode_idx} guided\n{'success' if guided_success else 'failure'}"),
        )
        for row_offset, (frames, row_label) in enumerate(rows):
            row = example_index * 2 + row_offset
            for column, frame in enumerate(frames):
                axes[row, column].imshow(frame)
                axes[row, column].set_xticks([])
                axes[row, column].set_yticks([])
                for spine in axes[row, column].spines.values():
                    spine.set_linewidth(2.5 if column == 2 else 0.8)
                    if column == 2:
                        success = baseline_success if row_offset == 0 else guided_success
                        spine.set_color(COLORS["fixed"] if success else COLORS["regressed"])
                    else:
                        spine.set_color("#D9DCE2")
            axes[row, 0].set_ylabel(row_label, fontsize=11, fontweight="bold", rotation=0, labelpad=70, va="center")
        badge_color = COLORS["fixed"] if change_label == "Oracle fix" else COLORS["regressed"]
        axes[example_index * 2 + 1, 1].text(
            0.5,
            0.05,
            f"{change_label} · switch step {switch_step}",
            transform=axes[example_index * 2 + 1, 1].transAxes,
            ha="center",
            va="bottom",
            fontsize=9.5,
            color="white",
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.35", "facecolor": badge_color, "edgecolor": "white", "alpha": 0.94},
        )

    fig.suptitle(
        "Task 6 matched trajectories: context-preserving oracle guidance",
        fontsize=19,
        fontweight="bold",
        y=0.99,
    )
    fig.text(
        0.5,
        0.012,
        "Each video concatenates agent-view (left) and wrist-view (right). Only the guided row switches prompts; "
        "the baseline stays on the compound instruction. Videos end on the final pre-action frame.",
        ha="center",
        fontsize=10.5,
        color="#60656E",
    )
    fig.subplots_adjust(left=0.16, right=0.99, top=0.91, bottom=0.05, hspace=0.24, wspace=0.04)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    baseline_log = Path(args.baseline_log)
    horizon6_log = Path(args.horizon6_log)
    baseline = {task_id: outcomes_from_log(baseline_log, task_id) for task_id in (0, 6)}
    horizon6 = {task_id: outcomes_from_log(horizon6_log, task_id) for task_id in (0, 6)}
    oracle_episodes = {
        "task0_decomposed": episodes_from_json(Path(args.task0_decomposed_json)),
        "task0_guided": episodes_from_json(Path(args.task0_guided_json)),
        "task6_guided": episodes_from_json(Path(args.task6_guided_json)),
    }
    plot_summary(Path(args.output), baseline, horizon6, oracle_episodes)
    plot_paired_examples(
        Path(args.paired_output),
        baseline[6],
        oracle_episodes["task6_guided"],
        Path(args.task6_baseline_video_dir),
        Path(args.task6_guided_video_dir),
    )
    print(f"Saved summary visualization: {args.output}")
    print(f"Saved paired examples: {args.paired_output}")


if __name__ == "__main__":
    main()
