#!/usr/bin/env python3
"""Render the offline validation result for rehearsal/distillation training.

This script deliberately reports cached validation metrics only.  It does not
load an environment or claim that action-L1 improvements imply rollout success.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402


TARGET_TASK_IDS = (0, 6)
RETENTION_TASK_IDS = (1, 2, 3, 4, 5, 7, 8, 9)

COLORS = {
    "task0": "#4C78A8",
    "task6": "#F28E2B",
    "target_min": "#374151",
    "retention_macro": "#2A9D8F",
    "gate": "#7A5195",
    "pass": "#2E9D64",
    "fail": "#D64F4F",
    "bar_fail": "#E07A5F",
    "peak": "#252A34",
    "grid": "#E9EBEF",
    "text": "#30343B",
    "muted": "#666B73",
}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--training-json",
        default=(
            "outputs/rehearsal_distillation/seed42/"
            "long_globalbc_rehearsal_distill_training.json"
        ),
    )
    parser.add_argument(
        "--output",
        default=(
            "outputs/rehearsal_distillation/seed42/"
            "long_globalbc_rehearsal_distill_offline_summary.png"
        ),
        help="Output stem or PNG path; PNG, SVG, report JSON, and Markdown are written.",
    )
    parser.add_argument(
        "--title",
        default="TurboVLA rehearsal/distillation: offline validation",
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


def _task_mapping(
    value: Any,
    field: str,
    expected_task_ids: Sequence[int],
) -> Mapping[str, Any]:
    result = _mapping(value, field)
    expected = {str(task_id) for task_id in expected_task_ids}
    if set(result) != expected:
        raise ValueError(f"{field} task IDs must be {sorted(expected, key=int)}")
    return result


def _metric_record(value: Any, field: str, metric: str) -> dict[str, Any]:
    record = _mapping(value, field)
    result = {
        key: _finite_float(record[key], f"{field}.{key}")
        for key in record
        if key not in {"passed", "requirement"}
    }
    if metric not in result:
        raise ValueError(f"{field} is missing {metric}")
    result["passed"] = _strict_bool(record.get("passed"), f"{field}.passed")
    result["requirement"] = str(record.get("requirement", ""))
    return result


def _validate_gate(
    value: Any,
    *,
    field: str,
    target_threshold: float,
    retention_threshold: float,
) -> dict[str, Any]:
    gate = _mapping(value, field)
    target_raw = _task_mapping(gate.get("target"), f"{field}.target", TARGET_TASK_IDS)
    retention_raw = _task_mapping(
        gate.get("retention"), f"{field}.retention", RETENTION_TASK_IDS
    )
    target = {
        task_id: _metric_record(
            target_raw[str(task_id)], f"{field}.target.{task_id}", "gain_retained"
        )
        for task_id in TARGET_TASK_IDS
    }
    retention = {
        task_id: _metric_record(
            retention_raw[str(task_id)],
            f"{field}.retention.{task_id}",
            "drift_recovered",
        )
        for task_id in RETENTION_TASK_IDS
    }
    retention_macro = _metric_record(
        gate.get("retention_macro"),
        f"{field}.retention_macro",
        "drift_recovered",
    )
    reported_min = _finite_float(
        gate.get("min_target_gain_retained"), f"{field}.min_target_gain_retained"
    )
    actual_min = min(row["gain_retained"] for row in target.values())
    if not math.isclose(reported_min, actual_min, rel_tol=0.0, abs_tol=1e-10):
        raise ValueError(f"{field}.min_target_gain_retained is inconsistent")

    for task_id, row in target.items():
        expected_pass = row["gain_retained"] >= target_threshold
        if row["passed"] != expected_pass:
            raise ValueError(f"{field}.target.{task_id}.passed is inconsistent")
    for task_id, row in retention.items():
        expected_pass = row["drift_recovered"] >= retention_threshold
        if row["passed"] != expected_pass:
            raise ValueError(f"{field}.retention.{task_id}.passed is inconsistent")
    macro_pass = retention_macro["drift_recovered"] >= retention_threshold
    if retention_macro["passed"] != macro_pass:
        raise ValueError(f"{field}.retention_macro.passed is inconsistent")

    reported_pass = _strict_bool(gate.get("passed"), f"{field}.passed")
    expected_pass = (
        all(row["passed"] for row in target.values())
        and all(row["passed"] for row in retention.values())
        and retention_macro["passed"]
    )
    if reported_pass != expected_pass:
        raise ValueError(f"{field}.passed is inconsistent with its task gates")
    return {
        "passed": reported_pass,
        "target": target,
        "target_min": actual_min,
        "retention": retention,
        "retention_macro": retention_macro,
        "total_normalized_violation": _finite_float(
            gate.get("total_normalized_violation"),
            f"{field}.total_normalized_violation",
        ),
        "selection_rule": str(gate.get("selection_rule", "")),
    }


def _history_record(
    value: Any,
    *,
    index: int,
    target_threshold: float,
    retention_threshold: float,
) -> dict[str, Any]:
    record = _mapping(value, f"history[{index}]")
    step = _strict_int(record.get("step"), f"history[{index}].step")
    if step <= 0:
        raise ValueError(f"history[{index}].step must be positive")
    gate = _validate_gate(
        record.get("offline_gate"),
        field=f"history[{index}].offline_gate",
        target_threshold=target_threshold,
        retention_threshold=retention_threshold,
    )
    return {"step": step, "gate": gate}


def build_offline_summary(
    payload: Mapping[str, Any],
    *,
    source: str,
) -> dict[str, Any]:
    args = _mapping(payload.get("args"), "args")
    target_threshold = _finite_float(
        args.get("min_target_gain_retained"), "args.min_target_gain_retained"
    )
    retention_threshold = _finite_float(
        args.get("min_retention_drift_recovered"),
        "args.min_retention_drift_recovered",
    )
    if not 0.0 <= target_threshold <= 1.0 or not 0.0 <= retention_threshold <= 1.0:
        raise ValueError("offline thresholds must be in [0,1]")
    if not math.isclose(target_threshold, 0.90, abs_tol=1e-12):
        raise ValueError("this preregistered report requires a 0.90 target gate")
    if not math.isclose(retention_threshold, 0.80, abs_tol=1e-12):
        raise ValueError("this preregistered report requires a 0.80 retention gate")

    raw_history = _sequence(payload.get("history"), "history")
    if not raw_history:
        raise ValueError("history cannot be empty")
    history = [
        _history_record(
            value,
            index=index,
            target_threshold=target_threshold,
            retention_threshold=retention_threshold,
        )
        for index, value in enumerate(raw_history)
    ]
    steps = [row["step"] for row in history]
    if steps != sorted(set(steps)):
        raise ValueError("history steps must be unique and strictly increasing")

    best_step = _strict_int(payload.get("best_step"), "best_step")
    by_step = {row["step"]: row for row in history}
    if best_step not in by_step:
        raise ValueError("best_step is absent from history")
    selected = by_step[best_step]
    best_gate = _validate_gate(
        payload.get("best_offline_gate"),
        field="best_offline_gate",
        target_threshold=target_threshold,
        retention_threshold=retention_threshold,
    )
    for key in ("passed", "target_min", "total_normalized_violation"):
        left, right = best_gate[key], selected["gate"][key]
        if isinstance(left, float):
            if not math.isclose(left, right, rel_tol=0.0, abs_tol=1e-12):
                raise ValueError(f"best_offline_gate.{key} differs from best_step history")
        elif left != right:
            raise ValueError(f"best_offline_gate.{key} differs from best_step history")

    protocol = _mapping(payload.get("protocol"), "protocol")
    rollout_eligible = _strict_bool(protocol.get("rollout_eligible"), "protocol.rollout_eligible")
    if rollout_eligible != best_gate["passed"]:
        raise ValueError("protocol.rollout_eligible differs from the selected offline gate")

    passing_steps = [row["step"] for row in history if row["gate"]["passed"]]
    final = history[-1]

    target_tasks: dict[str, Any] = {}
    for task_id in TARGET_TASK_IDS:
        selected_row = selected["gate"]["target"][task_id]
        final_row = final["gate"]["target"][task_id]
        peak_record = max(
            history,
            key=lambda row: row["gate"]["target"][task_id]["gain_retained"],
        )
        target_tasks[str(task_id)] = {
            "selected_gain_retained": selected_row["gain_retained"],
            "selected_margin": selected_row["gain_retained"] - target_threshold,
            "selected_passed": selected_row["passed"],
            "selected_candidate_l1": selected_row.get("candidate_l1"),
            "base_l1": selected_row.get("base_l1"),
            "global_bc_l1": selected_row.get("global_bc_l1"),
            "global_bc_gain": selected_row.get("global_bc_gain"),
            "final_gain_retained": final_row["gain_retained"],
            "peak_gain_retained": peak_record["gate"]["target"][task_id]["gain_retained"],
            "peak_step": peak_record["step"],
        }

    retention_tasks: dict[str, Any] = {}
    for task_id in RETENTION_TASK_IDS:
        selected_row = selected["gate"]["retention"][task_id]
        final_row = final["gate"]["retention"][task_id]
        peak_record = max(
            history,
            key=lambda row: row["gate"]["retention"][task_id]["drift_recovered"],
        )
        retention_tasks[str(task_id)] = {
            "selected_drift_recovered": selected_row["drift_recovered"],
            "selected_margin": selected_row["drift_recovered"] - retention_threshold,
            "selected_passed": selected_row["passed"],
            "selected_candidate_drift": selected_row.get("candidate_drift"),
            "global_bc_drift": selected_row.get("global_bc_drift"),
            "final_drift_recovered": final_row["drift_recovered"],
            "peak_drift_recovered": peak_record["gate"]["retention"][task_id][
                "drift_recovered"
            ],
            "peak_step": peak_record["step"],
        }

    macro_peak = max(
        history,
        key=lambda row: row["gate"]["retention_macro"]["drift_recovered"],
    )
    selected_macro = selected["gate"]["retention_macro"]
    final_macro = final["gate"]["retention_macro"]
    return {
        "schema_version": 1,
        "kind": "turbovla_rehearsal_distillation_offline_report",
        "source_training_json": source,
        "offline_only": True,
        "metric_note": (
            "Cached validation action-L1 diagnostics; these values are not online task success."
        ),
        "thresholds": {
            "target_gain_retained": target_threshold,
            "retention_drift_recovered": retention_threshold,
        },
        "checkpoints_evaluated": len(history),
        "steps": steps,
        "selected_step": best_step,
        "final_step": final["step"],
        "selected_is_final": best_step == final["step"],
        "selection_rule": selected["gate"]["selection_rule"],
        "rollout": {
            "eligible": rollout_eligible,
            "verdict": "ROLLOUT ELIGIBLE" if rollout_eligible else "NO ROLLOUT",
            "note": (
                "The preregistered offline gate did not pass; this report contains no rollout results."
                if not rollout_eligible
                else "Offline gate passed; this report still contains no rollout results."
            ),
        },
        "offline_gate": {
            "passed": selected["gate"]["passed"],
            "verdict": "PASS" if selected["gate"]["passed"] else "FAIL",
            "passing_steps": passing_steps,
            "selected_total_normalized_violation": selected["gate"][
                "total_normalized_violation"
            ],
            "selected_target_min": selected["gate"]["target_min"],
            "selected_target_min_margin": selected["gate"]["target_min"]
            - target_threshold,
            "selected_retention_macro": selected_macro["drift_recovered"],
            "selected_retention_macro_margin": selected_macro["drift_recovered"]
            - retention_threshold,
        },
        "target_tasks": target_tasks,
        "retention_tasks": retention_tasks,
        "retention_macro": {
            "selected_drift_recovered": selected_macro["drift_recovered"],
            "selected_margin": selected_macro["drift_recovered"] - retention_threshold,
            "selected_passed": selected_macro["passed"],
            "selected_candidate_drift": selected_macro.get("candidate_drift"),
            "global_bc_drift": selected_macro.get("global_bc_drift"),
            "final_drift_recovered": final_macro["drift_recovered"],
            "peak_drift_recovered": macro_peak["gate"]["retention_macro"][
                "drift_recovered"
            ],
            "peak_step": macro_peak["step"],
        },
        "trajectory": [
            {
                "step": row["step"],
                "passed": row["gate"]["passed"],
                "target_min": row["gate"]["target_min"],
                "target": {
                    str(task_id): row["gate"]["target"][task_id]["gain_retained"]
                    for task_id in TARGET_TASK_IDS
                },
                "retention_macro": row["gate"]["retention_macro"]["drift_recovered"],
                "retention": {
                    str(task_id): row["gate"]["retention"][task_id][
                        "drift_recovered"
                    ]
                    for task_id in RETENTION_TASK_IDS
                },
                "total_normalized_violation": row["gate"][
                    "total_normalized_violation"
                ],
            }
            for row in history
        ],
        "provenance": {
            "base_checkpoint": payload.get("base_checkpoint"),
            "base_checkpoint_sha256": payload.get("base_checkpoint_sha256"),
            "global_bc_checkpoint": payload.get("global_bc_checkpoint"),
            "global_bc_checkpoint_sha256": payload.get("global_bc_checkpoint_sha256"),
            "target_cache": payload.get("target_cache"),
            "retention_cache": payload.get("retention_cache"),
            "merged_checkpoint": payload.get("merged_checkpoint"),
            "seed": args.get("seed"),
            "precision": args.get("precision"),
            "validation_every_steps": args.get("val_every"),
        },
    }


def summary_to_markdown(summary: Mapping[str, Any]) -> str:
    gate = summary["offline_gate"]
    thresholds = summary["thresholds"]
    lines = [
        "# Rehearsal/distillation offline validation",
        "",
        "> **NO ROLLOUT — OFFLINE GATE FAIL.** This report contains cached validation "
        "action-L1 diagnostics only; it does not estimate online task success.",
        "",
        "## Verdict",
        "",
        f"- Selected checkpoint: step **{summary['selected_step']}** "
        f"({'also the final checkpoint' if summary['selected_is_final'] else 'not the final checkpoint'}).",
        f"- Passing checkpoints: **{len(gate['passing_steps'])}/{summary['checkpoints_evaluated']}**.",
        f"- Minimum target gain retained: **{100 * gate['selected_target_min']:.1f}%** "
        f"versus the **{100 * thresholds['target_gain_retained']:.0f}%** gate "
        f"({100 * gate['selected_target_min_margin']:+.1f} pp).",
        f"- Retention macro drift recovered: **{100 * gate['selected_retention_macro']:.1f}%** "
        f"versus the **{100 * thresholds['retention_drift_recovered']:.0f}%** gate "
        f"({100 * gate['selected_retention_macro_margin']:+.1f} pp).",
        "- `best` means the preregistered fallback ranking among infeasible checkpoints; it does "
        "not mean that the gate passed.",
        "",
        "## Target expert-action validation",
        "",
        "| Task | Selected gain retained | Gate margin | Selected L1 | Peak observed (step) | Verdict |",
        "|---:|---:|---:|---:|---:|:---:|",
    ]
    for task_id in TARGET_TASK_IDS:
        row = summary["target_tasks"][str(task_id)]
        lines.append(
            f"| {task_id} | {100 * row['selected_gain_retained']:.1f}% | "
            f"{100 * row['selected_margin']:+.1f} pp | {row['selected_candidate_l1']:.6f} | "
            f"{100 * row['peak_gain_retained']:.1f}% ({row['peak_step']}) | "
            f"{'PASS' if row['selected_passed'] else 'FAIL'} |"
        )
    lines.extend(
        [
            "",
            "## Retention teacher-drift validation",
            "",
            "| Task | Selected drift recovered | Gate margin | Candidate drift | Peak observed (step) | Verdict |",
            "|---:|---:|---:|---:|---:|:---:|",
        ]
    )
    for task_id in RETENTION_TASK_IDS:
        row = summary["retention_tasks"][str(task_id)]
        lines.append(
            f"| {task_id} | {100 * row['selected_drift_recovered']:.1f}% | "
            f"{100 * row['selected_margin']:+.1f} pp | "
            f"{row['selected_candidate_drift']:.6f} | "
            f"{100 * row['peak_drift_recovered']:.1f}% ({row['peak_step']}) | "
            f"{'PASS' if row['selected_passed'] else 'FAIL'} |"
        )
    macro = summary["retention_macro"]
    lines.append(
        f"| **Macro** | **{100 * macro['selected_drift_recovered']:.1f}%** | "
        f"**{100 * macro['selected_margin']:+.1f} pp** | "
        f"**{macro['selected_candidate_drift']:.6f}** | "
        f"**{100 * macro['peak_drift_recovered']:.1f}% ({macro['peak_step']})** | "
        f"**{'PASS' if macro['selected_passed'] else 'FAIL'}** |"
    )
    provenance = summary["provenance"]
    lines.extend(
        [
            "",
            "## Interpretation limits",
            "",
            "- Metrics come from held-out cached demonstrations (validation demos 40–49), not "
            "closed-loop environment interaction.",
            "- Target gain retained is normalized action-L1 improvement relative to released-base "
            "and global-BC reference heads.",
            "- Retention drift recovery measures closeness to the frozen released-base teacher; it "
            "is not a success rate.",
            "- The preregistered enriched rollout screen remains unauthorized because the offline "
            "gate failed.",
            "",
            "## Provenance",
            "",
            f"- Training JSON: `{summary['source_training_json']}`",
            f"- Released base: `{provenance['base_checkpoint']}`",
            f"- Global-BC initialization: `{provenance['global_bc_checkpoint']}`",
            f"- Target cache: `{provenance['target_cache']}`",
            f"- Retention cache: `{provenance['retention_cache']}`",
            f"- Selected merged checkpoint (not rollout-eligible): `{provenance['merged_checkpoint']}`",
            f"- Seed / precision: `{provenance['seed']}` / `{provenance['precision']}`",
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


def _grid(ax, axis: str = "y") -> None:
    ax.grid(axis=axis, color=COLORS["grid"], linewidth=1)
    ax.set_axisbelow(True)


def _curve_limits(values: Sequence[float], threshold: float) -> tuple[float, float]:
    low = min(min(values), threshold) * 100.0
    high = max(max(values), threshold) * 100.0
    pad = max(4.0, 0.10 * (high - low + 1.0))
    # Gain retention can legitimately exceed 100% when a checkpoint improves on
    # the global-BC reference.  Do not clip those overshoots.
    return max(0.0, low - pad), high + pad


def _plot_target_trajectory(ax, summary: Mapping[str, Any]) -> None:
    trajectory = summary["trajectory"]
    steps = np.asarray([row["step"] for row in trajectory], dtype=float)
    all_values: list[float] = []
    for task_id, color in ((0, COLORS["task0"]), (6, COLORS["task6"])):
        values = np.asarray([row["target"][str(task_id)] for row in trajectory]) * 100
        all_values.extend(values / 100)
        ax.plot(steps, values, marker="o", markersize=3.2, linewidth=1.8, color=color, label=f"Task {task_id}")
    minimum = np.asarray([row["target_min"] for row in trajectory]) * 100
    ax.plot(
        steps,
        minimum,
        color=COLORS["target_min"],
        linewidth=2.2,
        linestyle="--",
        label="Minimum across targets",
    )
    threshold = float(summary["thresholds"]["target_gain_retained"])
    ax.axhline(
        100 * threshold,
        color=COLORS["gate"],
        linewidth=2,
        linestyle=":",
        label=f"Gate {100 * threshold:.0f}%",
    )
    ax.axvline(summary["selected_step"], color="#9CA3AF", linewidth=1.2, linestyle="--")
    ax.text(
        summary["selected_step"],
        ax.get_ylim()[0] if ax.get_ylim()[0] else 0,
        " selected",
        rotation=90,
        va="bottom",
        ha="right",
        fontsize=8,
        color=COLORS["muted"],
    )
    ax.set_ylim(*_curve_limits(all_values, threshold))
    ax.set_xlabel("Training step")
    ax.set_ylabel("Global-BC target gain retained (%)")
    ax.set_title("A. Target expert-action gain over training", loc="left", fontsize=13.5)
    _grid(ax)
    ax.legend(fontsize=8.2, ncol=2, loc="lower left")


def _plot_retention_trajectory(ax, summary: Mapping[str, Any]) -> None:
    trajectory = summary["trajectory"]
    steps = np.asarray([row["step"] for row in trajectory], dtype=float)
    palette = plt.get_cmap("tab20")(np.linspace(0.05, 0.8, len(RETENTION_TASK_IDS)))
    all_values: list[float] = []
    for task_id, color in zip(RETENTION_TASK_IDS, palette):
        values = np.asarray([row["retention"][str(task_id)] for row in trajectory]) * 100
        all_values.extend(values / 100)
        ax.plot(steps, values, linewidth=1.05, alpha=0.58, color=color, label=f"T{task_id}")
    macro = np.asarray([row["retention_macro"] for row in trajectory]) * 100
    ax.plot(
        steps,
        macro,
        marker="o",
        markersize=3.2,
        linewidth=2.6,
        color=COLORS["retention_macro"],
        label="Macro",
        zorder=4,
    )
    threshold = float(summary["thresholds"]["retention_drift_recovered"])
    ax.axhline(
        100 * threshold,
        color=COLORS["gate"],
        linewidth=2,
        linestyle=":",
        label=f"Gate {100 * threshold:.0f}%",
    )
    ax.axvline(summary["selected_step"], color="#9CA3AF", linewidth=1.2, linestyle="--")
    ax.set_ylim(*_curve_limits(all_values, threshold))
    ax.set_xlabel("Training step")
    ax.set_ylabel("Released-teacher drift recovered (%)")
    ax.set_title("B. Retention recovery over training", loc="left", fontsize=13.5)
    _grid(ax)
    ax.legend(fontsize=7.4, ncol=5, loc="lower right")


def _annotate_bars(ax, bars, values: Sequence[float]) -> None:
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 1.4,
            f"{value:.1f}",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            color=COLORS["text"],
        )


def _plot_target_selected(ax, summary: Mapping[str, Any]) -> None:
    x = np.arange(len(TARGET_TASK_IDS), dtype=float)
    rows = [summary["target_tasks"][str(task_id)] for task_id in TARGET_TASK_IDS]
    selected = np.asarray([100 * row["selected_gain_retained"] for row in rows])
    peak = np.asarray([100 * row["peak_gain_retained"] for row in rows])
    colors = [COLORS["pass"] if row["selected_passed"] else COLORS["bar_fail"] for row in rows]
    bars = ax.bar(x, selected, width=0.55, color=colors, zorder=3)
    ax.scatter(x, peak, marker="D", facecolors="white", edgecolors=COLORS["peak"], s=50, zorder=5)
    _annotate_bars(ax, bars, selected)
    threshold = 100 * float(summary["thresholds"]["target_gain_retained"])
    ax.axhline(threshold, color=COLORS["gate"], linewidth=2, linestyle=":")
    ax.set_xticks(x, [f"Task {task_id}" for task_id in TARGET_TASK_IDS])
    ax.set_ylim(0, max(108, float(max(peak) + 8)))
    ax.set_ylabel("Gain retained (%)")
    selected_label = f"Selected step {summary['selected_step']}"
    if summary["selected_is_final"]:
        selected_label += " (= final)"
    ax.set_title(f"C. {selected_label}: target tasks", loc="left", fontsize=13.5)
    _grid(ax)
    ax.legend(
        handles=[
            Line2D([0], [0], marker="s", linestyle="", color=COLORS["bar_fail"], markersize=10, label="Selected metric"),
            Line2D([0], [0], marker="D", linestyle="", markerfacecolor="white", markeredgecolor=COLORS["peak"], label="Per-metric peak"),
            Line2D([0], [0], color=COLORS["gate"], linestyle=":", linewidth=2, label=f"Gate {threshold:.0f}%"),
        ],
        fontsize=8.2,
        loc="lower left",
    )


def _plot_retention_selected(ax, summary: Mapping[str, Any]) -> None:
    labels = [f"T{task_id}" for task_id in RETENTION_TASK_IDS] + ["Macro"]
    rows = [summary["retention_tasks"][str(task_id)] for task_id in RETENTION_TASK_IDS] + [
        summary["retention_macro"]
    ]
    x = np.arange(len(rows), dtype=float)
    selected = np.asarray([100 * row["selected_drift_recovered"] for row in rows])
    peak = np.asarray([100 * row["peak_drift_recovered"] for row in rows])
    colors = [COLORS["pass"] if row["selected_passed"] else COLORS["bar_fail"] for row in rows]
    colors[-1] = COLORS["retention_macro"] if rows[-1]["selected_passed"] else COLORS["fail"]
    bars = ax.bar(x, selected, width=0.63, color=colors, zorder=3)
    ax.scatter(x, peak, marker="D", facecolors="white", edgecolors=COLORS["peak"], s=34, zorder=5)
    _annotate_bars(ax, bars, selected)
    threshold = 100 * float(summary["thresholds"]["retention_drift_recovered"])
    ax.axhline(threshold, color=COLORS["gate"], linewidth=2, linestyle=":")
    ax.set_xticks(x, labels)
    ax.set_ylim(0, max(105, float(max(peak) + 8)))
    ax.set_ylabel("Drift recovered (%)")
    selected_label = f"Selected step {summary['selected_step']}"
    if summary["selected_is_final"]:
        selected_label += " (= final)"
    ax.set_title(f"D. {selected_label}: retention tasks", loc="left", fontsize=13.5)
    _grid(ax)


def _output_paths(output: Path) -> tuple[Path, Path, Path, Path]:
    if output.suffix.lower() in {".png", ".svg"}:
        stem = output.with_suffix("")
    else:
        stem = output
    return (
        stem.with_suffix(".png"),
        stem.with_suffix(".svg"),
        stem.with_suffix(".report.json"),
        stem.with_suffix(".report.md"),
    )


def render_offline_figure(
    output: Path,
    summary: Mapping[str, Any],
    *,
    title: str,
) -> tuple[Path, Path]:
    _configure_style()
    fig, axes = plt.subplots(2, 2, figsize=(16.2, 10.7), facecolor="white")
    _plot_target_trajectory(axes[0, 0], summary)
    _plot_retention_trajectory(axes[0, 1], summary)
    _plot_target_selected(axes[1, 0], summary)
    _plot_retention_selected(axes[1, 1], summary)

    fig.suptitle(title, fontsize=20, fontweight="bold", y=0.985)
    fig.text(
        0.5,
        0.953,
        (
            "Held-out cached action-L1 metrics only · validation demos 40–49 · "
            f"selected step {summary['selected_step']} of {summary['final_step']}"
        ),
        ha="center",
        fontsize=11,
        color=COLORS["muted"],
    )
    gate = summary["offline_gate"]
    fig.text(
        0.5,
        0.022,
        (
            "NO ROLLOUT  ·  OFFLINE GATE FAIL  ·  "
            f"target minimum {100 * gate['selected_target_min']:.1f}% < 90%  ·  "
            f"retention macro {100 * gate['selected_retention_macro']:.1f}% < 80%  ·  "
            "not an online success estimate"
        ),
        ha="center",
        va="center",
        fontsize=12.2,
        fontweight="bold",
        color=COLORS["fail"],
        bbox={
            "boxstyle": "round,pad=0.48",
            "facecolor": "#FFF5F5",
            "edgecolor": COLORS["fail"],
            "linewidth": 1.5,
        },
    )
    fig.tight_layout(rect=(0.025, 0.075, 0.98, 0.925), h_pad=2.4, w_pad=2.0)
    png_path, svg_path, _, _ = _output_paths(output)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=180, bbox_inches="tight", facecolor="white")
    fig.savefig(svg_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return png_path, svg_path


def write_offline_outputs(
    output: Path,
    summary: Mapping[str, Any],
    *,
    title: str,
) -> tuple[Path, Path, Path, Path]:
    png_path, svg_path = render_offline_figure(output, summary, title=title)
    _, _, report_json, report_markdown = _output_paths(output)
    report_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    report_markdown.write_text(summary_to_markdown(summary), encoding="utf-8")
    return png_path, svg_path, report_json, report_markdown


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    source = Path(args.training_json)
    summary = build_offline_summary(_read_json(source), source=str(source))
    outputs = write_offline_outputs(Path(args.output), summary, title=args.title)
    for path in outputs:
        print(f"Saved offline rehearsal report: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
