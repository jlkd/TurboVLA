#!/usr/bin/env python3
"""Restore LIBERO-Long demonstrations and cache frozen TurboVLA conditions.

This cache is intentionally narrow: official raw HDF5 demonstrations for
LIBERO-Long tasks 0 and 6 are restored at native 256px resolution, while the
released checkpoint's existing full-instruction ``encode_condition`` output is
stored only at kept action indices 0, 12, 24, ... .  Direct restoration of the
official raw state paired with each source action is the default because it
preserves observation/action alignment across simulator versions.  Sequential
action replay remains available only as an explicit diagnostic.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import h5py
import numpy as np
import torch
from tqdm import tqdm

from turbovla.subgoals import (
    DEFAULT_ACTION_HORIZON,
    DEFAULT_NOOP_THRESHOLD,
    PredicateTrace,
    SubgoalTaskSpec,
    build_action_chunk,
    direct_state_pair,
    filter_noop_actions,
    get_subgoal_task_spec,
    parse_index_spec,
)


EXPECTED_IMAGE_SIZE = 256
EXPECTED_CONDITION_SHAPE = (533, 256)
TRAIN_DEMO_MAX = 39
CAMERA_NAMES = ("agentview", "robot0_eye_in_hand")
CACHE_FORMAT_VERSION = 2


@dataclass
class PendingSample:
    primary_image: np.ndarray
    wrist_image: np.ndarray
    raw_state: np.ndarray
    instruction: str
    normalized_actions: np.ndarray
    action_mask: np.ndarray
    predicate_current: np.ndarray
    predicate_post_action: np.ndarray
    p0_seen_since_previous_replan: bool
    phase_latched: bool
    phase_latched_post_action: bool
    task_id: int
    demo_id: int
    kept_step_index: int
    source_action_index: int
    split: int
    done_after_action: bool


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-hdf5-root",
        default="/home/jykd/Downloads/LIBERO-datasets",
        help="Root containing the official libero_10 HDF5 directory.",
    )
    parser.add_argument("--libero-root", default="/home/jykd/LIBERO")
    parser.add_argument(
        "--checkpoint",
        default="pretrained/TurboVLA/checkpoints/libero/long.pth",
    )
    parser.add_argument("--dinov3-path", default="pretrained/dinov3-vitb16")
    parser.add_argument("--bert-path", default="pretrained/bert-base-uncased")
    parser.add_argument(
        "--stats-path",
        default="experiments/libero/configs/libero_all4_stats.json",
    )
    parser.add_argument("--stats-key", default="libero_all4_no_noops")
    parser.add_argument(
        "--normalize-binary-gripper",
        default="auto",
        choices=("auto", "true", "false", "1", "0", "yes", "no"),
    )
    parser.add_argument("--task-ids", default="0,6")
    parser.add_argument(
        "--episode-ids",
        default="0:49",
        help="Comma-separated indices and inclusive ranges, for example 0,3,7:10.",
    )
    parser.add_argument(
        "--output",
        default="outputs/subgoal_cache/long_tasks0_6_replan12_direct.hdf5",
    )
    parser.add_argument("--summary-path", default="")
    parser.add_argument(
        "--state-source",
        default="direct",
        choices=("direct", "sequential"),
        help=(
            "direct restores states[source_action_index] independently (default); "
            "sequential replays actions and is diagnostic only"
        ),
    )
    parser.add_argument(
        "--label-only",
        action="store_true",
        help="Audit direct/sequential predicate labels without rendering, model loading, or HDF5 output.",
    )
    parser.add_argument("--feature-batch-size", type=int, default=8)
    parser.add_argument(
        "--max-samples",
        type=int,
        default=-1,
        help="Maximum cached samples across tasks; replay/audit of selected demos still completes.",
    )
    parser.add_argument("--min-canonical-demos", type=int, default=40)
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_ACTION_HORIZON)
    parser.add_argument("--image-size", type=int, default=EXPECTED_IMAGE_SIZE)
    parser.add_argument("--settle-steps", type=int, default=10)
    parser.add_argument("--noop-threshold", type=float, default=DEFAULT_NOOP_THRESHOLD)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--device", default="")
    parser.add_argument("--mujoco-gl", default="egl")
    parser.add_argument("--pyopengl-platform", default="egl")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_bytes)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def source_record(path: Path) -> dict[str, Any]:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    return {
        "path": str(resolved),
        "size_bytes": resolved.stat().st_size,
        "sha256": sha256_file(resolved),
    }


def model_directory_record(path: Path) -> dict[str, Any]:
    resolved = path.expanduser().resolve()
    if not resolved.is_dir():
        raise FileNotFoundError(resolved)
    candidates = (
        "config.json",
        "preprocessor_config.json",
        "model.safetensors",
        "pytorch_model.bin",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.txt",
    )
    files = {
        name: source_record(resolved / name)
        for name in candidates
        if (resolved / name).is_file()
    }
    return {"path": str(resolved), "files": files}


def _configure_runtime(args: argparse.Namespace) -> None:
    os.environ.setdefault("USE_TF", "0")
    os.environ.setdefault("USE_FLAX", "0")
    os.environ.setdefault("PYTHONNOUSERSITE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    if args.mujoco_gl:
        os.environ.setdefault("MUJOCO_GL", args.mujoco_gl)
    if args.pyopengl_platform:
        os.environ.setdefault("PYOPENGL_PLATFORM", args.pyopengl_platform)

    libero_root = str(Path(args.libero_root).expanduser().resolve())
    if not Path(libero_root).is_dir():
        raise FileNotFoundError(f"LIBERO root not found: {libero_root}")
    while libero_root in sys.path:
        sys.path.remove(libero_root)
    sys.path.insert(0, libero_root)
    sys.modules.pop("libero", None)


def _load_stats(
    path: Path,
    stats_key: str,
    normalize_binary_gripper: str,
) -> tuple[np.ndarray, np.ndarray, bool]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if stats_key not in payload:
        raise KeyError(f"stats key {stats_key!r} not found in {path}")
    stats = payload[stats_key]
    action_min = np.asarray(stats["action"]["min"], dtype=np.float32)
    action_max = np.asarray(stats["action"]["max"], dtype=np.float32)
    if action_min.shape != (7,) or action_max.shape != (7,):
        raise ValueError(f"expected 7-D action stats, got {action_min.shape} and {action_max.shape}")
    if normalize_binary_gripper == "auto":
        normalize_gripper = bool(action_min[6] >= -1e-6 and action_max[6] <= 1.0 + 1e-6)
    elif normalize_binary_gripper in {"true", "1", "yes"}:
        normalize_gripper = True
    else:
        normalize_gripper = False
    return action_min, action_max, normalize_gripper


def _normalize_action_chunk(
    action_chunk: np.ndarray,
    action_min: np.ndarray,
    action_max: np.ndarray,
    normalize_gripper: bool,
) -> np.ndarray:
    normalized = np.asarray(action_chunk, dtype=np.float32).copy()
    normalized[:, :6] = (
        2.0
        * (normalized[:, :6] - action_min[None, :6])
        / (action_max[None, :6] - action_min[None, :6] + 1e-6)
        - 1.0
    )
    normalized[:, :6] = np.clip(normalized[:, :6], -1.0, 1.0)
    if normalize_gripper:
        normalized[:, 6] = normalized[:, 6] * 2.0 - 1.0
    return normalized.astype(np.float32)


def _predicate_state(env, spec: SubgoalTaskSpec) -> dict[str, bool]:
    evaluator = getattr(getattr(env, "env", None), "_eval_predicate", None)
    if not callable(evaluator):
        raise RuntimeError("LIBERO environment does not expose _eval_predicate")
    return {
        name: bool(evaluator(predicate))
        for name, predicate in zip(spec.predicate_names, spec.predicates)
    }


def _explicit_camera_pair(env, image_size: int, rotate_image) -> tuple[np.ndarray, np.ndarray]:
    images = []
    for camera_name in CAMERA_NAMES:
        raw = np.asarray(
            env.sim.render(
                camera_name=camera_name,
                height=image_size,
                width=image_size,
            )
        )
        if raw.shape != (image_size, image_size, 3) or raw.dtype != np.uint8:
            raise RuntimeError(
                f"camera {camera_name} returned {raw.shape} {raw.dtype}; "
                f"expected {(image_size, image_size, 3)} uint8"
            )
        images.append(rotate_image(raw))
    return images[0], images[1]


def _split_code(demo_id: int) -> int:
    return 0 if int(demo_id) <= TRAIN_DEMO_MAX else 1


class CacheWriter:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.handle = h5py.File(path, "w")
        self.samples = self.handle.create_group("samples")
        self.datasets: dict[str, h5py.Dataset] = {}
        self._create("condition", (0, *EXPECTED_CONDITION_SHAPE), np.float16, compression="lzf")
        self._create("state", (0, 8), np.float32)
        self._create("actions", (0, DEFAULT_ACTION_HORIZON, 7), np.float32, compression="lzf")
        self._create("action_mask", (0, DEFAULT_ACTION_HORIZON), np.float32)
        self._create("predicate_current", (0, 2), np.uint8)
        self._create("predicate_post_action", (0, 2), np.uint8)
        self._create("p0_seen_since_previous_replan", (0,), np.uint8)
        self._create("phase_latched", (0,), np.uint8)
        self._create("phase_latched_post_action", (0,), np.uint8)
        self._create("canonical_order", (0,), np.uint8)
        self._create("action_label_valid", (0,), np.uint8)
        self._create("task_id", (0,), np.int16)
        self._create("demo_id", (0,), np.int16)
        self._create("kept_step_index", (0,), np.int32)
        self._create("source_action_index", (0,), np.int32)
        self._create("split", (0,), np.uint8)
        self._create("done_after_action", (0,), np.uint8)

    def _create(
        self,
        name: str,
        shape: tuple[int, ...],
        dtype,
        *,
        compression: str | None = None,
    ) -> None:
        tail = shape[1:]
        chunks = (1, *tail) if tail else (1024,)
        self.datasets[name] = self.samples.create_dataset(
            name,
            shape=shape,
            maxshape=(None, *tail),
            chunks=chunks,
            dtype=dtype,
            compression=compression,
        )

    @property
    def count(self) -> int:
        return int(self.datasets["condition"].shape[0])

    def append(self, values: dict[str, np.ndarray]) -> tuple[int, int]:
        batch_size = int(values["condition"].shape[0])
        if batch_size < 1:
            return self.count, self.count
        start = self.count
        end = start + batch_size
        for name, dataset in self.datasets.items():
            dataset.resize((end, *dataset.shape[1:]))
            dataset[start:end] = values[name]
        return start, end

    def set_order_flags(self, start: int, end: int, canonical: bool) -> None:
        if end <= start:
            return
        value = np.uint8(bool(canonical))
        self.datasets["canonical_order"][start:end] = value
        self.datasets["action_label_valid"][start:end] = value

    def close(self) -> None:
        self.handle.flush()
        self.handle.close()


def _encode_and_append(
    pending: list[PendingSample],
    *,
    policy,
    writer: CacheWriter,
) -> None:
    if not pending:
        return
    primary = [item.primary_image for item in pending]
    wrist = [item.wrist_image for item in pending]
    raw_states = [item.raw_state for item in pending]
    instructions = [item.instruction for item in pending]
    samples, normalized_states = policy._build_batch(primary, wrist, raw_states)
    model_samples, _ = policy._prepare_model_inputs(samples, normalized_states)
    with torch.inference_mode():
        condition = policy.model.encode_condition(instructions, model_samples)
    if tuple(condition.shape[1:]) != EXPECTED_CONDITION_SHAPE:
        raise RuntimeError(
            f"encode_condition returned {tuple(condition.shape)}; "
            f"expected [B,{EXPECTED_CONDITION_SHAPE[0]},{EXPECTED_CONDITION_SHAPE[1]}]"
        )
    batch = {
        "condition": condition.detach().float().cpu().numpy().astype(np.float16),
        "state": normalized_states.detach().float().cpu().numpy().astype(np.float32),
        "actions": np.stack([item.normalized_actions for item in pending]).astype(np.float32),
        "action_mask": np.stack([item.action_mask for item in pending]).astype(np.float32),
        "predicate_current": np.stack([item.predicate_current for item in pending]).astype(np.uint8),
        "predicate_post_action": np.stack([item.predicate_post_action for item in pending]).astype(np.uint8),
        "p0_seen_since_previous_replan": np.asarray(
            [item.p0_seen_since_previous_replan for item in pending], dtype=np.uint8
        ),
        "phase_latched": np.asarray([item.phase_latched for item in pending], dtype=np.uint8),
        "phase_latched_post_action": np.asarray(
            [item.phase_latched_post_action for item in pending], dtype=np.uint8
        ),
        "canonical_order": np.zeros(len(pending), dtype=np.uint8),
        "action_label_valid": np.zeros(len(pending), dtype=np.uint8),
        "task_id": np.asarray([item.task_id for item in pending], dtype=np.int16),
        "demo_id": np.asarray([item.demo_id for item in pending], dtype=np.int16),
        "kept_step_index": np.asarray([item.kept_step_index for item in pending], dtype=np.int32),
        "source_action_index": np.asarray([item.source_action_index for item in pending], dtype=np.int32),
        "split": np.asarray([item.split for item in pending], dtype=np.uint8),
        "done_after_action": np.asarray([item.done_after_action for item in pending], dtype=np.uint8),
    }
    writer.append(batch)
    pending.clear()


def _make_env(task, image_size: int, seed: int):
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    bddl_path = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = OffScreenRenderEnv(
        bddl_file_name=str(bddl_path),
        use_camera_obs=False,
        camera_names=list(CAMERA_NAMES),
        camera_heights=image_size,
        camera_widths=image_size,
    )
    env.seed(seed)
    return env, bddl_path.resolve()


def _replay_demo(
    *,
    env,
    demo_group,
    task_spec: SubgoalTaskSpec,
    task_id: int,
    demo_id: int,
    args: argparse.Namespace,
    action_min: np.ndarray | None,
    action_max: np.ndarray | None,
    normalize_gripper: bool,
    policy,
    writer: CacheWriter | None,
    rotate_image,
    state_from_obs,
    dummy_action: Sequence[float],
) -> dict[str, Any]:
    raw_actions = np.asarray(demo_group["actions"], dtype=np.float32)
    raw_states = np.asarray(demo_group["states"], dtype=np.float64)
    raw_dones = (
        np.asarray(demo_group["dones"], dtype=np.uint8).reshape(-1)
        if "dones" in demo_group
        else None
    )
    if raw_states.ndim != 2 or raw_states.shape[0] == 0:
        raise ValueError(f"demo {demo_id} states must be a non-empty [T,D] array")
    if raw_dones is not None and len(raw_dones) != len(raw_actions):
        raise ValueError(
            f"demo {demo_id} has {len(raw_dones)} done labels for {len(raw_actions)} actions"
        )
    kept_source_indices, kept_actions = filter_noop_actions(
        raw_actions,
        threshold=args.noop_threshold,
    )

    env.reset()
    obs = None
    done = False
    if args.state_source == "sequential":
        obs = env.set_init_state(raw_states[0])
        for _ in range(args.settle_steps):
            obs, _, done, _ = env.step(list(dummy_action))

    trace = PredicateTrace(task_spec.predicate_names)
    pending: list[PendingSample] = []
    sample_start = writer.count if writer is not None else 0
    p0_seen_since_previous_replan = False
    replan_phase_without_current = 0
    replan_transient_between_replans = 0
    last_post_predicates = (False, False)
    direct_final_action_executed = False

    for kept_index, (source_index, action) in enumerate(zip(kept_source_indices, kept_actions)):
        source_index = int(source_index)
        direct_post_index = None
        if args.state_source == "direct":
            pre_index, direct_post_index = direct_state_pair(source_index, len(raw_states))
            obs = env.set_init_state(raw_states[pre_index])

        pre_state = _predicate_state(env, task_spec)
        pre_first, pre_second = trace.observe(pre_state, tick=2 * kept_index)
        p0_seen_since_previous_replan = p0_seen_since_previous_replan or pre_first
        is_boundary = kept_index % args.chunk_size == 0
        boundary_window_seen = p0_seen_since_previous_replan if is_boundary else False
        boundary_phase = bool(trace.first_latched) if is_boundary else False
        if is_boundary and boundary_phase and not pre_first:
            replan_phase_without_current += 1
        if is_boundary and boundary_window_seen and not pre_first:
            replan_transient_between_replans += 1
        should_cache = bool(
            is_boundary
            and not args.label_only
            and writer is not None
            and (args.max_samples < 0 or writer.count + len(pending) < args.max_samples)
        )

        primary = wrist = raw_state = None
        action_chunk = action_mask = None
        if should_cache:
            primary, wrist = _explicit_camera_pair(env, args.image_size, rotate_image)
            raw_state = state_from_obs(obs)
            action_chunk, action_mask = build_action_chunk(
                kept_actions,
                kept_index,
                horizon=args.chunk_size,
            )
            action_chunk = _normalize_action_chunk(
                action_chunk,
                action_min,
                action_max,
                normalize_gripper,
            )

        if is_boundary:
            p0_seen_since_previous_replan = False

        if args.state_source == "direct" and direct_post_index is not None:
            obs = env.set_init_state(raw_states[direct_post_index])
            env_done = False
        else:
            obs, _, env_done, _ = env.step(action.tolist())
            if args.state_source == "direct":
                direct_final_action_executed = True
        done = bool(raw_dones[source_index]) if raw_dones is not None else bool(env_done)
        post_state = _predicate_state(env, task_spec)
        post_first, post_second = trace.observe(post_state, tick=2 * kept_index + 1)
        last_post_predicates = (post_first, post_second)
        p0_seen_since_previous_replan = p0_seen_since_previous_replan or post_first

        if should_cache:
            pending.append(
                PendingSample(
                    primary_image=primary,
                    wrist_image=wrist,
                    raw_state=raw_state,
                    instruction=task_spec.task_description,
                    normalized_actions=action_chunk,
                    action_mask=action_mask,
                    predicate_current=np.asarray([pre_first, pre_second], dtype=np.uint8),
                    predicate_post_action=np.asarray([post_first, post_second], dtype=np.uint8),
                    p0_seen_since_previous_replan=boundary_window_seen,
                    phase_latched=boundary_phase,
                    phase_latched_post_action=bool(trace.first_latched),
                    task_id=task_id,
                    demo_id=demo_id,
                    kept_step_index=kept_index,
                    source_action_index=source_index,
                    split=_split_code(demo_id),
                    done_after_action=bool(done),
                )
            )
            if len(pending) >= args.feature_batch_size:
                _encode_and_append(pending, policy=policy, writer=writer)

    if writer is not None:
        _encode_and_append(pending, policy=policy, writer=writer)
    sample_end = writer.count if writer is not None else sample_start
    canonical = trace.first_before_second
    if writer is not None:
        writer.set_order_flags(sample_start, sample_end, canonical)
    both_complete_at_end = bool(last_post_predicates[0] and last_post_predicates[1])
    episode_done = bool(raw_dones[-1]) if raw_dones is not None else bool(done)
    return {
        "demo_id": demo_id,
        "state_source": args.state_source,
        "raw_actions": int(len(raw_actions)),
        "raw_states": int(len(raw_states)),
        "kept_actions": int(len(kept_actions)),
        "removed_noops": int(len(raw_actions) - len(kept_actions)),
        "cached_samples": int(sample_end - sample_start),
        "first_satisfied_tick": trace.first_satisfied_tick,
        "second_satisfied_tick": trace.second_satisfied_tick,
        "canonical_order": canonical,
        "action_label_valid": canonical,
        "completed_both_in_state_trace": trace.complete,
        "both_complete_at_end": both_complete_at_end,
        "done": episode_done,
        "raw_done_metadata_available": raw_dones is not None,
        "direct_final_action_executed": direct_final_action_executed,
        "p0_flickered_after_satisfaction": bool(trace.first_false_after_latch),
        "replan_phase_latched_while_p0_current_false": replan_phase_without_current,
        "replan_p0_seen_between_replans_but_current_false": replan_transient_between_replans,
    }


def _task_audit(demos: list[dict[str, Any]], required_canonical: int) -> dict[str, Any]:
    canonical_ids = [item["demo_id"] for item in demos if item["canonical_order"]]
    reversed_ids = [
        item["demo_id"]
        for item in demos
        if item["completed_both_in_state_trace"] and not item["canonical_order"]
    ]
    incomplete_ids = [item["demo_id"] for item in demos if not item["completed_both_in_state_trace"]]
    flicker_ids = [item["demo_id"] for item in demos if item["p0_flickered_after_satisfaction"]]
    hidden_between_replan_ids = [
        item["demo_id"]
        for item in demos
        if item["replan_p0_seen_between_replans_but_current_false"] > 0
    ]
    return {
        "selected_demos": len(demos),
        "required_canonical_demos": required_canonical,
        "canonical_demos": len(canonical_ids),
        "canonical_demo_ids": canonical_ids,
        "reversed_or_simultaneous_demo_ids": reversed_ids,
        "incomplete_demo_ids": incomplete_ids,
        "p0_flicker_demo_ids": flicker_ids,
        "p0_seen_between_replans_but_current_false_demo_ids": hidden_between_replan_ids,
        "phase_latched_while_p0_current_false_samples": sum(
            item["replan_phase_latched_while_p0_current_false"] for item in demos
        ),
        "p0_seen_between_replans_but_current_false_samples": sum(
            item["replan_p0_seen_between_replans_but_current_false"] for item in demos
        ),
        "passes_order_threshold": len(canonical_ids) >= required_canonical,
        "demos": demos,
    }


def _validate_args(args: argparse.Namespace) -> tuple[list[int], list[int]]:
    task_ids = parse_index_spec(args.task_ids, minimum=0, maximum=9)
    for task_id in task_ids:
        get_subgoal_task_spec(task_id)
    episode_ids = parse_index_spec(args.episode_ids, minimum=0, maximum=49)
    if args.chunk_size != DEFAULT_ACTION_HORIZON:
        raise ValueError(f"this cache contract requires --chunk-size {DEFAULT_ACTION_HORIZON}")
    if args.image_size != EXPECTED_IMAGE_SIZE:
        raise ValueError(f"this cache contract requires --image-size {EXPECTED_IMAGE_SIZE}")
    if args.feature_batch_size < 1:
        raise ValueError("--feature-batch-size must be positive")
    if args.max_samples == 0 or args.max_samples < -1:
        raise ValueError("--max-samples must be -1 (unlimited) or positive")
    if args.settle_steps != 10:
        raise ValueError("regeneration parity requires exactly 10 settle steps")
    if args.min_canonical_demos < 1:
        raise ValueError("--min-canonical-demos must be positive")
    return task_ids, episode_ids


def main() -> None:
    args = parse_args()
    task_ids, episode_ids = _validate_args(args)
    _configure_runtime(args)

    from libero.libero import benchmark
    from turbovla.evaluation.policy import (
        get_libero_dummy_action,
        rotate_libero_image,
        state_from_libero_obs,
    )

    output = Path(args.output).expanduser().resolve()
    summary_path = (
        Path(args.summary_path).expanduser().resolve()
        if args.summary_path
        else output.with_suffix(".audit.json" if args.label_only else ".json")
    )
    if not args.label_only and output.exists() and not args.overwrite:
        raise FileExistsError(f"cache already exists: {output}; pass --overwrite to replace it")
    if summary_path.exists() and not args.overwrite:
        raise FileExistsError(f"summary already exists: {summary_path}; pass --overwrite to replace it")
    if not args.label_only:
        output.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    temp_output = output.with_name(output.name + ".inprogress")
    if not args.label_only and temp_output.exists():
        if not args.overwrite:
            raise FileExistsError(f"in-progress cache exists: {temp_output}")
        temp_output.unlink()

    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    dinov3_path = Path(args.dinov3_path).expanduser().resolve()
    bert_path = Path(args.bert_path).expanduser().resolve()
    stats_path = Path(args.stats_path).expanduser().resolve()
    raw_suite_root = Path(args.raw_hdf5_root).expanduser().resolve() / "libero_10"

    print("Hashing input provenance...", flush=True)
    sources: dict[str, Any] = {
        "raw_hdf5": {},
        "bddl": {},
    }
    for task_id in task_ids:
        raw_path = raw_suite_root / get_subgoal_task_spec(task_id).raw_hdf5_name
        sources["raw_hdf5"][str(task_id)] = source_record(raw_path)

    policy = None
    action_min = action_max = None
    normalize_gripper = False
    device = "not_used"
    if not args.label_only:
        from turbovla.evaluation.suite_policy import TurboVLAPolicy

        action_min, action_max, normalize_gripper = _load_stats(
            stats_path,
            args.stats_key,
            args.normalize_binary_gripper,
        )
        sources.update(
            {
                "checkpoint": source_record(checkpoint_path),
                "stats": source_record(stats_path),
                "dinov3": model_directory_record(dinov3_path),
                "bert": model_directory_record(bert_path),
            }
        )
        device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA cache generation requested but torch.cuda.is_available() is false")
        policy = TurboVLAPolicy(
            ckpt_path=str(checkpoint_path),
            dinov3_path=str(dinov3_path),
            bert_path=str(bert_path),
            stats_path=str(stats_path),
            stats_key=args.stats_key,
            normalize_binary_gripper=args.normalize_binary_gripper,
            device=device,
            precision=args.precision,
            allow_hf_download=False,
            verbose=True,
        )
        if policy.chunk_size != DEFAULT_ACTION_HORIZON:
            raise RuntimeError(
                f"checkpoint horizon is {policy.chunk_size}, expected {DEFAULT_ACTION_HORIZON}"
            )

    suite = benchmark.get_benchmark_dict()["libero_10"]()
    writer = None if args.label_only else CacheWriter(temp_output)
    task_summaries: dict[str, Any] = {}
    failed_order_tasks: list[int] = []
    state_contract = (
        {
            "source": "direct",
            "pre_action": "restore official raw states[source_action_index] independently",
            "post_action": (
                "restore states[source_action_index + 1] when present; execute only the final "
                "action when no next raw state exists"
            ),
            "settle_actions": 0,
            "action_alignment": "kept action j is supervised from its own raw pre-action state",
            "caveat": (
                "snapshots are evaluated independently in the current MuJoCo/LIBERO version; "
                "this preserves recorded state/action alignment but does not reproduce continuous dynamics"
            ),
        }
        if args.state_source == "direct"
        else {
            "source": "sequential",
            "pre_action": "reset to states[0], apply 10 dummy settle actions, then replay kept actions",
            "post_action": "step each kept action in the current simulator",
            "settle_actions": args.settle_steps,
            "action_alignment": "not guaranteed when current-version dynamics diverge from the recording",
            "caveat": (
                "diagnostic only: observed full replay produced fewer than 40 canonical demos per task"
            ),
        }
    )
    try:
        if writer is not None:
            writer.handle.attrs["format_version"] = CACHE_FORMAT_VERSION
            writer.handle.attrs["checkpoint_path"] = str(checkpoint_path)
            writer.handle.attrs["checkpoint_sha256"] = sources["checkpoint"]["sha256"]
            writer.handle.attrs["stats_path"] = str(stats_path)
            writer.handle.attrs["stats_sha256"] = sources["stats"]["sha256"]
            writer.handle.attrs["stats_key"] = args.stats_key
            writer.handle.attrs["image_size"] = args.image_size
            writer.handle.attrs["action_horizon"] = args.chunk_size
            writer.handle.attrs["feature_dtype"] = "float16"
            writer.handle.attrs["state_source"] = args.state_source
            writer.handle.attrs["state_contract_json"] = json.dumps(state_contract, sort_keys=True)
            writer.handle.attrs["split_contract"] = "demo_0..39=train,demo_40..49=val"
            writer.handle.attrs["render_contract"] = (
                "use_camera_obs=False; sim.render 256px; evaluation rotate_libero_image (180 degrees)"
            )

        for task_id in task_ids:
            spec = get_subgoal_task_spec(task_id)
            task = suite.get_task(task_id)
            if task.language != spec.task_description:
                raise ValueError(
                    f"task {task_id} description mismatch: {task.language!r} != {spec.task_description!r}"
                )
            env, bddl_path = _make_env(task, args.image_size, args.seed)
            sources["bddl"][str(task_id)] = source_record(bddl_path)
            raw_path = Path(sources["raw_hdf5"][str(task_id)]["path"])
            demo_summaries: list[dict[str, Any]] = []
            try:
                with h5py.File(raw_path, "r") as raw_file:
                    raw_data = raw_file["data"]
                    for demo_id in tqdm(episode_ids, desc=f"task {task_id} demos"):
                        demo_name = f"demo_{demo_id}"
                        if demo_name not in raw_data:
                            raise KeyError(f"{raw_path} does not contain {demo_name}")
                        demo_summary = _replay_demo(
                            env=env,
                            demo_group=raw_data[demo_name],
                            task_spec=spec,
                            task_id=task_id,
                            demo_id=demo_id,
                            args=args,
                            action_min=action_min,
                            action_max=action_max,
                            normalize_gripper=normalize_gripper,
                            policy=policy,
                            writer=writer,
                            rotate_image=rotate_libero_image,
                            state_from_obs=state_from_libero_obs,
                            dummy_action=get_libero_dummy_action(),
                        )
                        demo_summaries.append(demo_summary)
            finally:
                env.close()

            required = min(args.min_canonical_demos, len(episode_ids))
            audit = _task_audit(demo_summaries, required)
            task_summaries[str(task_id)] = {
                "spec": spec.as_dict(),
                "samples": sum(item["cached_samples"] for item in demo_summaries),
                "audit": audit,
            }
            if not audit["passes_order_threshold"]:
                failed_order_tasks.append(task_id)

        if writer is not None:
            writer.handle.attrs["task_specs_json"] = json.dumps(
                {str(task_id): get_subgoal_task_spec(task_id).as_dict() for task_id in task_ids},
                sort_keys=True,
            )
    finally:
        if writer is not None:
            writer.close()

    split_counts = {
        "train": sum(
            item["cached_samples"]
            for task in task_summaries.values()
            for item in task["audit"]["demos"]
            if item["demo_id"] <= TRAIN_DEMO_MAX
        ),
        "val": sum(
            item["cached_samples"]
            for task in task_summaries.values()
            for item in task["audit"]["demos"]
            if item["demo_id"] > TRAIN_DEMO_MAX
        ),
    }
    output_record = None
    if writer is not None:
        cache_path = temp_output
        if not failed_order_tasks:
            temp_output.replace(output)
            cache_path = output
        output_record = {
            "path": str(cache_path),
            "complete": not failed_order_tasks,
            "size_bytes": cache_path.stat().st_size,
            "sha256": sha256_file(cache_path),
        }
    summary = {
        "format": (
            "turbovla_subgoal_label_audit"
            if args.label_only
            else "turbovla_subgoal_replan_feature_cache"
        ),
        "format_version": CACHE_FORMAT_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "order_audit_failed" if failed_order_tasks else "complete",
        "failed_order_tasks": failed_order_tasks,
        "output": output_record,
        "sources": sources,
        "parameters": {
            "task_ids": task_ids,
            "episode_ids": episode_ids,
            "state_source": args.state_source,
            "label_only": args.label_only,
            "feature_batch_size": args.feature_batch_size,
            "max_samples": args.max_samples,
            "chunk_size": args.chunk_size,
            "image_size": args.image_size,
            "settle_steps": args.settle_steps,
            "noop_threshold": args.noop_threshold,
            "seed": args.seed,
            "precision": args.precision,
            "device": device,
            "stats_key": args.stats_key,
            "normalize_binary_gripper": normalize_gripper,
        },
        "state_contract": state_contract,
        "render_contract": {
            "use_camera_obs": False,
            "camera_names": list(CAMERA_NAMES),
            "explicit_render_resolution": [args.image_size, args.image_size],
            "rotation": "180 degrees via turbovla.evaluation.policy.rotate_libero_image",
            "parity": "explicit sim.render was byte-verified against use_camera_obs=True for both cameras",
        },
        "sample_count": split_counts["train"] + split_counts["val"],
        "split_counts": split_counts,
        "tasks": task_summaries,
        "field_contract": {
            "condition": "float16 [N,533,256], released full-instruction encode_condition",
            "state": "float32 [N,8], mixed-suite normalized",
            "actions": "float32 [N,12,7], mixed-suite normalized and last-action padded",
            "action_mask": "float32 [N,12]",
            "predicate_current": "uint8 [N,2], instantaneous kept pre-action predicates",
            "predicate_post_action": "uint8 [N,2], instantaneous kept post-action predicates",
            "p0_seen_since_previous_replan": "uint8 [N], audit-only; not a completion target",
            "phase_latched": "uint8 [N], persistent action phase at the cached pre-action boundary",
            "canonical_order": "uint8 [N], first predicate completed strictly before second",
            "action_label_valid": "uint8 [N], masks reversed/incomplete demos from phase-conditioned action loss",
            "split": "uint8 [N], 0=train and 1=val",
        },
    }
    temp_summary = summary_path.with_name(summary_path.name + ".inprogress")
    temp_summary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temp_summary.replace(summary_path)
    if writer is not None:
        print(f"Saved {summary['sample_count']} samples to {output_record['path']}")
    else:
        print(f"Audited {sum(len(task['audit']['demos']) for task in task_summaries.values())} demos")
    print(f"Saved summary to {summary_path}")
    if failed_order_tasks:
        retained = f"; cache retained at {temp_output}" if writer is not None else ""
        raise RuntimeError(
            f"canonical-order audit failed for task(s) {failed_order_tasks}{retained}; "
            f"summary saved at {summary_path}"
        )


if __name__ == "__main__":
    main()
