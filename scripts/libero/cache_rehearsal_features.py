#!/usr/bin/env python3
"""Cache generic LIBERO-10 conditions and action chunks for rehearsal BC.

Unlike the subgoal cache, this cache has no predicate or ordering contract.
Every official demonstration supplies valid full-instruction behavior-cloning
labels.  Direct restoration pairs each kept action with its recorded state.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Sequence

import h5py
import numpy as np
import torch
from tqdm import tqdm

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from scripts.libero.cache_subgoal_features import (
    CAMERA_NAMES,
    EXPECTED_CONDITION_SHAPE,
    EXPECTED_IMAGE_SIZE,
    TRAIN_DEMO_MAX,
    _configure_runtime,
    _explicit_camera_pair,
    _load_stats,
    _make_env,
    _normalize_action_chunk,
    model_directory_record,
    source_record,
)
from turbovla.subgoals import (
    DEFAULT_ACTION_HORIZON,
    DEFAULT_NOOP_THRESHOLD,
    build_action_chunk,
    filter_noop_actions,
    parse_index_spec,
)


OFFSCOPE_TASK_IDS = (1, 2, 3, 4, 5, 7, 8, 9)
DEFAULT_TASK_IDS = ",".join(str(task_id) for task_id in OFFSCOPE_TASK_IDS)
EXPECTED_FULL_SAMPLE_COUNT = 9380
CACHE_FORMAT_VERSION = 1


@dataclass
class PendingSample:
    primary_image: np.ndarray
    wrist_image: np.ndarray
    raw_state: np.ndarray
    instruction: str
    actions: np.ndarray
    action_mask: np.ndarray
    task_id: int
    demo_id: int
    kept_step_index: int
    source_action_index: int


class RehearsalCacheWriter:
    """Append-only HDF5 writer for the common cached-action schema."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.handle = h5py.File(self.path, "w")
        self.samples = self.handle.create_group("samples")
        self.datasets: dict[str, h5py.Dataset] = {}
        self._create("condition", (0, *EXPECTED_CONDITION_SHAPE), np.float16, "lzf")
        self._create("state", (0, 8), np.float32)
        self._create("actions", (0, DEFAULT_ACTION_HORIZON, 7), np.float32, "lzf")
        self._create("action_mask", (0, DEFAULT_ACTION_HORIZON), np.float32)
        self._create("action_label_valid", (0,), np.uint8)
        self._create("task_id", (0,), np.int16)
        self._create("demo_id", (0,), np.int16)
        self._create("kept_step_index", (0,), np.int32)
        self._create("source_action_index", (0,), np.int32)
        self._create("split", (0,), np.uint8)

    def _create(
        self,
        name: str,
        shape: tuple[int, ...],
        dtype,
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
        missing = set(self.datasets).difference(values)
        extra = set(values).difference(self.datasets)
        if missing or extra:
            raise KeyError(
                f"append fields differ from cache schema: missing={sorted(missing)}, "
                f"extra={sorted(extra)}"
            )
        count = int(values["condition"].shape[0])
        if count < 1:
            return self.count, self.count
        for name, dataset in self.datasets.items():
            actual = tuple(np.asarray(values[name]).shape)
            expected = (count, *dataset.shape[1:])
            if actual != expected:
                raise ValueError(f"{name} has shape {actual}; expected {expected}")
        start, end = self.count, self.count + count
        for name, dataset in self.datasets.items():
            dataset.resize((end, *dataset.shape[1:]))
            dataset[start:end] = values[name]
        return start, end

    def close(self) -> None:
        self.handle.flush()
        self.handle.close()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-hdf5-root", default="/home/jykd/Downloads/LIBERO-datasets")
    parser.add_argument("--libero-root", default="/home/jykd/LIBERO")
    parser.add_argument("--checkpoint", default="pretrained/TurboVLA/checkpoints/libero/long.pth")
    parser.add_argument("--dinov3-path", default="pretrained/dinov3-vitb16")
    parser.add_argument("--bert-path", default="pretrained/bert-base-uncased")
    parser.add_argument("--stats-path", default="experiments/libero/configs/libero_all4_stats.json")
    parser.add_argument("--stats-key", default="libero_all4_no_noops")
    parser.add_argument(
        "--normalize-binary-gripper",
        default="auto",
        choices=("auto", "true", "false", "1", "0", "yes", "no"),
    )
    parser.add_argument("--task-ids", default=DEFAULT_TASK_IDS)
    parser.add_argument("--episode-ids", default="0:49")
    parser.add_argument(
        "--output",
        default="outputs/subgoal_cache/long_offscope8_replan12_direct.hdf5",
    )
    parser.add_argument("--summary-path", default="")
    parser.add_argument("--feature-batch-size", type=int, default=8)
    parser.add_argument("--max-samples", type=int, default=-1)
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
    args = parser.parse_args(argv)
    validate_args(args)
    return args


def validate_args(args: argparse.Namespace) -> tuple[list[int], list[int]]:
    task_ids = parse_index_spec(args.task_ids, minimum=0, maximum=9)
    episode_ids = parse_index_spec(args.episode_ids, minimum=0, maximum=49)
    unsupported = sorted(set(task_ids).difference(OFFSCOPE_TASK_IDS))
    if unsupported:
        raise ValueError(
            "retention cache is restricted to off-scope tasks "
            f"{list(OFFSCOPE_TASK_IDS)}; got {unsupported}"
        )
    if args.chunk_size != DEFAULT_ACTION_HORIZON:
        raise ValueError(f"cache contract requires --chunk-size {DEFAULT_ACTION_HORIZON}")
    if args.image_size != EXPECTED_IMAGE_SIZE:
        raise ValueError(f"cache contract requires --image-size {EXPECTED_IMAGE_SIZE}")
    if args.settle_steps != 10:
        raise ValueError("runtime parity requires --settle-steps 10")
    if args.feature_batch_size < 1:
        raise ValueError("--feature-batch-size must be positive")
    if args.max_samples == 0 or args.max_samples < -1:
        raise ValueError("--max-samples must be -1 or positive")
    return task_ids, episode_ids


def demo_boundaries(
    raw_actions: np.ndarray,
    *,
    chunk_size: int = DEFAULT_ACTION_HORIZON,
    noop_threshold: float = DEFAULT_NOOP_THRESHOLD,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    kept_source_indices, kept_actions = filter_noop_actions(
        raw_actions,
        threshold=noop_threshold,
    )
    boundary_indices = np.arange(0, len(kept_actions), chunk_size, dtype=np.int64)
    return kept_source_indices, kept_actions, boundary_indices


def raw_hdf5_path(raw_suite_root: str | Path, task: Any) -> Path:
    return Path(raw_suite_root) / f"{Path(task.bddl_file).stem}_demo.hdf5"


def _encode_and_append(
    pending: list[PendingSample],
    *,
    policy,
    writer: RehearsalCacheWriter,
) -> None:
    if not pending:
        return
    samples, normalized_states = policy._build_batch(
        [item.primary_image for item in pending],
        [item.wrist_image for item in pending],
        [item.raw_state for item in pending],
    )
    model_samples, _ = policy._prepare_model_inputs(samples, normalized_states)
    with torch.inference_mode():
        condition = policy.model.encode_condition(
            [item.instruction for item in pending],
            model_samples,
        )
    if tuple(condition.shape[1:]) != EXPECTED_CONDITION_SHAPE:
        raise RuntimeError(
            f"encode_condition returned {tuple(condition.shape)}, "
            f"expected [B,{EXPECTED_CONDITION_SHAPE[0]},{EXPECTED_CONDITION_SHAPE[1]}]"
        )
    count = len(pending)
    writer.append(
        {
            "condition": condition.detach().float().cpu().numpy().astype(np.float16),
            "state": normalized_states.detach().float().cpu().numpy().astype(np.float32),
            "actions": np.stack([item.actions for item in pending]).astype(np.float32),
            "action_mask": np.stack([item.action_mask for item in pending]).astype(np.float32),
            "action_label_valid": np.ones(count, dtype=np.uint8),
            "task_id": np.asarray([item.task_id for item in pending], dtype=np.int16),
            "demo_id": np.asarray([item.demo_id for item in pending], dtype=np.int16),
            "kept_step_index": np.asarray(
                [item.kept_step_index for item in pending], dtype=np.int32
            ),
            "source_action_index": np.asarray(
                [item.source_action_index for item in pending], dtype=np.int32
            ),
            "split": np.asarray(
                [0 if item.demo_id <= TRAIN_DEMO_MAX else 1 for item in pending],
                dtype=np.uint8,
            ),
        }
    )
    pending.clear()


def _cache_demo(
    *,
    env,
    demo_group,
    task_id: int,
    demo_id: int,
    instruction: str,
    args: argparse.Namespace,
    action_min: np.ndarray,
    action_max: np.ndarray,
    normalize_gripper: bool,
    policy,
    writer: RehearsalCacheWriter,
    pending: list[PendingSample],
    rotate_image,
    state_from_obs,
) -> dict[str, int]:
    raw_actions = np.asarray(demo_group["actions"], dtype=np.float32)
    raw_states = np.asarray(demo_group["states"], dtype=np.float64)
    if raw_actions.ndim != 2 or raw_actions.shape[1] != 7:
        raise ValueError(f"task {task_id} demo {demo_id} actions must be [T,7]")
    if raw_states.ndim != 2 or len(raw_states) != len(raw_actions):
        raise ValueError(f"task {task_id} demo {demo_id} action/state alignment is invalid")
    kept_sources, kept_actions, boundaries = demo_boundaries(
        raw_actions,
        chunk_size=args.chunk_size,
        noop_threshold=args.noop_threshold,
    )
    env.reset()
    cached = 0
    for kept_index_value in boundaries:
        if args.max_samples > 0 and writer.count + len(pending) >= args.max_samples:
            break
        kept_index = int(kept_index_value)
        source_index = int(kept_sources[kept_index])
        obs = env.set_init_state(raw_states[source_index])
        primary, wrist = _explicit_camera_pair(env, args.image_size, rotate_image)
        action_chunk, action_mask = build_action_chunk(
            kept_actions,
            kept_index,
            horizon=args.chunk_size,
        )
        pending.append(
            PendingSample(
                primary_image=primary,
                wrist_image=wrist,
                raw_state=state_from_obs(obs),
                instruction=instruction,
                actions=_normalize_action_chunk(
                    action_chunk,
                    action_min,
                    action_max,
                    normalize_gripper,
                ),
                action_mask=action_mask,
                task_id=task_id,
                demo_id=demo_id,
                kept_step_index=kept_index,
                source_action_index=source_index,
            )
        )
        cached += 1
        if len(pending) >= args.feature_batch_size:
            _encode_and_append(pending, policy=policy, writer=writer)
    return {
        "demo_id": demo_id,
        "raw_actions": len(raw_actions),
        "kept_actions": len(kept_actions),
        "available_samples": len(boundaries),
        "cached_samples": cached,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    task_ids, episode_ids = validate_args(args)
    _configure_runtime(args)
    from libero.libero import benchmark
    from turbovla.evaluation.policy import rotate_libero_image, state_from_libero_obs
    from turbovla.evaluation.suite_policy import TurboVLAPolicy

    output = Path(args.output).expanduser().resolve()
    summary_path = (
        Path(args.summary_path).expanduser().resolve()
        if args.summary_path
        else output.with_suffix(".json")
    )
    if summary_path == output:
        raise ValueError("--summary-path must differ from --output")
    if not args.overwrite:
        existing = [str(path) for path in (output, summary_path) if path.exists()]
        if existing:
            raise FileExistsError(f"outputs exist; pass --overwrite: {existing}")
    output.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".inprogress")
    if temporary.exists():
        if not args.overwrite:
            raise FileExistsError(f"in-progress cache exists: {temporary}")
        temporary.unlink()

    checkpoint = Path(args.checkpoint).expanduser().resolve()
    stats_path = Path(args.stats_path).expanduser().resolve()
    dinov3_path = Path(args.dinov3_path).expanduser().resolve()
    bert_path = Path(args.bert_path).expanduser().resolve()
    raw_suite_root = Path(args.raw_hdf5_root).expanduser().resolve() / "libero_10"
    action_min, action_max, normalize_gripper = _load_stats(
        stats_path,
        args.stats_key,
        args.normalize_binary_gripper,
    )
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA cache generation requested but CUDA is unavailable")

    sources: dict[str, Any] = {
        "checkpoint": source_record(checkpoint),
        "stats": source_record(stats_path),
        "dinov3": model_directory_record(dinov3_path),
        "bert": model_directory_record(bert_path),
        "raw_hdf5": {},
        "bddl": {},
    }
    policy = TurboVLAPolicy(
        ckpt_path=str(checkpoint),
        dinov3_path=str(dinov3_path),
        bert_path=str(bert_path),
        stats_path=str(stats_path),
        stats_key=args.stats_key,
        normalize_binary_gripper=args.normalize_binary_gripper,
        device=str(device),
        precision=args.precision,
        allow_hf_download=False,
        verbose=True,
    )
    suite = benchmark.get_benchmark_dict()["libero_10"]()
    writer = RehearsalCacheWriter(temporary)
    writer.handle.attrs.update(
        {
            "format_version": CACHE_FORMAT_VERSION,
            "cache_purpose": "retention_rehearsal_action_bc",
            "checkpoint_path": str(checkpoint),
            "checkpoint_sha256": sources["checkpoint"]["sha256"],
            "stats_path": str(stats_path),
            "stats_sha256": sources["stats"]["sha256"],
            "stats_key": args.stats_key,
            "state_source": "direct",
            "action_horizon": args.chunk_size,
            "image_size": args.image_size,
            "feature_dtype": "float16",
            "task_ids_json": json.dumps(task_ids),
            "expected_full_sample_count": EXPECTED_FULL_SAMPLE_COUNT,
            "split_contract": "demo_0..39=train,demo_40..49=val",
            "action_label_contract": "all official demonstration rows are valid",
        }
    )
    pending: list[PendingSample] = []
    task_summaries: dict[str, Any] = {}
    truncated = False
    progress = tqdm(
        total=len(task_ids) * len(episode_ids),
        desc="Caching off-scope demos",
        unit="demo",
        dynamic_ncols=True,
    )
    try:
        for task_id in task_ids:
            if args.max_samples > 0 and writer.count + len(pending) >= args.max_samples:
                break
            task = suite.get_task(task_id)
            raw_path = raw_hdf5_path(raw_suite_root, task)
            if not raw_path.is_file():
                raise FileNotFoundError(raw_path)
            sources["raw_hdf5"][str(task_id)] = source_record(raw_path)
            env, bddl_path = _make_env(task, args.image_size, args.seed)
            sources["bddl"][str(task_id)] = source_record(bddl_path)
            demos = []
            try:
                with h5py.File(raw_path, "r") as raw_file:
                    for demo_id in episode_ids:
                        if args.max_samples > 0 and writer.count + len(pending) >= args.max_samples:
                            break
                        name = f"demo_{demo_id}"
                        if name not in raw_file["data"]:
                            raise KeyError(f"{raw_path} does not contain {name}")
                        demos.append(
                            _cache_demo(
                                env=env,
                                demo_group=raw_file["data"][name],
                                task_id=task_id,
                                demo_id=demo_id,
                                instruction=task.language,
                                args=args,
                                action_min=action_min,
                                action_max=action_max,
                                normalize_gripper=normalize_gripper,
                                policy=policy,
                                writer=writer,
                                pending=pending,
                                rotate_image=rotate_libero_image,
                                state_from_obs=state_from_libero_obs,
                            )
                        )
                        progress.update(1)
                        progress.set_postfix(samples=writer.count + len(pending))
            finally:
                env.close()
            task_summaries[str(task_id)] = {
                "task_description": task.language,
                "raw_hdf5": str(raw_path),
                "demos": demos,
                "cached_samples": sum(item["cached_samples"] for item in demos),
            }
        _encode_and_append(pending, policy=policy, writer=writer)
        truncated = bool(args.max_samples > 0 and writer.count >= args.max_samples)
        writer.handle.attrs["truncated"] = truncated
    finally:
        progress.close()
        writer.close()

    with h5py.File(temporary, "r") as handle:
        splits = np.asarray(handle["samples/split"][:], dtype=np.uint8)
        labels = np.asarray(handle["samples/action_label_valid"][:], dtype=np.uint8)
        if not np.all(labels == 1):
            raise RuntimeError("internal action-label validity audit failed")
        is_full_cache = (
            set(task_ids) == set(OFFSCOPE_TASK_IDS)
            and set(episode_ids) == set(range(50))
            and args.max_samples < 0
        )
        if is_full_cache and len(splits) != EXPECTED_FULL_SAMPLE_COUNT:
            raise RuntimeError(
                f"full off-scope cache has {len(splits)} samples; "
                f"expected {EXPECTED_FULL_SAMPLE_COUNT}"
            )
    temporary.replace(output)
    summary = {
        "format": "turbovla_retention_rehearsal_action_cache",
        "format_version": CACHE_FORMAT_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "truncated" if truncated else "complete",
        "output": source_record(output),
        "sources": sources,
        "parameters": vars(args),
        "sample_count": int(len(splits)),
        "expected_full_sample_count": EXPECTED_FULL_SAMPLE_COUNT,
        "split_counts": {
            "train": int(np.sum(splits == 0)),
            "val": int(np.sum(splits == 1)),
        },
        "tasks": task_summaries,
        "field_contract": {
            "condition": "float16 [N,533,256], released full-task encode_condition",
            "state": "float32 [N,8], mixed-suite normalized",
            "actions": "float32 [N,12,7], expert chunks with last-action padding",
            "action_mask": "float32 [N,12], valid expert actions",
            "action_label_valid": "uint8 [N], always one for official demonstrations",
            "task_id": "int16 [N]",
            "demo_id": "int16 [N]",
            "split": "uint8 [N], episode-fixed train/validation membership",
        },
    }
    summary_temporary = summary_path.with_name(summary_path.name + ".inprogress")
    summary_temporary.write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    summary_temporary.replace(summary_path)
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    run(parse_args(argv))


if __name__ == "__main__":
    main()
