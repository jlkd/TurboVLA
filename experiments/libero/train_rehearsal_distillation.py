#!/usr/bin/env python3
"""Train one globally shared action head with target rehearsal and base distillation.

The preregistered primary arm starts from the released model with only the
continued-BC action-head tensors overlaid.  It then trains the existing action
head with an exact 50:50 effective-batch mix:

* tasks 0/6: expert action chunks from the audited direct-state cache;
* the other eight LIBERO-Long tasks: outputs of a frozen released-base action
  head on the same cached conditions and states.

All encoders and optional subgoal modules remain absent / frozen.  The merged
output has the exact standard released-checkpoint tensor schema.
"""

from __future__ import annotations

import argparse
import copy
from contextlib import nullcontext
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import random
from typing import Any, Iterator, Mapping, Sequence

import h5py
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Sampler

from experiments.libero.train_subgoal import (
    atomic_json_save,
    atomic_torch_save,
    checkpoint_state_dict,
    cosine_warmup_multiplier,
    masked_action_l1,
    seed_everything,
    sha256_file,
)


TARGET_TASK_IDS = (0, 6)
RETENTION_TASK_IDS = (1, 2, 3, 4, 5, 7, 8, 9)
ALL_TASK_IDS = tuple(range(10))
EXPECTED_CONDITION_SHAPE = (533, 256)
EXPECTED_STATE_SHAPE = (8,)
EXPECTED_ACTION_SHAPE = (12, 7)
STANDARD_TENSOR_COUNT = 672
ACTION_PREFIX = "action_head."
TARGET_SCREEN_EPISODES = {
    0: tuple(range(8)) + (10, 14, 18, 19, 21, 23, 27, 32, 39, 40, 41, 42, 45, 49),
    6: tuple(range(8)) + (11, 15, 27, 29, 32, 35, 49),
}
RETENTION_BASE_FAILURES = {
    1: (41, 46),
    2: (),
    3: (2,),
    4: (2, 11),
    5: (45,),
    7: (),
    8: (6, 12, 28),
    9: (30,),
}
RETENTION_GLOBAL_BC_REGRESSIONS = {
    1: (19,),
    2: (),
    3: (24, 32, 43),
    4: (6, 26, 31, 34, 38, 42),
    5: (25,),
    7: (),
    8: (39,),
    9: (5, 11, 13, 23, 29),
}
RETENTION_STABLE_SENTINELS = {task_id: (0, 1) for task_id in RETENTION_TASK_IDS}


@dataclass(frozen=True)
class CacheInfo:
    path: str
    checkpoint_sha256: str
    task_ids: tuple[int, ...]
    train_indices: np.ndarray
    val_indices: np.ndarray
    task_train_indices: dict[int, np.ndarray]
    task_val_indices: dict[int, np.ndarray]
    train_episodes: int
    val_episodes: int


class CachedRehearsalDataset(Dataset):
    """Lazy union of the target-expert and retention-distillation caches."""

    def __init__(
        self,
        target_cache: str | Path,
        retention_cache: str | Path,
        target_indices: Sequence[int],
        retention_indices: Sequence[int],
    ) -> None:
        self.paths = (
            str(Path(target_cache).expanduser().resolve()),
            str(Path(retention_cache).expanduser().resolve()),
        )
        self.entries = [
            *((0, int(index)) for index in target_indices),
            *((1, int(index)) for index in retention_indices),
        ]
        self._handles: list[h5py.File | None] = [None, None]
        self.task_positions: dict[int, list[int]] = {task_id: [] for task_id in ALL_TASK_IDS}
        source_task_ids = []
        for path in self.paths:
            with h5py.File(path, "r") as handle:
                source_task_ids.append(np.asarray(handle["samples/task_id"][:], dtype=np.int64))
        for position, (source, index) in enumerate(self.entries):
            task_id = int(source_task_ids[source][index])
            self.task_positions[task_id].append(position)

    def __len__(self) -> int:
        return len(self.entries)

    def _samples(self, source: int) -> h5py.Group:
        if self._handles[source] is None:
            self._handles[source] = h5py.File(self.paths[source], "r")
        return self._handles[source]["samples"]

    def __getitem__(self, item: int) -> dict[str, torch.Tensor]:
        source, index = self.entries[int(item)]
        samples = self._samples(source)
        is_target = source == 0
        if is_target:
            actions = np.asarray(samples["actions"][index], dtype=np.float32)
            action_mask = np.asarray(samples["action_mask"][index], dtype=np.float32)
            action_label_valid = float(samples["action_label_valid"][index])
        else:
            actions = np.zeros(EXPECTED_ACTION_SHAPE, dtype=np.float32)
            action_mask = np.ones(EXPECTED_ACTION_SHAPE[0], dtype=np.float32)
            action_label_valid = 1.0
        return {
            "condition": torch.from_numpy(np.asarray(samples["condition"][index])),
            "state": torch.from_numpy(np.asarray(samples["state"][index], dtype=np.float32)),
            "actions": torch.from_numpy(actions),
            "action_mask": torch.from_numpy(action_mask),
            "action_label_valid": torch.tensor(action_label_valid, dtype=torch.float32),
            "task_id": torch.tensor(int(samples["task_id"][index]), dtype=torch.long),
            "is_target": torch.tensor(is_target, dtype=torch.bool),
        }

    def close(self) -> None:
        for index, handle in enumerate(self._handles):
            if handle is not None:
                handle.close()
                self._handles[index] = None

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state["_handles"] = [None, None]
        return state

    def __del__(self) -> None:
        self.close()


class ExactRehearsalBatchSampler(Sampler[list[int]]):
    """Yield 8-row microbatches whose four-step total is the fixed 16+16 mix."""

    def __init__(
        self,
        task_positions: Mapping[int, Sequence[int]],
        *,
        optimizer_steps: int,
        seed: int,
    ) -> None:
        self.task_positions = {
            int(task_id): np.asarray(positions, dtype=np.int64)
            for task_id, positions in task_positions.items()
        }
        missing = [task_id for task_id in ALL_TASK_IDS if not len(self.task_positions.get(task_id, []))]
        if missing:
            raise ValueError(f"balanced sampler has no rows for tasks {missing}")
        if optimizer_steps < 1:
            raise ValueError("optimizer_steps must be positive")
        self.optimizer_steps = int(optimizer_steps)
        self.seed = int(seed)

    def __len__(self) -> int:
        return self.optimizer_steps * 4

    def __iter__(self) -> Iterator[list[int]]:
        rng = np.random.default_rng(self.seed)
        permutations: dict[int, np.ndarray] = {}
        offsets = {task_id: 0 for task_id in ALL_TASK_IDS}

        def take(task_id: int, count: int) -> list[int]:
            selected: list[int] = []
            while len(selected) < count:
                if task_id not in permutations or offsets[task_id] == len(permutations[task_id]):
                    permutations[task_id] = rng.permutation(self.task_positions[task_id])
                    offsets[task_id] = 0
                available = len(permutations[task_id]) - offsets[task_id]
                use = min(count - len(selected), available)
                start = offsets[task_id]
                selected.extend(permutations[task_id][start : start + use].tolist())
                offsets[task_id] += use
            return selected

        first_retention = RETENTION_TASK_IDS[:4]
        second_retention = RETENTION_TASK_IDS[4:]
        for microbatch_index in range(len(self)):
            batch = take(0, 2) + take(6, 2)
            retention_tasks = first_retention if microbatch_index % 2 == 0 else second_retention
            for task_id in retention_tasks:
                batch.extend(take(task_id, 1))
            rng.shuffle(batch)
            yield batch


def _strict_int_array(dataset: h5py.Dataset, name: str) -> np.ndarray:
    values = np.asarray(dataset[:])
    if not np.issubdtype(values.dtype, np.integer):
        raise ValueError(f"cache field {name} must have integer dtype")
    return values.astype(np.int64, copy=False)


def inspect_action_cache(
    path: str | Path,
    *,
    expected_task_ids: Sequence[int],
    base_sha256: str,
    require_expert_actions: bool,
    require_full_demos: bool = True,
) -> CacheInfo:
    resolved = Path(path).expanduser().resolve()
    with h5py.File(resolved, "r") as handle:
        if str(handle.attrs.get("state_source", "")) != "direct":
            raise ValueError(f"{resolved} must use state_source='direct'")
        cached_sha = str(handle.attrs.get("checkpoint_sha256", ""))
        if cached_sha.lower() != base_sha256.lower():
            raise ValueError(f"{resolved} checkpoint SHA256 does not match released base")
        if int(handle.attrs.get("action_horizon", 12)) != 12:
            raise ValueError(f"{resolved} must use action horizon 12")
        if "samples" not in handle:
            raise ValueError(f"{resolved} has no samples group")
        samples = handle["samples"]
        required = ["condition", "state", "task_id", "demo_id", "split"]
        if require_expert_actions:
            required.extend(("actions", "action_mask", "action_label_valid"))
        missing = [name for name in required if name not in samples]
        if missing:
            raise ValueError(f"{resolved} is missing fields {missing}")
        count = int(samples["condition"].shape[0])
        if count < 1 or any(int(samples[name].shape[0]) != count for name in required):
            raise ValueError(f"{resolved} has inconsistent or empty fields")
        if tuple(samples["condition"].shape[1:]) != EXPECTED_CONDITION_SHAPE:
            raise ValueError(f"{resolved} condition must be [N,533,256]")
        if tuple(samples["state"].shape[1:]) != EXPECTED_STATE_SHAPE:
            raise ValueError(f"{resolved} state must be [N,8]")
        if require_expert_actions:
            if tuple(samples["actions"].shape[1:]) != EXPECTED_ACTION_SHAPE:
                raise ValueError(f"{resolved} actions must be [N,12,7]")
            if tuple(samples["action_mask"].shape[1:]) != (12,):
                raise ValueError(f"{resolved} action_mask must be [N,12]")

        task_ids = _strict_int_array(samples["task_id"], "task_id")
        demo_ids = _strict_int_array(samples["demo_id"], "demo_id")
        split = _strict_int_array(samples["split"], "split")
        if require_expert_actions:
            action_valid = _strict_int_array(samples["action_label_valid"], "action_label_valid")
            if not set(np.unique(action_valid)).issubset({0, 1}):
                raise ValueError(f"{resolved} action_label_valid must be binary")
            if require_full_demos:
                invalid_pairs = set(
                    zip(task_ids[action_valid == 0].tolist(), demo_ids[action_valid == 0].tolist())
                )
                if invalid_pairs != {(6, 35)} or int((action_valid == 0).sum()) != 24:
                    raise ValueError(
                        f"{resolved} must preserve exactly 24 masked task-6 demo-35 rows"
                    )
        expected_tasks = tuple(int(task_id) for task_id in expected_task_ids)
        if set(np.unique(task_ids)) != set(expected_tasks):
            raise ValueError(
                f"{resolved} task IDs differ: expected {expected_tasks}, got {sorted(np.unique(task_ids))}"
            )
        if not set(np.unique(split)).issubset({0, 1}):
            raise ValueError(f"{resolved} split must use 0=train and 1=validation")
        task_train: dict[int, np.ndarray] = {}
        task_val: dict[int, np.ndarray] = {}
        episodes: set[tuple[int, int, int]] = set()
        for task_id in expected_tasks:
            task_mask = task_ids == task_id
            demos = set(demo_ids[task_mask].tolist())
            if require_full_demos and demos != set(range(50)):
                raise ValueError(f"{resolved} task {task_id} must contain demos 0..49 exactly")
            for demo_id in demos:
                codes = set(split[task_mask & (demo_ids == demo_id)].tolist())
                expected_code = 0 if demo_id < 40 else 1
                if codes != {expected_code}:
                    raise ValueError(
                        f"{resolved} task {task_id} demo {demo_id} violates the fixed split"
                    )
                episodes.add((task_id, demo_id, expected_code))
            task_train[task_id] = np.flatnonzero(task_mask & (split == 0))
            task_val[task_id] = np.flatnonzero(task_mask & (split == 1))
            if not len(task_train[task_id]) or not len(task_val[task_id]):
                raise ValueError(f"{resolved} task {task_id} has an empty split")
        train_indices = np.flatnonzero(split == 0)
        val_indices = np.flatnonzero(split == 1)
    return CacheInfo(
        path=str(resolved),
        checkpoint_sha256=cached_sha,
        task_ids=expected_tasks,
        train_indices=train_indices,
        val_indices=val_indices,
        task_train_indices=task_train,
        task_val_indices=task_val,
        train_episodes=sum(code == 0 for _, _, code in episodes),
        val_episodes=sum(code == 1 for _, _, code in episodes),
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--target-cache",
        default="outputs/subgoal_cache/long_tasks0_6_replan12_direct.hdf5",
    )
    parser.add_argument(
        "--retention-cache",
        default="outputs/subgoal_cache/long_offscope8_replan12_direct.hdf5",
    )
    parser.add_argument("--base-checkpoint", default="pretrained/TurboVLA/checkpoints/libero/long.pth")
    parser.add_argument(
        "--global-bc-checkpoint",
        default=(
            "outputs/subgoal_training/attention_seed42/"
            "continued_bc_attention_best_merged.pth"
        ),
    )
    parser.add_argument("--bert-path", default="pretrained/bert-base-uncased")
    parser.add_argument("--dinov3-path", default="pretrained/dinov3-vitb16")
    parser.add_argument("--output-dir", default="outputs/rehearsal_distillation/seed42")
    parser.add_argument("--run-name", default="long_globalbc_rehearsal_distill")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=600)
    parser.add_argument("--warmup-steps", type=int, default=50)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--val-every", type=int, default=25)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--min-target-gain-retained", type=float, default=0.90)
    parser.add_argument("--min-retention-drift-recovered", type=float, default=0.80)
    parser.add_argument("--drift-epsilon", type=float, default=1e-5)
    parser.add_argument("--precision", choices=("bf16_amp", "fp32"), default="bf16_amp")
    parser.add_argument("--device", default="")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if args.batch_size != 8 or args.grad_accum_steps != 4:
        parser.error("the preregistered sampler requires --batch-size 8 and --grad-accum-steps 4")
    for name in ("max_steps", "val_every", "log_every"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.warmup_steps < 0 or args.warmup_steps >= args.max_steps:
        if args.smoke and args.max_steps <= 2:
            args.warmup_steps = 0
        else:
            parser.error("require 0 <= --warmup-steps < --max-steps")
    if not 0.0 <= args.min_target_gain_retained <= 1.0:
        parser.error("--min-target-gain-retained must be in [0,1]")
    if not 0.0 <= args.min_retention_drift_recovered <= 1.0:
        parser.error("--min-retention-drift-recovered must be in [0,1]")
    return args


def standard_model_config(
    args: argparse.Namespace,
    model_config: Mapping[str, Any],
):
    from turbovla.models.configuration import TurboVLAConfig

    config = TurboVLAConfig.from_mapping(model_config)
    saved_config = config.to_dict()
    config.text.model_name_or_path = str(Path(args.bert_path).expanduser().resolve())
    config.text.local_files_only = True
    config.vision.model_name_or_path = str(Path(args.dinov3_path).expanduser().resolve())
    config.vision.local_files_only = True
    return config, saved_config


def extract_action_head(state: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    action = {name: tensor for name, tensor in state.items() if name.startswith(ACTION_PREFIX)}
    if not action:
        raise ValueError("checkpoint contains no action_head tensors")
    return action


def overlay_global_action_head(
    model: nn.Module,
    base_state: Mapping[str, torch.Tensor],
    global_state: Mapping[str, torch.Tensor],
) -> list[str]:
    base_action = extract_action_head(base_state)
    global_action = extract_action_head(global_state)
    if set(base_action) != set(global_action):
        raise RuntimeError("global-BC action-head tensor names differ from released base")
    for name in base_action:
        if base_action[name].shape != global_action[name].shape:
            raise RuntimeError(f"global-BC action tensor shape differs for {name}")
        if not torch.isfinite(global_action[name]).all():
            raise RuntimeError(f"global-BC action tensor is non-finite for {name}")
    incompatible = model.load_state_dict(global_action, strict=False)
    expected_missing = set(model.state_dict()) - set(global_action)
    if set(incompatible.missing_keys) != expected_missing or incompatible.unexpected_keys:
        raise RuntimeError("audited global-BC action-head overlay failed")
    return sorted(global_action)


def configure_trainable(model: nn.Module) -> list[str]:
    model.requires_grad_(False)
    model.action_head.requires_grad_(True)
    model.eval()
    model.action_head.train()
    names = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    if not names or any(not name.startswith(ACTION_PREFIX) for name in names):
        raise RuntimeError("only action_head parameters may be trainable")
    return names


def make_optimizer(
    action_head: nn.Module,
    *,
    lr: float,
    weight_decay: float,
) -> torch.optim.Optimizer:
    decay = [parameter for parameter in action_head.parameters() if parameter.ndim >= 2]
    no_decay = [parameter for parameter in action_head.parameters() if parameter.ndim < 2]
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": weight_decay, "name": "action_decay"},
            {"params": no_decay, "weight_decay": 0.0, "name": "action_no_decay"},
        ],
        lr=lr,
    )


def amp_context(device: torch.device, precision: str):
    if device.type == "cuda" and precision == "bf16_amp":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def move_batch(batch: Mapping[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {name: value.to(device, non_blocking=True) for name, value in batch.items()}


def compute_rehearsal_loss(
    student: nn.Module,
    teacher: nn.Module,
    batch: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    target_mask = batch["is_target"].bool()
    retention_mask = ~target_mask
    if not bool(target_mask.any()) or not bool(retention_mask.any()):
        raise ValueError("every rehearsal microbatch must contain target and retention rows")
    predicted = student(batch["condition"], batch["state"])
    with torch.inference_mode():
        teacher_actions = teacher(
            batch["condition"][retention_mask],
            batch["state"][retention_mask],
        )
    expert_loss, expert_numerator, expert_denominator = masked_action_l1(
        predicted[target_mask].float(),
        batch["actions"][target_mask].float(),
        batch["action_mask"][target_mask],
        batch["action_label_valid"][target_mask],
    )
    drift = (predicted[retention_mask].float() - teacher_actions.float()).abs()
    retention_numerator = drift.sum()
    retention_denominator = drift.new_tensor(float(drift.numel()))
    retention_loss = retention_numerator / retention_denominator.clamp_min(1.0)
    return {
        "loss": 0.5 * expert_loss + 0.5 * retention_loss,
        "target_expert_l1": expert_loss,
        "retention_teacher_l1": retention_loss,
        "target_numerator": expert_numerator,
        "target_denominator": expert_denominator,
        "retention_numerator": retention_numerator,
        "retention_denominator": retention_denominator,
    }


@torch.inference_mode()
def validate_heads(
    student: nn.Module,
    teacher: nn.Module,
    loader: DataLoader,
    *,
    device: torch.device,
    precision: str,
) -> dict[str, Any]:
    student.eval()
    teacher.eval()
    totals = {
        task_id: {"numerator": 0.0, "denominator": 0.0}
        for task_id in ALL_TASK_IDS
    }
    for raw_batch in loader:
        batch = move_batch(raw_batch, device)
        with amp_context(device, precision):
            predicted = student(batch["condition"], batch["state"])
            teacher_actions = teacher(batch["condition"], batch["state"])
        for task_id in ALL_TASK_IDS:
            mask = batch["task_id"] == task_id
            if not bool(mask.any()):
                continue
            if task_id in TARGET_TASK_IDS:
                _, numerator, denominator = masked_action_l1(
                    predicted[mask].float(),
                    batch["actions"][mask].float(),
                    batch["action_mask"][mask],
                    batch["action_label_valid"][mask],
                )
            else:
                difference = (predicted[mask].float() - teacher_actions[mask].float()).abs()
                numerator = difference.sum()
                denominator = difference.new_tensor(float(difference.numel()))
            totals[task_id]["numerator"] += float(numerator.item())
            totals[task_id]["denominator"] += float(denominator.item())
    per_task = {}
    for task_id, total in totals.items():
        if total["denominator"] <= 0:
            raise RuntimeError(f"validation has no valid labels for task {task_id}")
        per_task[str(task_id)] = total["numerator"] / total["denominator"]
    return {
        "target_expert_l1": {
            str(task_id): per_task[str(task_id)] for task_id in TARGET_TASK_IDS
        },
        "retention_teacher_l1": {
            str(task_id): per_task[str(task_id)] for task_id in RETENTION_TASK_IDS
        },
        "target_macro_l1": float(
            np.mean([per_task[str(task_id)] for task_id in TARGET_TASK_IDS])
        ),
        "retention_macro_l1": float(
            np.mean([per_task[str(task_id)] for task_id in RETENTION_TASK_IDS])
        ),
    }


def offline_gate(
    candidate: Mapping[str, Any],
    *,
    base_reference: Mapping[str, Any],
    global_reference: Mapping[str, Any],
    min_target_gain_retained: float = 0.90,
    min_retention_drift_recovered: float = 0.80,
    drift_epsilon: float = 1e-5,
) -> dict[str, Any]:
    target = {}
    target_violations = []
    for task_id in TARGET_TASK_IDS:
        key = str(task_id)
        base_l1 = float(base_reference["target_expert_l1"][key])
        global_l1 = float(global_reference["target_expert_l1"][key])
        candidate_l1 = float(candidate["target_expert_l1"][key])
        denominator = base_l1 - global_l1
        retained = (base_l1 - candidate_l1) / denominator if denominator > 0 else float("-inf")
        passed = denominator > 0 and retained >= min_target_gain_retained
        target[key] = {
            "base_l1": base_l1,
            "global_bc_l1": global_l1,
            "candidate_l1": candidate_l1,
            "global_bc_gain": denominator,
            "gain_retained": retained,
            "requirement": f">= {min_target_gain_retained:.2f}",
            "passed": passed,
        }
        target_violations.append(max(0.0, min_target_gain_retained - retained))

    retention = {}
    retention_violations = []
    for task_id in RETENTION_TASK_IDS:
        key = str(task_id)
        initial_drift = float(global_reference["retention_teacher_l1"][key])
        candidate_drift = float(candidate["retention_teacher_l1"][key])
        if initial_drift >= drift_epsilon:
            recovered = 1.0 - candidate_drift / initial_drift
            passed = recovered >= min_retention_drift_recovered
            violation = max(0.0, min_retention_drift_recovered - recovered)
            requirement = f">= {min_retention_drift_recovered:.2f} drift recovered"
        else:
            recovered = None
            passed = candidate_drift <= drift_epsilon
            violation = max(0.0, candidate_drift / drift_epsilon - 1.0)
            requirement = f"candidate drift <= {drift_epsilon:g}"
        retention[key] = {
            "global_bc_drift": initial_drift,
            "candidate_drift": candidate_drift,
            "drift_recovered": recovered,
            "requirement": requirement,
            "passed": passed,
        }
        retention_violations.append(violation)

    initial_macro = float(global_reference["retention_macro_l1"])
    candidate_macro = float(candidate["retention_macro_l1"])
    macro_recovered = 1.0 - candidate_macro / initial_macro if initial_macro > 0 else None
    macro_passed = (
        macro_recovered is not None and macro_recovered >= min_retention_drift_recovered
    )
    macro_violation = (
        max(0.0, min_retention_drift_recovered - macro_recovered)
        if macro_recovered is not None
        else float("inf")
    )
    passed = (
        all(item["passed"] for item in target.values())
        and all(item["passed"] for item in retention.values())
        and macro_passed
    )
    finite_retained = [item["gain_retained"] for item in target.values()]
    violation = float(sum(target_violations) + sum(retention_violations) + macro_violation)
    return {
        "passed": passed,
        "target": target,
        "retention": retention,
        "retention_macro": {
            "global_bc_drift": initial_macro,
            "candidate_drift": candidate_macro,
            "drift_recovered": macro_recovered,
            "requirement": f">= {min_retention_drift_recovered:.2f} drift recovered",
            "passed": macro_passed,
        },
        "min_target_gain_retained": min(finite_retained),
        "total_normalized_violation": violation,
        "selection_rule": (
            "feasible first; minimize retention macro drift; maximize minimum per-target "
            "gain retained; prefer earliest step"
        ),
    }


def selection_rank(gate: Mapping[str, Any], step: int) -> tuple[float, ...]:
    if gate["passed"]:
        return (
            0.0,
            float(gate["retention_macro"]["candidate_drift"]),
            -float(gate["min_target_gain_retained"]),
            float(step),
        )
    return (
        1.0,
        float(gate["total_normalized_violation"]),
        float(gate["retention_macro"]["candidate_drift"]),
        -float(gate["min_target_gain_retained"]),
        float(step),
    )


def rollout_preregistration() -> dict[str, Any]:
    retention_screen = {
        str(task_id): sorted(
            set(RETENTION_BASE_FAILURES[task_id])
            | set(RETENTION_GLOBAL_BC_REGRESSIONS[task_id])
            | set(RETENTION_STABLE_SENTINELS[task_id])
        )
        for task_id in RETENTION_TASK_IDS
    }
    return {
        "protocol": {
            "suite": "libero_10",
            "horizon": 12,
            "seed": 7,
            "precision": "bf16",
            "instruction_mode": "task",
            "phase_source": "none",
            "checkpoint_selection_uses_rollouts": False,
            "no_retry_or_hyperparameter_change_after_screen": True,
        },
        "enriched_screen": {
            "target_episode_ids": {
                str(task_id): list(episode_ids)
                for task_id, episode_ids in TARGET_SCREEN_EPISODES.items()
            },
            "retention_episode_ids": retention_screen,
            "episodes": sum(len(values) for values in TARGET_SCREEN_EPISODES.values())
            + sum(len(values) for values in retention_screen.values()),
            "cohort_note": (
                "Enriched 80-episode diagnostic, not an unbiased task success estimate: "
                "37 established target episodes plus 10 released-base retention failures, "
                "17 known global-BC retention regressions, and 16 fixed stable sentinels."
            ),
            "gates": [
                "target vs released: >=4/21 fixes, <=1/16 regressions, net >=+3, neither task negative",
                "target vs global BC / routed alpha1: paired net >=-1, neither task below -1",
                "retention vs released: <=1/33 success regressions, paired net >=0, no task below -1",
                "retention vs global BC: paired net >=+8",
                "all-screen vs routed alpha1: paired net >=0",
            ],
        },
        "full_evaluation": {
            "task_ids": list(ALL_TASK_IDS),
            "episode_ids": list(range(50)),
            "episodes": 500,
            "launch_condition": "all enriched-screen gates pass",
            "gates": [
                "aggregate >=478/500 (strictly above routed alpha1 477/500)",
                "target >=88/100, >=11/21 fixes, <=2/79 regressions, net >=+9 vs released",
                "each target task >=43/50; paired net vs global BC / routed alpha1 >=0 overall and >=-1/task",
                "retention >=390/400, <=1/390 regressions, net >=0 vs released, no retention task negative",
                "paired net vs routed alpha1 >=+1 and vs global continued BC >=+10",
            ],
        },
        "comparators": {
            "released_h12": "outputs/evaluation/long_50trials_mj332.log",
            "global_continued_bc": (
                "outputs/evaluation/subgoal_continued_bc_seed42/long_all10_50.json"
            ),
            "routed_alpha1_target": (
                "outputs/evaluation/routed_action_head_alpha100/full_tasks0_6_50.json"
            ),
            "routed_alpha1_retention": (
                "outputs/evaluation/routed_action_head_alpha100/full_offscope_8tasks_50.json"
            ),
        },
    }


def action_delta(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: tensor.detach().cpu().clone()
        for name, tensor in model.state_dict().items()
        if name.startswith(ACTION_PREFIX)
    }


def load_action_delta(model: nn.Module, state: Mapping[str, torch.Tensor]) -> None:
    expected = {name for name in model.state_dict() if name.startswith(ACTION_PREFIX)}
    if set(state) != expected:
        raise RuntimeError("action-head delta has an unexpected tensor set")
    incompatible = model.load_state_dict(dict(state), strict=False)
    if set(incompatible.missing_keys) != set(model.state_dict()) - expected or incompatible.unexpected_keys:
        raise RuntimeError("action-head delta failed audited load")


def run(args: argparse.Namespace) -> dict[str, Any]:
    os.environ.setdefault("USE_TF", "0")
    os.environ.setdefault("USE_FLAX", "0")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    seed_everything(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    base_path = Path(args.base_checkpoint).expanduser().resolve()
    global_path = Path(args.global_bc_checkpoint).expanduser().resolve()
    base_sha = sha256_file(base_path)
    global_sha = sha256_file(global_path)
    target_info = inspect_action_cache(
        args.target_cache,
        expected_task_ids=TARGET_TASK_IDS,
        base_sha256=base_sha,
        require_expert_actions=True,
        require_full_demos=not args.smoke,
    )
    retention_info = inspect_action_cache(
        args.retention_cache,
        expected_task_ids=RETENTION_TASK_IDS,
        base_sha256=base_sha,
        require_expert_actions=False,
        require_full_demos=not args.smoke,
    )

    base_payload = torch.load(base_path, map_location="cpu", weights_only=False)
    global_payload = torch.load(global_path, map_location="cpu", weights_only=False)
    if not isinstance(base_payload, Mapping) or not isinstance(global_payload, Mapping):
        raise ValueError("checkpoint payloads must be mappings")
    if str(global_payload.get("base_checkpoint_sha256", "")).lower() != base_sha.lower():
        raise ValueError("global-BC checkpoint provenance does not match released base")
    model_config = base_payload.get("model_config")
    if not isinstance(model_config, Mapping):
        raise ValueError("released base lacks model_config")
    config, saved_config = standard_model_config(args, model_config)
    from turbovla.models.turbovla import TurboVLA

    model = TurboVLA(config)
    base_state = checkpoint_state_dict(base_payload)
    if len(base_state) != STANDARD_TENSOR_COUNT:
        raise RuntimeError(
            f"released checkpoint must contain {STANDARD_TENSOR_COUNT} tensors, got {len(base_state)}"
        )
    model.load_state_dict(base_state, strict=True)
    teacher = copy.deepcopy(model.action_head).requires_grad_(False).eval()
    global_action_names = overlay_global_action_head(
        model,
        base_state,
        checkpoint_state_dict(global_payload),
    )
    trainable_names = configure_trainable(model)
    if set(trainable_names) != set(global_action_names):
        raise RuntimeError("trainable action-head tensor set differs from global-BC overlay")
    del global_payload

    train_dataset = CachedRehearsalDataset(
        target_info.path,
        retention_info.path,
        target_info.train_indices,
        retention_info.train_indices,
    )
    val_dataset = CachedRehearsalDataset(
        target_info.path,
        retention_info.path,
        target_info.val_indices,
        retention_info.val_indices,
    )
    sampler = ExactRehearsalBatchSampler(
        train_dataset.task_positions,
        optimizer_steps=args.max_steps,
        seed=args.seed,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=32,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    model.action_head.to(device)
    teacher.to(device)
    optimizer = make_optimizer(model.action_head, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: cosine_warmup_multiplier(
            step,
            args.warmup_steps,
            args.max_steps,
            args.min_lr_ratio,
        ),
    )
    base_reference = validate_heads(
        teacher,
        teacher,
        val_loader,
        device=device,
        precision=args.precision,
    )
    global_reference = validate_heads(
        model.action_head,
        teacher,
        val_loader,
        device=device,
        precision=args.precision,
    )

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    delta_path = output_dir / f"{args.run_name}_best_delta.pth"
    merged_path = output_dir / f"{args.run_name}_best_merged.pth"
    report_path = output_dir / f"{args.run_name}_training.json"
    if not args.overwrite:
        existing = [str(path) for path in (delta_path, merged_path, report_path) if path.exists()]
        if existing:
            raise FileExistsError(f"outputs exist; pass --overwrite: {existing}")

    print(
        f"target train/val={len(target_info.train_indices)}/{len(target_info.val_indices)}; "
        f"retention train/val={len(retention_info.train_indices)}/{len(retention_info.val_indices)}; "
        f"trainable tensors={len(trainable_names)}",
        flush=True,
    )
    iterator = iter(train_loader)
    history: list[dict[str, Any]] = []
    best_rank: tuple[float, ...] | None = None
    best_step = 0
    best_validation: dict[str, Any] | None = None
    best_gate: dict[str, Any] | None = None

    for step in range(1, args.max_steps + 1):
        model.action_head.train()
        teacher.eval()
        optimizer.zero_grad(set_to_none=True)
        train_target = train_retention = train_total = 0.0
        for _ in range(args.grad_accum_steps):
            raw_batch = next(iterator)
            batch = move_batch(raw_batch, device)
            with amp_context(device, args.precision):
                losses = compute_rehearsal_loss(model.action_head, teacher, batch)
                scaled = losses["loss"] / args.grad_accum_steps
            if not torch.isfinite(scaled):
                raise FloatingPointError(f"non-finite loss at step {step}")
            scaled.backward()
            train_total += float(losses["loss"].detach().item()) / args.grad_accum_steps
            train_target += (
                float(losses["target_expert_l1"].detach().item()) / args.grad_accum_steps
            )
            train_retention += (
                float(losses["retention_teacher_l1"].detach().item())
                / args.grad_accum_steps
            )
        torch.nn.utils.clip_grad_norm_(model.action_head.parameters(), args.max_grad_norm)
        optimizer.step()
        scheduler.step()
        if step == 1 or step % args.log_every == 0:
            print(
                f"step={step} loss={train_total:.6f} target={train_target:.6f} "
                f"retention={train_retention:.6f} lr={optimizer.param_groups[0]['lr']:.3e}",
                flush=True,
            )
        if step % args.val_every != 0 and step != args.max_steps:
            continue
        validation = validate_heads(
            model.action_head,
            teacher,
            val_loader,
            device=device,
            precision=args.precision,
        )
        gate = offline_gate(
            validation,
            base_reference=base_reference,
            global_reference=global_reference,
            min_target_gain_retained=args.min_target_gain_retained,
            min_retention_drift_recovered=args.min_retention_drift_recovered,
            drift_epsilon=args.drift_epsilon,
        )
        record = {"step": step, "validation": validation, "offline_gate": gate}
        history.append(record)
        rank = selection_rank(gate, step)
        print(
            f"val step={step} gate={'PASS' if gate['passed'] else 'FAIL'} "
            f"target_min_retained={gate['min_target_gain_retained']:.4f} "
            f"retention_recovered={gate['retention_macro']['drift_recovered']:.4f}",
            flush=True,
        )
        if best_rank is None or rank < best_rank:
            best_rank = rank
            best_step = step
            best_validation = validation
            best_gate = gate
            atomic_torch_save(
                {
                    "format_version": 1,
                    "kind": "turbovla_rehearsal_distillation_action_delta",
                    "global_step": step,
                    "base_checkpoint_sha256": base_sha,
                    "global_bc_checkpoint_sha256": global_sha,
                    "target_cache_checkpoint_sha256": target_info.checkpoint_sha256,
                    "retention_cache_checkpoint_sha256": retention_info.checkpoint_sha256,
                    "model_config": saved_config,
                    "model_state_dict": action_delta(model),
                    "validation": validation,
                    "offline_gate": gate,
                    "args": vars(args),
                },
                delta_path,
            )

    if best_validation is None or best_gate is None:
        raise RuntimeError("training produced no validation checkpoint")
    delta_payload = torch.load(delta_path, map_location="cpu", weights_only=False)
    load_action_delta(model, delta_payload["model_state_dict"])
    model.cpu()
    merged_state = model.state_dict()
    if set(merged_state) != set(base_state) or len(merged_state) != STANDARD_TENSOR_COUNT:
        raise RuntimeError("merged checkpoint does not match the standard 672-tensor schema")
    base_metadata = dict(base_payload.get("metadata", {}))
    atomic_torch_save(
        {
            "format_version": 3,
            "model_name": "TurboVLA",
            "model_config": saved_config,
            "global_step": best_step,
            "suite": base_payload.get("suite", "long"),
            "model_state_dict": merged_state,
            "base_checkpoint_sha256": base_sha,
            "metadata": {
                **base_metadata,
                "training": "global_bc_init_multitask_rehearsal_distillation",
                "base_checkpoint_sha256": base_sha,
                "global_bc_checkpoint": str(global_path),
                "global_bc_checkpoint_sha256": global_sha,
                "target_cache": target_info.path,
                "retention_cache": retention_info.path,
                "offline_gate_passed": bool(best_gate["passed"]),
                "sampling": "per optimizer step: task0=8, task6=8, each retention task=2",
            },
        },
        merged_path,
    )
    report = {
        "protocol": {
            "target_task_ids": list(TARGET_TASK_IDS),
            "retention_task_ids": list(RETENTION_TASK_IDS),
            "train_demos": list(range(40)),
            "validation_demos": list(range(40, 50)),
            "effective_batch": 32,
            "target_expert_rows_per_step": {"0": 8, "6": 8},
            "retention_teacher_rows_per_step": {
                str(task_id): 2 for task_id in RETENTION_TASK_IDS
            },
            "task6_action_label_valid_mask_preserved": True,
            "rollout_eligible": bool(best_gate["passed"]),
        },
        "rollout_preregistration": rollout_preregistration(),
        "best_step": best_step,
        "best_validation": best_validation,
        "best_offline_gate": best_gate,
        "reference_validation": {
            "released_base": base_reference,
            "global_bc_initialization": global_reference,
        },
        "history": history,
        "base_checkpoint": str(base_path),
        "base_checkpoint_sha256": base_sha,
        "global_bc_checkpoint": str(global_path),
        "global_bc_checkpoint_sha256": global_sha,
        "target_cache": target_info.path,
        "retention_cache": retention_info.path,
        "target_train_samples": len(target_info.train_indices),
        "target_val_samples": len(target_info.val_indices),
        "retention_train_samples": len(retention_info.train_indices),
        "retention_val_samples": len(retention_info.val_indices),
        "trainable_tensor_names": trainable_names,
        "delta_checkpoint": str(delta_path),
        "merged_checkpoint": str(merged_path),
        "merged_tensor_count": len(merged_state),
        "args": vars(args),
    }
    atomic_json_save(report, report_path)
    train_dataset.close()
    val_dataset.close()
    return report


def main(argv: Sequence[str] | None = None) -> None:
    run(parse_args(argv))


if __name__ == "__main__":
    main()
