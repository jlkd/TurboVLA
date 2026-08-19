#!/usr/bin/env python3
"""Continue two independent task-specialist action heads from joint continued BC.

This is the fixed, bounded follow-up to the routed action-head experiment.  It
uses the audited task-0/task-6 direct-state cache, initializes both specialists
from the same joint continued-BC action head, and lets each specialist see only
valid expert rows from its own task.  No encoder, interaction, completion, or
subgoal-conditioning parameter is instantiated for training or modified in the
merged outputs.

Checkpoint selection is offline and task-local: step 0 is eligible, and each
specialist independently selects the lowest held-out masked action L1.  The two
standard-schema merged checkpoints are intended to be evaluated only on their
recorded exact task instruction before they are packaged into a router.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import dataclass
import os
from pathlib import Path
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
from turbovla.subgoals import get_subgoal_task_spec


TARGET_TASK_IDS = (0, 6)
TARGET_INSTRUCTIONS = {
    task_id: get_subgoal_task_spec(task_id).task_description
    for task_id in TARGET_TASK_IDS
}
EXPECTED_CONDITION_SHAPE = (533, 256)
EXPECTED_STATE_SHAPE = (8,)
EXPECTED_ACTION_SHAPE = (12, 7)
STANDARD_TENSOR_COUNT = 672
ACTION_TENSOR_COUNT = 70
ACTION_PREFIX = "action_head."
ALLOWED_JOINT_EXTRA_PREFIXES = ("subgoal_film.", "completion_head.")
SCREEN_EPISODES = {
    0: tuple(range(8)) + (10, 14, 18, 19, 21, 23, 27, 32, 39, 40, 41, 42, 45, 49),
    6: tuple(range(8)) + (11, 12, 15, 27, 29, 32, 35, 38, 49),
}


@dataclass(frozen=True)
class CacheAudit:
    path: str
    checkpoint_sha256: str
    file_sha256: str
    task_train_indices: dict[int, np.ndarray]
    task_val_indices: dict[int, np.ndarray]
    task_valid_train_indices: dict[int, np.ndarray]
    task_valid_val_indices: dict[int, np.ndarray]
    invalid_pairs: tuple[tuple[int, int], ...]
    invalid_rows: int


class CachedTaskActions(Dataset):
    """Lazy expert-action rows for exactly one task and split."""

    def __init__(self, path: str | Path, indices: Sequence[int], task_id: int) -> None:
        self.path = str(Path(path).expanduser().resolve())
        self.indices = np.asarray(indices, dtype=np.int64)
        self.task_id = int(task_id)
        if not len(self.indices):
            raise ValueError(f"task {self.task_id} dataset is empty")
        self._handle: h5py.File | None = None

    def __len__(self) -> int:
        return int(self.indices.size)

    def _samples(self) -> h5py.Group:
        if self._handle is None:
            self._handle = h5py.File(self.path, "r")
        return self._handle["samples"]

    def __getitem__(self, item: int) -> dict[str, torch.Tensor]:
        samples = self._samples()
        index = int(self.indices[int(item)])
        task_id = int(samples["task_id"][index])
        valid = int(samples["action_label_valid"][index])
        if task_id != self.task_id or valid != 1:
            raise RuntimeError(
                f"audited task dataset returned task={task_id}, valid={valid}; "
                f"expected task={self.task_id}, valid=1"
            )
        return {
            "condition": torch.from_numpy(np.asarray(samples["condition"][index])),
            "state": torch.from_numpy(
                np.asarray(samples["state"][index], dtype=np.float32)
            ),
            "actions": torch.from_numpy(
                np.asarray(samples["actions"][index], dtype=np.float32)
            ),
            "action_mask": torch.from_numpy(
                np.asarray(samples["action_mask"][index], dtype=np.float32)
            ),
            "action_label_valid": torch.tensor(1.0, dtype=torch.float32),
            "task_id": torch.tensor(task_id, dtype=torch.long),
        }

    def close(self) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state["_handle"] = None
        return state

    def __del__(self) -> None:
        self.close()


class ExactTaskBatchSampler(Sampler[list[int]]):
    """Yield fixed-size task-local microbatches, cycling shuffled rows exactly."""

    def __init__(
        self,
        row_count: int,
        *,
        optimizer_steps: int,
        grad_accum_steps: int,
        microbatch_size: int,
        seed: int,
    ) -> None:
        if row_count < 1:
            raise ValueError("row_count must be positive")
        if optimizer_steps < 1 or grad_accum_steps < 1 or microbatch_size < 1:
            raise ValueError("sampler step and batch sizes must be positive")
        self.row_count = int(row_count)
        self.optimizer_steps = int(optimizer_steps)
        self.grad_accum_steps = int(grad_accum_steps)
        self.microbatch_size = int(microbatch_size)
        self.seed = int(seed)

    def __len__(self) -> int:
        return self.optimizer_steps * self.grad_accum_steps

    def __iter__(self) -> Iterator[list[int]]:
        rng = np.random.default_rng(self.seed)
        permutation = np.empty(0, dtype=np.int64)
        offset = 0

        def take(count: int) -> list[int]:
            nonlocal permutation, offset
            selected: list[int] = []
            while len(selected) < count:
                if offset == len(permutation):
                    permutation = rng.permutation(self.row_count)
                    offset = 0
                use = min(count - len(selected), len(permutation) - offset)
                selected.extend(permutation[offset : offset + use].tolist())
                offset += use
            return selected

        for _ in range(len(self)):
            yield take(self.microbatch_size)


def _strict_int_array(dataset: h5py.Dataset, name: str) -> np.ndarray:
    values = np.asarray(dataset[:])
    if not np.issubdtype(values.dtype, np.integer):
        raise ValueError(f"cache field {name} must have integer dtype")
    return values.astype(np.int64, copy=False)


def inspect_target_cache(
    path: str | Path,
    *,
    base_sha256: str,
    require_full_demos: bool = True,
) -> CacheAudit:
    """Audit the direct cache and return valid, task-local fixed-split rows."""

    resolved = Path(path).expanduser().resolve()
    with h5py.File(resolved, "r") as handle:
        if str(handle.attrs.get("state_source", "")) != "direct":
            raise ValueError("target cache must use state_source='direct'")
        cached_sha = str(handle.attrs.get("checkpoint_sha256", ""))
        if cached_sha.lower() != base_sha256.lower():
            raise ValueError("target cache checkpoint SHA256 does not match released base")
        if int(handle.attrs.get("action_horizon", 12)) != 12:
            raise ValueError("target cache must use action horizon 12")
        if "samples" not in handle:
            raise ValueError("target cache has no samples group")
        samples = handle["samples"]
        required = (
            "condition",
            "state",
            "actions",
            "action_mask",
            "action_label_valid",
            "task_id",
            "demo_id",
            "split",
        )
        missing = [name for name in required if name not in samples]
        if missing:
            raise ValueError(f"target cache is missing fields {missing}")
        count = int(samples["condition"].shape[0])
        if count < 1 or any(int(samples[name].shape[0]) != count for name in required):
            raise ValueError("target cache fields are empty or inconsistent")
        if tuple(samples["condition"].shape[1:]) != EXPECTED_CONDITION_SHAPE:
            raise ValueError("condition must be [N,533,256]")
        if tuple(samples["state"].shape[1:]) != EXPECTED_STATE_SHAPE:
            raise ValueError("state must be [N,8]")
        if tuple(samples["actions"].shape[1:]) != EXPECTED_ACTION_SHAPE:
            raise ValueError("actions must be [N,12,7]")
        if tuple(samples["action_mask"].shape[1:]) != (12,):
            raise ValueError("action_mask must be [N,12]")

        task_ids = _strict_int_array(samples["task_id"], "task_id")
        demo_ids = _strict_int_array(samples["demo_id"], "demo_id")
        split = _strict_int_array(samples["split"], "split")
        valid = _strict_int_array(samples["action_label_valid"], "action_label_valid")
        if set(np.unique(task_ids)) != set(TARGET_TASK_IDS):
            raise ValueError(
                f"target cache must contain tasks {TARGET_TASK_IDS}, got "
                f"{sorted(np.unique(task_ids).tolist())}"
            )
        if not set(np.unique(split)).issubset({0, 1}):
            raise ValueError("cache split must use 0=train and 1=validation")
        if not set(np.unique(valid)).issubset({0, 1}):
            raise ValueError("action_label_valid must be binary")
        if not np.isfinite(np.asarray(samples["action_mask"][:], dtype=np.float32)).all():
            raise ValueError("action_mask contains non-finite values")

        task_train: dict[int, np.ndarray] = {}
        task_val: dict[int, np.ndarray] = {}
        valid_train: dict[int, np.ndarray] = {}
        valid_val: dict[int, np.ndarray] = {}
        for task_id in TARGET_TASK_IDS:
            task_mask = task_ids == task_id
            demos = set(demo_ids[task_mask].tolist())
            if require_full_demos and demos != set(range(50)):
                raise ValueError(f"task {task_id} must contain demos 0..49 exactly")
            for demo_id in demos:
                codes = set(split[task_mask & (demo_ids == demo_id)].tolist())
                expected = 0 if demo_id < 40 else 1
                if codes != {expected}:
                    raise ValueError(
                        f"task {task_id} demo {demo_id} violates the fixed 0..39/40..49 split"
                    )
            task_train[task_id] = np.flatnonzero(task_mask & (split == 0))
            task_val[task_id] = np.flatnonzero(task_mask & (split == 1))
            valid_train[task_id] = np.flatnonzero(
                task_mask & (split == 0) & (valid == 1)
            )
            valid_val[task_id] = np.flatnonzero(
                task_mask & (split == 1) & (valid == 1)
            )
            if not len(valid_train[task_id]) or not len(valid_val[task_id]):
                raise ValueError(f"task {task_id} has an empty valid split")

        invalid_pairs = tuple(
            sorted(set(zip(task_ids[valid == 0].tolist(), demo_ids[valid == 0].tolist())))
        )
        invalid_rows = int((valid == 0).sum())
        if require_full_demos and (invalid_pairs != ((6, 35),) or invalid_rows != 24):
            raise ValueError("cache must preserve exactly 24 invalid task-6 demo-35 rows")

    return CacheAudit(
        path=str(resolved),
        checkpoint_sha256=cached_sha,
        file_sha256=sha256_file(resolved),
        task_train_indices=task_train,
        task_val_indices=task_val,
        task_valid_train_indices=valid_train,
        task_valid_val_indices=valid_val,
        invalid_pairs=invalid_pairs,
        invalid_rows=invalid_rows,
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--target-cache",
        default="outputs/subgoal_cache/long_tasks0_6_replan12_direct.hdf5",
    )
    parser.add_argument(
        "--base-checkpoint",
        default="pretrained/TurboVLA/checkpoints/libero/long.pth",
    )
    parser.add_argument(
        "--joint-bc-checkpoint",
        default=(
            "outputs/subgoal_training/attention_seed42/"
            "continued_bc_attention_best_merged.pth"
        ),
    )
    parser.add_argument("--output-dir", default="outputs/per_task_specialists/seed42")
    parser.add_argument("--run-name", default="long_tasks0_6_per_task_specialists")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--warmup-steps", type=int, default=20)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=3e-6)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--val-every", type=int, default=25)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--min-macro-gain", type=float, default=1e-4)
    parser.add_argument("--precision", choices=("bf16_amp", "fp32"), default="bf16_amp")
    parser.add_argument("--device", default="")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    if args.smoke:
        args.max_steps = 1
        args.warmup_steps = 0
        args.val_every = 1
        args.log_every = 1
    else:
        fixed = {
            "batch_size": 4,
            "grad_accum_steps": 4,
            "max_steps": 200,
            "warmup_steps": 20,
            "min_lr_ratio": 0.1,
            "lr": 3e-6,
            "weight_decay": 1e-4,
            "max_grad_norm": 1.0,
            "val_every": 25,
            "log_every": 10,
            "min_macro_gain": 1e-4,
            "seed": 42,
            "precision": "bf16_amp",
        }
        changed = {
            name: (getattr(args, name), expected)
            for name, expected in fixed.items()
            if getattr(args, name) != expected
        }
        if changed:
            parser.error(f"primary protocol is fixed; changed values: {changed}")
    if args.batch_size != 4 or args.grad_accum_steps != 4:
        parser.error("effective batch 16/head requires batch-size 4 and grad-accum-steps 4")
    if args.max_steps < 1 or args.val_every < 1 or args.log_every < 1:
        parser.error("step and logging intervals must be positive")
    if args.warmup_steps < 0 or args.warmup_steps >= args.max_steps:
        parser.error("require 0 <= warmup-steps < max-steps")
    if args.min_macro_gain < 0:
        parser.error("min-macro-gain must be nonnegative")
    return args


def normalized_core_config(payload: Mapping[str, Any]) -> dict[str, Any]:
    from turbovla.models.configuration import TurboVLAConfig

    raw = payload.get("model_config")
    if not isinstance(raw, Mapping):
        raise ValueError("checkpoint lacks model_config")
    normalized = TurboVLAConfig.from_mapping(raw).to_dict()
    return {
        name: normalized[name]
        for name in ("name", "text", "vision", "interaction", "action")
    }


def extract_action_state(state: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    action = {
        name[len(ACTION_PREFIX) :]: tensor.detach().cpu().clone()
        for name, tensor in state.items()
        if name.startswith(ACTION_PREFIX)
    }
    if len(action) != ACTION_TENSOR_COUNT:
        raise RuntimeError(
            f"expected {ACTION_TENSOR_COUNT} action tensors, got {len(action)}"
        )
    return action


def audit_checkpoint_sources(
    base_payload: Mapping[str, Any],
    joint_payload: Mapping[str, Any],
    *,
    base_sha256: str,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, Any]]:
    """Prove that the joint checkpoint changes only the source action head."""

    if str(joint_payload.get("base_checkpoint_sha256", "")).lower() != base_sha256.lower():
        raise ValueError("joint continued-BC provenance does not match released base")
    metadata = joint_payload.get("metadata")
    if not isinstance(metadata, Mapping):
        raise ValueError("joint continued-BC checkpoint lacks metadata")
    if metadata.get("arm") != "continued_bc" or metadata.get("train_action_head") is not True:
        raise ValueError("joint source must be a continued_bc action-head checkpoint")
    if str(metadata.get("base_checkpoint_sha256", "")).lower() != base_sha256.lower():
        raise ValueError("joint metadata base SHA256 does not match released base")
    if normalized_core_config(base_payload) != normalized_core_config(joint_payload):
        raise ValueError("base and joint continued-BC core configs differ")
    if base_payload.get("suite") != joint_payload.get("suite"):
        raise ValueError("base and joint continued-BC suites differ")

    base_state = checkpoint_state_dict(base_payload)
    joint_state = checkpoint_state_dict(joint_payload)
    if len(base_state) != STANDARD_TENSOR_COUNT:
        raise RuntimeError(
            f"released base must contain {STANDARD_TENSOR_COUNT} tensors, got {len(base_state)}"
        )
    base_action_names = {name for name in base_state if name.startswith(ACTION_PREFIX)}
    joint_action_names = {name for name in joint_state if name.startswith(ACTION_PREFIX)}
    if len(base_action_names) != ACTION_TENSOR_COUNT or base_action_names != joint_action_names:
        raise RuntimeError("base and joint action-head tensor sets differ")
    for name, base_tensor in base_state.items():
        joint_tensor = joint_state.get(name)
        if joint_tensor is None or joint_tensor.shape != base_tensor.shape:
            raise RuntimeError(f"joint source is missing or reshaped base tensor {name}")
        if name not in base_action_names and not torch.equal(base_tensor, joint_tensor):
            raise RuntimeError(f"joint source changed shared tensor {name}")
    extra = set(joint_state) - set(base_state)
    unexpected = sorted(
        name for name in extra if not name.startswith(ALLOWED_JOINT_EXTRA_PREFIXES)
    )
    if unexpected:
        raise RuntimeError(f"joint source contains unexpected tensors: {unexpected}")
    joint_action = extract_action_state(joint_state)
    for name, tensor in joint_action.items():
        base_tensor = base_state[f"{ACTION_PREFIX}{name}"]
        if tensor.shape != base_tensor.shape or tensor.dtype != base_tensor.dtype:
            raise RuntimeError(f"joint action tensor has incompatible schema: {name}")
        if tensor.is_floating_point() and not torch.isfinite(tensor).all():
            raise RuntimeError(f"joint action tensor is non-finite: {name}")
    audit = {
        "base_tensor_count": len(base_state),
        "joint_tensor_count": len(joint_state),
        "action_tensor_count": len(joint_action),
        "shared_tensor_count": len(base_state) - len(base_action_names),
        "shared_tensors_identical": True,
        "allowed_joint_extra_tensor_count": len(extra),
    }
    return dict(base_state), joint_action, audit


def build_action_head(
    model_config: Mapping[str, Any],
    initial_state: Mapping[str, torch.Tensor],
) -> nn.Module:
    from turbovla.models.action_head import TurboVLAActionHead
    from turbovla.models.configuration import TurboVLAConfig

    config = TurboVLAConfig.from_mapping(model_config)
    head = TurboVLAActionHead(
        config=config.action,
        hidden_dim=config.interaction.hidden_dim,
        nheads=config.interaction.nheads,
        dim_feedforward=config.interaction.dim_feedforward,
    )
    head.load_state_dict(dict(initial_state), strict=True)
    return head


def amp_context(device: torch.device, precision: str):
    if device.type == "cuda" and precision == "bf16_amp":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def move_batch(
    batch: Mapping[str, torch.Tensor],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    moved = {name: value.to(device, non_blocking=True) for name, value in batch.items()}
    if device.type == "cpu":
        moved["condition"] = moved["condition"].float()
    return moved


def compute_action_loss(
    head: nn.Module,
    batch: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    predicted = head(batch["condition"], batch["state"])
    loss, numerator, denominator = masked_action_l1(
        predicted.float(),
        batch["actions"].float(),
        batch["action_mask"],
        batch["action_label_valid"],
    )
    return {"loss": loss, "numerator": numerator, "denominator": denominator}


@torch.inference_mode()
def validate_action_head(
    head: nn.Module,
    loader: DataLoader,
    *,
    device: torch.device,
    precision: str,
) -> float:
    head.eval()
    numerator = denominator = 0.0
    for raw_batch in loader:
        batch = move_batch(raw_batch, device)
        with amp_context(device, precision):
            output = compute_action_loss(head, batch)
        numerator += float(output["numerator"].item())
        denominator += float(output["denominator"].item())
    if denominator <= 0:
        raise RuntimeError("validation has no valid action elements")
    return numerator / denominator


def make_optimizer(
    head: nn.Module,
    *,
    lr: float,
    weight_decay: float,
) -> torch.optim.Optimizer:
    decay = [parameter for parameter in head.parameters() if parameter.ndim >= 2]
    no_decay = [parameter for parameter in head.parameters() if parameter.ndim < 2]
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": weight_decay, "name": "action_decay"},
            {"params": no_decay, "weight_decay": 0.0, "name": "action_no_decay"},
        ],
        lr=lr,
    )


def clone_head_state(head: nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: tensor.detach().cpu().clone()
        for name, tensor in head.state_dict().items()
    }


def train_one_specialist(
    *,
    task_id: int,
    model_config: Mapping[str, Any],
    initial_state: Mapping[str, torch.Tensor],
    train_dataset: CachedTaskActions,
    val_dataset: CachedTaskActions,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Train and independently select one task head, including step 0."""

    seed_everything(args.seed)
    head = build_action_head(model_config, initial_state).to(device)
    head.requires_grad_(True)
    sampler = ExactTaskBatchSampler(
        len(train_dataset),
        optimizer_steps=args.max_steps,
        grad_accum_steps=args.grad_accum_steps,
        microbatch_size=args.batch_size,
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
    optimizer = make_optimizer(head, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: cosine_warmup_multiplier(
            step,
            args.warmup_steps,
            args.max_steps,
            args.min_lr_ratio,
        ),
    )

    step0_l1 = validate_action_head(
        head,
        val_loader,
        device=device,
        precision=args.precision,
    )
    best_l1 = float(step0_l1)
    best_step = 0
    best_state = clone_head_state(head)
    history: list[dict[str, Any]] = [
        {"step": 0, "validation_action_l1": best_l1, "selected": True}
    ]
    print(f"task={task_id} val step=0 action_l1={best_l1:.8f} selected", flush=True)

    iterator = iter(train_loader)
    for step in range(1, args.max_steps + 1):
        head.train()
        optimizer.zero_grad(set_to_none=True)
        train_numerator = train_denominator = 0.0
        for _ in range(args.grad_accum_steps):
            batch = move_batch(next(iterator), device)
            with amp_context(device, args.precision):
                output = compute_action_loss(head, batch)
                scaled = output["loss"] / args.grad_accum_steps
            if not torch.isfinite(scaled):
                raise FloatingPointError(f"task {task_id} has non-finite loss at step {step}")
            scaled.backward()
            train_numerator += float(output["numerator"].detach().item())
            train_denominator += float(output["denominator"].detach().item())
        torch.nn.utils.clip_grad_norm_(head.parameters(), args.max_grad_norm)
        optimizer.step()
        scheduler.step()
        if step == 1 or step % args.log_every == 0:
            train_l1 = train_numerator / max(1.0, train_denominator)
            print(
                f"task={task_id} step={step} train_l1={train_l1:.8f} "
                f"lr={optimizer.param_groups[0]['lr']:.3e}",
                flush=True,
            )
        if step % args.val_every != 0 and step != args.max_steps:
            continue
        validation_l1 = validate_action_head(
            head,
            val_loader,
            device=device,
            precision=args.precision,
        )
        selected = validation_l1 < best_l1
        if selected:
            best_l1 = float(validation_l1)
            best_step = step
            best_state = clone_head_state(head)
        history.append(
            {
                "step": step,
                "validation_action_l1": float(validation_l1),
                "selected": selected,
            }
        )
        print(
            f"task={task_id} val step={step} action_l1={validation_l1:.8f} "
            f"{'selected' if selected else 'not-selected'}",
            flush=True,
        )

    head.cpu()
    del head, optimizer, scheduler
    return best_state, {
        "task_id": task_id,
        "instruction": TARGET_INSTRUCTIONS[task_id],
        "step0_validation_action_l1": float(step0_l1),
        "best_validation_action_l1": float(best_l1),
        "gain": float(step0_l1 - best_l1),
        "best_step": int(best_step),
        "step0_eligible": True,
        "train_valid_rows": len(train_dataset),
        "val_valid_rows": len(val_dataset),
        "history": history,
    }


def offline_gate(
    task_results: Mapping[int | str, Mapping[str, Any]],
    *,
    min_macro_gain: float = 1e-4,
    tolerance: float = 1e-12,
) -> dict[str, Any]:
    per_task: dict[str, Any] = {}
    initial_values = []
    selected_values = []
    for task_id in TARGET_TASK_IDS:
        result = task_results.get(task_id, task_results.get(str(task_id)))
        if result is None:
            raise ValueError(f"missing task result {task_id}")
        initial = float(result["step0_validation_action_l1"])
        selected = float(result["best_validation_action_l1"])
        non_worse = selected <= initial + tolerance
        per_task[str(task_id)] = {
            "step0_l1": initial,
            "selected_l1": selected,
            "gain": initial - selected,
            "non_worse": non_worse,
        }
        initial_values.append(initial)
        selected_values.append(selected)
    macro_initial = float(np.mean(initial_values))
    macro_selected = float(np.mean(selected_values))
    macro_gain = macro_initial - macro_selected
    passed = all(value["non_worse"] for value in per_task.values()) and (
        macro_gain + tolerance >= min_macro_gain
    )
    return {
        "passed": bool(passed),
        "per_task": per_task,
        "macro_step0_l1": macro_initial,
        "macro_selected_l1": macro_selected,
        "macro_gain": macro_gain,
        "min_macro_gain": float(min_macro_gain),
        "requirements": {
            "each_task_non_worse_than_step0": True,
            "macro_absolute_l1_gain_at_least": float(min_macro_gain),
        },
    }


def prefixed_action_state(state: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    if len(state) != ACTION_TENSOR_COUNT:
        raise RuntimeError(
            f"specialist state must have {ACTION_TENSOR_COUNT} tensors, got {len(state)}"
        )
    return {f"{ACTION_PREFIX}{name}": tensor.detach().cpu().clone() for name, tensor in state.items()}


def merge_specialist_state(
    base_state: Mapping[str, torch.Tensor],
    specialist_state: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    specialist = prefixed_action_state(specialist_state)
    expected = {name for name in base_state if name.startswith(ACTION_PREFIX)}
    if set(specialist) != expected:
        raise RuntimeError("specialist action tensor set differs from released base")
    merged = dict(base_state)
    for name, tensor in specialist.items():
        base_tensor = base_state[name]
        if tensor.shape != base_tensor.shape or tensor.dtype != base_tensor.dtype:
            raise RuntimeError(f"specialist tensor schema mismatch: {name}")
        if tensor.is_floating_point() and not torch.isfinite(tensor).all():
            raise RuntimeError(f"specialist tensor is non-finite: {name}")
        merged[name] = tensor
    if set(merged) != set(base_state) or len(merged) != STANDARD_TENSOR_COUNT:
        raise RuntimeError("merged specialist does not have the standard base schema")
    for name, tensor in base_state.items():
        if not name.startswith(ACTION_PREFIX) and not torch.equal(merged[name], tensor):
            raise RuntimeError(f"merged specialist changed shared tensor {name}")
    return merged


def rollout_preregistration() -> dict[str, Any]:
    return {
        "protocol": {
            "suite": "libero_10",
            "horizon": 12,
            "seed": 7,
            "precision": "bf16",
            "instruction_mode": "task",
            "phase_source": "none",
            "checkpoint_selection_uses_rollouts": False,
            "one_seed_no_sweep": True,
        },
        "enriched_screen": {
            "episode_ids": {
                str(task_id): list(episodes)
                for task_id, episodes in SCREEN_EPISODES.items()
            },
            "episodes": 39,
            "launch_condition": "offline gate passes",
            "gates": [
                "combined >=29/39",
                "task 0 >=16/22 and task 6 >=12/17 versus shared control 16/22 and 11/17",
                "neither task has a negative paired net versus joint BC",
                "at most 2 released-baseline success sentinels regress",
            ],
        },
        "full_target_evaluation": {
            "task_ids": list(TARGET_TASK_IDS),
            "episode_ids": list(range(50)),
            "episodes": 100,
            "launch_condition": "all enriched-screen gates pass",
            "gates": [
                "combined >=90/100 versus current joint BC 88/100",
                "task 0 >=44/50 and task 6 >=44/50",
                "at most 2 released-baseline successes regress",
                "paired net >=+2 versus current joint BC",
            ],
        },
        "full_suite_gate_after_packaging": "at least 480/500 with released-head offscope parity",
    }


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
    joint_path = Path(args.joint_bc_checkpoint).expanduser().resolve()
    base_sha = sha256_file(base_path)
    joint_sha = sha256_file(joint_path)
    cache = inspect_target_cache(
        args.target_cache,
        base_sha256=base_sha,
        require_full_demos=True,
    )
    base_payload = torch.load(base_path, map_location="cpu", weights_only=False)
    joint_payload = torch.load(joint_path, map_location="cpu", weights_only=False)
    if not isinstance(base_payload, Mapping) or not isinstance(joint_payload, Mapping):
        raise ValueError("checkpoint payloads must be mappings")
    base_state, joint_action, source_audit = audit_checkpoint_sources(
        base_payload,
        joint_payload,
        base_sha256=base_sha,
    )
    raw_model_config = base_payload.get("model_config")
    if not isinstance(raw_model_config, Mapping):
        raise ValueError("released base checkpoint lacks model_config")
    model_config = dict(raw_model_config)
    del joint_payload

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    delta_paths = {
        task_id: output_dir / f"{args.run_name}_task{task_id}_best_delta.pth"
        for task_id in TARGET_TASK_IDS
    }
    merged_paths = {
        task_id: output_dir / f"{args.run_name}_task{task_id}_best_merged.pth"
        for task_id in TARGET_TASK_IDS
    }
    report_path = output_dir / f"{args.run_name}_training.json"
    all_outputs = [*delta_paths.values(), *merged_paths.values(), report_path]
    if not args.overwrite:
        existing = [str(path) for path in all_outputs if path.exists()]
        if existing:
            raise FileExistsError(f"outputs exist; pass --overwrite: {existing}")

    print(
        "audited source: "
        f"base={source_audit['base_tensor_count']} tensors, "
        f"joint={source_audit['joint_tensor_count']} tensors, "
        f"shared_identical={source_audit['shared_tensors_identical']}; "
        f"device={device} precision={args.precision}",
        flush=True,
    )
    selected_states: dict[int, dict[str, torch.Tensor]] = {}
    task_results: dict[int, dict[str, Any]] = {}
    for task_id in TARGET_TASK_IDS:
        train_dataset = CachedTaskActions(
            cache.path,
            cache.task_valid_train_indices[task_id],
            task_id,
        )
        val_dataset = CachedTaskActions(
            cache.path,
            cache.task_valid_val_indices[task_id],
            task_id,
        )
        try:
            selected_state, result = train_one_specialist(
                task_id=task_id,
                model_config=model_config,
                initial_state=joint_action,
                train_dataset=train_dataset,
                val_dataset=val_dataset,
                args=args,
                device=device,
            )
        finally:
            train_dataset.close()
            val_dataset.close()
        selected_states[task_id] = selected_state
        task_results[task_id] = result
        atomic_torch_save(
            {
                "format_version": 1,
                "kind": "turbovla_per_task_specialist_action_delta",
                "task_id": task_id,
                "task_instruction": TARGET_INSTRUCTIONS[task_id],
                "global_step": result["best_step"],
                "base_checkpoint_sha256": base_sha,
                "joint_bc_checkpoint_sha256": joint_sha,
                "cache_checkpoint_sha256": cache.checkpoint_sha256,
                "model_config": model_config,
                "model_state_dict": prefixed_action_state(selected_state),
                "validation": {
                    "step0_action_l1": result["step0_validation_action_l1"],
                    "selected_action_l1": result["best_validation_action_l1"],
                    "gain": result["gain"],
                },
                "args": vars(args),
            },
            delta_paths[task_id],
        )

    gate = offline_gate(task_results, min_macro_gain=args.min_macro_gain)
    base_metadata = dict(base_payload.get("metadata", {}))
    for task_id in TARGET_TASK_IDS:
        merged_state = merge_specialist_state(base_state, selected_states[task_id])
        atomic_torch_save(
            {
                "format_version": 3,
                "model_name": "TurboVLA",
                "model_config": model_config,
                "global_step": task_results[task_id]["best_step"],
                "suite": base_payload.get("suite", "long"),
                "model_state_dict": merged_state,
                "base_checkpoint_sha256": base_sha,
                "joint_bc_checkpoint_sha256": joint_sha,
                "metadata": {
                    **base_metadata,
                    "training": "per_task_specialist_continued_bc",
                    "task_id": task_id,
                    "task_instruction": TARGET_INSTRUCTIONS[task_id],
                    "base_checkpoint": str(base_path),
                    "base_checkpoint_sha256": base_sha,
                    "joint_bc_checkpoint": str(joint_path),
                    "joint_bc_checkpoint_sha256": joint_sha,
                    "target_cache": cache.path,
                    "target_cache_sha256": cache.file_sha256,
                    "step0_eligible": True,
                    "offline_gate_passed": bool(gate["passed"]),
                    "shared_tensors_identical_to_released_base": True,
                    "standard_tensor_count": len(merged_state),
                },
            },
            merged_paths[task_id],
        )

    report = {
        "protocol": {
            "kind": "per_task_specialist_continued_bc",
            "target_task_ids": list(TARGET_TASK_IDS),
            "initialization": "joint continued-BC action head",
            "loss": "pure valid-row masked expert action L1",
            "trainable_scope": "one independent action head per task",
            "shared_tensors_modified": False,
            "step0_eligible": True,
            "train_demos": list(range(40)),
            "validation_demos": list(range(40, 50)),
            "effective_batch_per_head": args.batch_size * args.grad_accum_steps,
            "rollout_eligible": bool(gate["passed"]),
        },
        "rollout_preregistration": rollout_preregistration(),
        "offline_gate": gate,
        "tasks": {str(task_id): result for task_id, result in task_results.items()},
        "source_audit": source_audit,
        "cache_audit": {
            "path": cache.path,
            "sha256": cache.file_sha256,
            "checkpoint_sha256": cache.checkpoint_sha256,
            "invalid_pairs": [list(pair) for pair in cache.invalid_pairs],
            "invalid_rows": cache.invalid_rows,
            "valid_train_rows": {
                str(task_id): len(cache.task_valid_train_indices[task_id])
                for task_id in TARGET_TASK_IDS
            },
            "valid_val_rows": {
                str(task_id): len(cache.task_valid_val_indices[task_id])
                for task_id in TARGET_TASK_IDS
            },
        },
        "base_checkpoint": str(base_path),
        "base_checkpoint_sha256": base_sha,
        "joint_bc_checkpoint": str(joint_path),
        "joint_bc_checkpoint_sha256": joint_sha,
        "delta_checkpoints": {
            str(task_id): str(path) for task_id, path in delta_paths.items()
        },
        "merged_checkpoints": {
            str(task_id): str(path) for task_id, path in merged_paths.items()
        },
        "args": vars(args),
    }
    atomic_json_save(report, report_path)
    print(
        f"offline gate={'PASS' if gate['passed'] else 'FAIL'} "
        f"macro_gain={gate['macro_gain']:.8f} required={args.min_macro_gain:.8f}",
        flush=True,
    )
    return report


def main(argv: Sequence[str] | None = None) -> None:
    run(parse_args(argv))


if __name__ == "__main__":
    main()
