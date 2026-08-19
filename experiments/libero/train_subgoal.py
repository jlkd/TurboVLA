#!/usr/bin/env python3
"""Train TurboVLA subgoal tracking from cached LIBERO conditions.

The cache contains frozen full-instruction condition tokens, so this pilot only
runs the shared text encoder, optional FiLM adapter, completion head, and ACT
action head.  Train/validation membership is read from the cache and verified
to be fixed per (task_id, demo_id).
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import random
from typing import Any, Mapping, Sequence

import h5py
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from turbovla.subgoals import get_subgoal_task_spec


REQUIRED_FIELDS = (
    "condition",
    "state",
    "actions",
    "action_mask",
    "predicate_current",
    "phase_latched",
    "action_label_valid",
    "task_id",
    "demo_id",
    "kept_step_index",
    "split",
)
EXPECTED_CONDITION_SHAPE = (533, 256)
EXPECTED_ACTION_SHAPE = (12, 7)
NEW_PARAMETER_PREFIXES = ("subgoal_film.", "completion_head.")


@dataclass(frozen=True)
class CacheSplit:
    train_indices: np.ndarray
    val_indices: np.ndarray
    checkpoint_sha256: str
    action_horizon: int
    train_episodes: int
    val_episodes: int


class CachedConditionDataset(Dataset):
    """Lazy, worker-safe reader for one fixed cache split."""

    def __init__(self, path: str | Path, indices: Sequence[int]) -> None:
        self.path = str(Path(path).expanduser().resolve())
        self.indices = np.asarray(indices, dtype=np.int64)
        self._handle: h5py.File | None = None

    def __len__(self) -> int:
        return int(self.indices.size)

    def _samples(self) -> h5py.Group:
        if self._handle is None:
            self._handle = h5py.File(self.path, "r")
        return self._handle["samples"]

    def __getitem__(self, item: int) -> dict[str, torch.Tensor]:
        index = int(self.indices[item])
        samples = self._samples()
        return {
            "condition": torch.from_numpy(np.asarray(samples["condition"][index])),
            "state": torch.from_numpy(np.asarray(samples["state"][index], dtype=np.float32)),
            "actions": torch.from_numpy(np.asarray(samples["actions"][index], dtype=np.float32)),
            "action_mask": torch.from_numpy(np.asarray(samples["action_mask"][index], dtype=np.float32)),
            "predicate_current": torch.from_numpy(
                np.asarray(samples["predicate_current"][index], dtype=np.float32)
            ),
            "phase_latched": torch.tensor(int(samples["phase_latched"][index]), dtype=torch.bool),
            "action_label_valid": torch.tensor(
                float(samples["action_label_valid"][index]), dtype=torch.float32
            ),
            "task_id": torch.tensor(int(samples["task_id"][index]), dtype=torch.long),
            "demo_id": torch.tensor(int(samples["demo_id"][index]), dtype=torch.long),
            "kept_step_index": torch.tensor(
                int(samples["kept_step_index"][index]), dtype=torch.long
            ),
        }

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state["_handle"] = None
        return state

    def close(self) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None

    def __del__(self) -> None:
        self.close()


def sha256_file(path: str | Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def inspect_cache(path: str | Path, base_sha256: str | None = None) -> CacheSplit:
    with h5py.File(path, "r") as handle:
        if "samples" not in handle:
            raise ValueError("cache does not contain a 'samples' group")
        state_source = str(handle.attrs.get("state_source", ""))
        if state_source != "direct":
            raise ValueError(
                "cache state_source must be 'direct'; refusing sequential or unproven state caches"
            )
        samples = handle["samples"]
        missing = [name for name in REQUIRED_FIELDS if name not in samples]
        if missing:
            raise ValueError(f"cache is missing fields: {missing}")
        count = int(samples["condition"].shape[0])
        for name in REQUIRED_FIELDS:
            if int(samples[name].shape[0]) != count:
                raise ValueError(f"cache field {name!r} has inconsistent length")
        if tuple(samples["condition"].shape[1:]) != EXPECTED_CONDITION_SHAPE:
            raise ValueError(
                f"condition shape must be [N,{EXPECTED_CONDITION_SHAPE}], "
                f"got {samples['condition'].shape}"
            )
        if tuple(samples["actions"].shape[1:]) != EXPECTED_ACTION_SHAPE:
            raise ValueError(f"actions shape must be [N,{EXPECTED_ACTION_SHAPE}], got {samples['actions'].shape}")
        if tuple(samples["action_mask"].shape[1:]) != (EXPECTED_ACTION_SHAPE[0],):
            raise ValueError("action_mask must be [N,12]")
        if tuple(samples["predicate_current"].shape[1:]) != (2,):
            raise ValueError("predicate_current must be [N,2]")

        task_ids = np.asarray(samples["task_id"][:], dtype=np.int64)
        demo_ids = np.asarray(samples["demo_id"][:], dtype=np.int64)
        split = np.asarray(samples["split"][:], dtype=np.int64)
        if not set(np.unique(split)).issubset({0, 1}):
            raise ValueError("cache split codes must be 0=train or 1=validation")
        episode_splits: dict[tuple[int, int], int] = {}
        for task_id, demo_id, split_code in zip(task_ids, demo_ids, split):
            get_subgoal_task_spec(int(task_id))
            episode = (int(task_id), int(demo_id))
            previous = episode_splits.setdefault(episode, int(split_code))
            if previous != int(split_code):
                raise ValueError(f"episode {episode} appears in both train and validation")
        train_indices = np.flatnonzero(split == 0)
        val_indices = np.flatnonzero(split == 1)
        if train_indices.size == 0 or val_indices.size == 0:
            raise ValueError("cache must contain non-empty train and validation splits")
        cached_sha = str(handle.attrs.get("checkpoint_sha256", ""))
        if not cached_sha:
            raise ValueError("cache is missing checkpoint_sha256 provenance")
        if base_sha256 is not None and cached_sha.lower() != base_sha256.lower():
            raise ValueError("cache checkpoint SHA256 does not match --base-checkpoint")
        horizon = int(handle.attrs.get("action_horizon", EXPECTED_ACTION_SHAPE[0]))
        if horizon != EXPECTED_ACTION_SHAPE[0]:
            raise ValueError(f"cache action horizon must be 12, got {horizon}")
        train_episodes = sum(value == 0 for value in episode_splits.values())
        val_episodes = sum(value == 1 for value in episode_splits.values())
    return CacheSplit(
        train_indices=train_indices,
        val_indices=val_indices,
        checkpoint_sha256=cached_sha,
        action_horizon=horizon,
        train_episodes=train_episodes,
        val_episodes=val_episodes,
    )


def checkpoint_state_dict(payload: Any) -> dict[str, torch.Tensor]:
    if isinstance(payload, Mapping):
        for key in ("model_state_dict", "model", "state_dict"):
            value = payload.get(key)
            if isinstance(value, Mapping):
                return {
                    (name[7:] if name.startswith("module.") else name): tensor
                    for name, tensor in value.items()
                }
    raise ValueError("base checkpoint must contain model_state_dict/model/state_dict")


def audited_old_to_new_load(model: nn.Module, state: Mapping[str, torch.Tensor]) -> list[str]:
    incompatible = model.load_state_dict(dict(state), strict=False)
    expected_missing = {
        key for key in model.state_dict() if key.startswith(NEW_PARAMETER_PREFIXES)
    }
    actual_missing = set(incompatible.missing_keys)
    if actual_missing != expected_missing or incompatible.unexpected_keys:
        raise RuntimeError(
            "base checkpoint mismatch: "
            f"expected_missing={sorted(expected_missing)}, actual_missing={sorted(actual_missing)}, "
            f"unexpected={incompatible.unexpected_keys}"
        )
    return list(incompatible.missing_keys)


def train_completion_pos_weight(path: str | Path, indices: Sequence[int]) -> torch.Tensor:
    """Return per-query ``negative / positive`` weights from training rows only."""

    with h5py.File(path, "r") as handle:
        targets = np.asarray(handle["samples/predicate_current"][np.asarray(indices)], dtype=np.float64)
    positives = targets.sum(axis=0)
    negatives = targets.shape[0] - positives
    if np.any(positives <= 0) or np.any(negatives <= 0):
        raise ValueError(
            "each completion query needs positive and negative examples in the training split; "
            f"positives={positives.tolist()}, negatives={negatives.tolist()}"
        )
    return torch.tensor(negatives / positives, dtype=torch.float32)


def action_queries(task_ids: torch.Tensor, phase_latched: torch.Tensor) -> list[str]:
    tasks = task_ids.detach().cpu().tolist()
    phases = phase_latched.detach().cpu().tolist()
    return [
        get_subgoal_task_spec(int(task_id)).active_instructions[int(bool(phase))]
        for task_id, phase in zip(tasks, phases)
    ]


def completion_queries(task_ids: torch.Tensor) -> list[str]:
    queries: list[str] = []
    for task_id in task_ids.detach().cpu().tolist():
        queries.extend(get_subgoal_task_spec(int(task_id)).active_instructions)
    return queries


def masked_action_l1(
    predicted: torch.Tensor,
    target: torch.Tensor,
    action_mask: torch.Tensor,
    action_label_valid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if predicted.shape != target.shape or predicted.ndim != 3:
        raise ValueError(f"action tensors must share [B,H,A], got {predicted.shape} and {target.shape}")
    mask = action_mask.to(predicted.dtype) * action_label_valid.to(predicted.dtype).unsqueeze(1)
    numerator = (predicted - target).abs().mul(mask.unsqueeze(-1)).sum()
    denominator = mask.sum() * predicted.shape[-1]
    return numerator / denominator.clamp_min(1.0), numerator, denominator


def compute_losses(
    model: nn.Module,
    batch: Mapping[str, torch.Tensor],
    *,
    arm: str,
    train_action_head: bool,
    completion_weight: float,
    completion_pos_weight: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    if arm not in {"learned_tracker", "continued_bc"}:
        raise ValueError(f"unknown arm {arm!r}")
    condition = batch["condition"]
    repeated_condition = condition.repeat_interleave(2, dim=0)
    targets = batch["predicate_current"].reshape(-1).to(dtype=torch.float32)
    logits = model.predict_completion_from_condition(
        repeated_condition,
        completion_queries(batch["task_id"]),
    )
    element_pos_weight = None
    if completion_pos_weight is not None:
        if tuple(completion_pos_weight.shape) != (2,):
            raise ValueError("completion_pos_weight must contain one value per task query")
        element_pos_weight = completion_pos_weight.to(logits.device).repeat(condition.shape[0])
    completion_loss = F.binary_cross_entropy_with_logits(
        logits.float(),
        targets,
        pos_weight=element_pos_weight,
    )
    zero = completion_loss.new_zeros(())
    action_loss = zero
    action_numerator = zero
    action_denominator = zero
    if train_action_head:
        predicted = model.forward_from_condition(
            condition,
            batch["state"],
            action_queries(batch["task_id"], batch["phase_latched"]),
            apply_subgoal_conditioning=arm == "learned_tracker",
        )
        action_loss, action_numerator, action_denominator = masked_action_l1(
            predicted.float(),
            batch["actions"].float(),
            batch["action_mask"],
            batch["action_label_valid"],
        )
    return {
        "loss": action_loss + float(completion_weight) * completion_loss,
        "action_loss": action_loss,
        "completion_loss": completion_loss,
        "action_numerator": action_numerator,
        "action_denominator": action_denominator,
        "completion_logits": logits,
        "completion_targets": targets,
    }


def binary_auroc_auprc(targets: Sequence[float], scores: Sequence[float]) -> dict[str, float | int]:
    target = np.asarray(targets, dtype=np.int64).reshape(-1)
    score = np.asarray(scores, dtype=np.float64).reshape(-1)
    finite = np.isfinite(score)
    target, score = target[finite], score[finite]
    positives = int((target == 1).sum())
    negatives = int((target == 0).sum())
    if positives == 0 or negatives == 0:
        auroc = float("nan")
    else:
        order = np.argsort(score, kind="mergesort")
        sorted_score = score[order]
        ranks = np.arange(1, len(score) + 1, dtype=np.float64)
        start = 0
        while start < len(score):
            end = start + 1
            while end < len(score) and sorted_score[end] == sorted_score[start]:
                end += 1
            ranks[start:end] = ranks[start:end].mean()
            start = end
        rank_sum = ranks[np.asarray(target[order] == 1)].sum()
        auroc = float((rank_sum - positives * (positives + 1) / 2) / (positives * negatives))

    if positives == 0:
        auprc = float("nan")
    else:
        order = np.argsort(-score, kind="mergesort")
        sorted_score, sorted_target = score[order], target[order]
        true_positive = false_positive = previous_true_positive = 0
        auprc = 0.0
        start = 0
        while start < len(score):
            end = start + 1
            while end < len(score) and sorted_score[end] == sorted_score[start]:
                end += 1
            true_positive += int((sorted_target[start:end] == 1).sum())
            false_positive += int((sorted_target[start:end] == 0).sum())
            precision = true_positive / max(1, true_positive + false_positive)
            auprc += ((true_positive - previous_true_positive) / positives) * precision
            previous_true_positive = true_positive
            start = end
    return {
        "auroc": auroc,
        "auprc": float(auprc),
        "positives": positives,
        "negatives": negatives,
    }


def episode_threshold_metrics(
    scores: Sequence[float],
    phase_latched: Sequence[int],
    task_ids: Sequence[int],
    demo_ids: Sequence[int],
    kept_steps: Sequence[int],
    threshold: float,
    *,
    action_horizon: int = 12,
) -> dict[str, Any]:
    grouped: dict[tuple[int, int], list[tuple[int, float, int]]] = {}
    for score, phase, task, demo, step in zip(scores, phase_latched, task_ids, demo_ids, kept_steps):
        grouped.setdefault((int(task), int(demo)), []).append((int(step), float(score), int(phase)))
    early = misses = delayed = on_time = no_truth = 0
    signed_delays: list[float] = []
    episodes: list[dict[str, Any]] = []
    for (task, demo), rows in sorted(grouped.items()):
        rows.sort()
        true_row = next((row for row in rows if row[2]), None)
        predicted_row = next((row for row in rows if row[1] >= threshold), None)
        status = "on_time"
        delay = None
        if true_row is None:
            no_truth += 1
            status = "early" if predicted_row is not None else "no_transition"
            early += int(predicted_row is not None)
        elif predicted_row is None:
            misses += 1
            status = "miss"
        else:
            delay = (predicted_row[0] - true_row[0]) / float(action_horizon)
            signed_delays.append(delay)
            if delay < 0:
                early += 1
                status = "early"
            elif delay > 0:
                delayed += 1
                status = "delayed"
            else:
                on_time += 1
        episodes.append(
            {"task_id": task, "demo_id": demo, "status": status, "delay_replans": delay}
        )
    count = len(grouped)
    eligible = count - no_truth
    positive_delays = [value for value in signed_delays if value > 0]
    return {
        "threshold": float(threshold),
        "episodes": count,
        "eligible_episodes": eligible,
        "early": early,
        "misses": misses,
        "delayed": delayed,
        "on_time": on_time,
        "no_ground_truth_transition": no_truth,
        "early_rate": early / max(1, count),
        "miss_rate": misses / max(1, eligible),
        "mean_signed_delay_replans": float(np.mean(signed_delays)) if signed_delays else None,
        "mean_positive_delay_replans": float(np.mean(positive_delays)) if positive_delays else 0.0,
        "per_episode": episodes,
    }


def select_validation_threshold(
    scores: Sequence[float],
    phase_latched: Sequence[int],
    task_ids: Sequence[int],
    demo_ids: Sequence[int],
    kept_steps: Sequence[int],
    *,
    action_horizon: int = 12,
) -> dict[str, Any]:
    values = np.asarray(scores, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        raise ValueError("cannot select a threshold without finite validation scores")
    candidates = np.unique(np.concatenate(([0.0, 1.0], np.clip(values, 0.0, 1.0))))
    evaluated: list[dict[str, Any]] = []
    for threshold in candidates:
        metrics = episode_threshold_metrics(
            scores,
            phase_latched,
            task_ids,
            demo_ids,
            kept_steps,
            float(threshold),
            action_horizon=action_horizon,
        )
        evaluated.append(metrics)

    feasible = [metrics for metrics in evaluated if metrics["early_rate"] <= 0.02]
    if feasible:
        best = min(
            feasible,
            key=lambda metrics: (
                metrics["miss_rate"],
                metrics["mean_positive_delay_replans"],
                -metrics["threshold"],
            ),
        )
        best["early_gate_feasible"] = True
        best["selection_cost"] = None
        best["selection_rule"] = (
            "require early_rate <= 0.02; then minimize miss_rate, positive delay, "
            "and prefer higher threshold"
        )
    else:
        best = min(
            evaluated,
            key=lambda metrics: (
                2.0 * metrics["early_rate"] + 2.0 * metrics["miss_rate"],
                metrics["mean_positive_delay_replans"],
                -metrics["threshold"],
            ),
        )
        best["early_gate_feasible"] = False
        best["selection_cost"] = float(
            2.0 * best["early_rate"]
            + 2.0 * best["miss_rate"]
            + 0.1 * best["mean_positive_delay_replans"]
        )
        best["selection_rule"] = (
            "no candidate met early_rate <= 0.02; fallback minimizes early+miss rates, "
            "then positive delay, then prefers higher threshold"
        )
    return best


def cosine_warmup_multiplier(step: int, warmup_steps: int, total_steps: int, min_ratio: float) -> float:
    if total_steps < 1 or warmup_steps < 0 or warmup_steps >= total_steps:
        raise ValueError("require 0 <= warmup_steps < total_steps")
    if warmup_steps and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps - 1)
    progress = min(1.0, max(0.0, progress))
    return float(min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress)))


def configure_trainable(model: nn.Module, train_action_head: bool) -> list[str]:
    model.requires_grad_(False)
    for module_name in ("subgoal_film", "completion_head"):
        module = getattr(model, module_name, None)
        if module is None:
            raise RuntimeError(f"enabled model is missing {module_name}")
        module.requires_grad_(True)
    if train_action_head:
        model.action_head.requires_grad_(True)
    return [name for name, parameter in model.named_parameters() if parameter.requires_grad]


def set_cached_train_mode(model: nn.Module) -> None:
    """Enable train mode on learned heads while keeping the frozen BERT deterministic."""

    model.train()
    model.text_encoder.eval()


def make_optimizer(
    model: nn.Module,
    *,
    action_lr: float,
    subgoal_lr: float,
    weight_decay: float,
) -> torch.optim.Optimizer:
    buckets: dict[tuple[str, bool], list[nn.Parameter]] = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        scope = "action" if name.startswith("action_head.") else "subgoal"
        use_decay = parameter.ndim >= 2
        buckets.setdefault((scope, use_decay), []).append(parameter)
    groups = []
    for scope in ("subgoal", "action"):
        for use_decay in (True, False):
            parameters = buckets.get((scope, use_decay), [])
            if parameters:
                groups.append(
                    {
                        "params": parameters,
                        "lr": action_lr if scope == "action" else subgoal_lr,
                        "weight_decay": weight_decay if use_decay else 0.0,
                        "name": f"{scope}_{'decay' if use_decay else 'no_decay'}",
                    }
                )
    return torch.optim.AdamW(groups)


def move_batch(batch: Mapping[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def amp_context(device: torch.device, precision: str):
    if precision == "bf16_amp" and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def validate(
    model: nn.Module,
    loader: DataLoader,
    *,
    device: torch.device,
    precision: str,
    arm: str,
    train_action_head: bool,
    completion_weight: float,
    completion_pos_weight: torch.Tensor,
    action_horizon: int,
) -> dict[str, Any]:
    model.eval()
    action_numerator = action_denominator = completion_sum = 0.0
    completion_count = 0
    all_scores: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    first_scores: list[float] = []
    phases: list[int] = []
    tasks: list[int] = []
    demos: list[int] = []
    steps: list[int] = []
    with torch.inference_mode():
        for raw_batch in loader:
            batch = move_batch(raw_batch, device)
            with amp_context(device, precision):
                output = compute_losses(
                    model,
                    batch,
                    arm=arm,
                    train_action_head=train_action_head,
                    completion_weight=completion_weight,
                    completion_pos_weight=completion_pos_weight,
                )
            action_numerator += float(output["action_numerator"].item())
            action_denominator += float(output["action_denominator"].item())
            targets = output["completion_targets"].detach().cpu().numpy().reshape(-1, 2)
            scores = output["completion_logits"].float().sigmoid().detach().cpu().numpy().reshape(-1, 2)
            completion_sum += float(output["completion_loss"].item()) * targets.size
            completion_count += int(targets.size)
            all_targets.append(targets)
            all_scores.append(scores)
            first_scores.extend(scores[:, 0].tolist())
            phases.extend(batch["phase_latched"].int().cpu().tolist())
            tasks.extend(batch["task_id"].cpu().tolist())
            demos.extend(batch["demo_id"].cpu().tolist())
            steps.extend(batch["kept_step_index"].cpu().tolist())
    target_array = np.concatenate(all_targets)
    score_array = np.concatenate(all_scores)
    action_l1 = action_numerator / max(1.0, action_denominator) if train_action_head else 0.0
    completion_bce = completion_sum / max(1, completion_count)
    metrics = {
        "loss": action_l1 + completion_weight * completion_bce,
        "action_l1": action_l1,
        "completion_bce": completion_bce,
        "completion_overall": binary_auroc_auprc(target_array.reshape(-1), score_array.reshape(-1)),
        "completion_first": binary_auroc_auprc(target_array[:, 0], score_array[:, 0]),
        "completion_second": binary_auroc_auprc(target_array[:, 1], score_array[:, 1]),
    }
    metrics["first_subgoal_threshold"] = select_validation_threshold(
        first_scores,
        phases,
        tasks,
        demos,
        steps,
        action_horizon=action_horizon,
    )
    return metrics


def atomic_torch_save(payload: Any, path: Path) -> None:
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def atomic_json_save(payload: Any, path: Path) -> None:
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=True), encoding="utf-8")
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def delta_state_dict(model: nn.Module, trainable_names: Sequence[str]) -> dict[str, torch.Tensor]:
    state = model.state_dict()
    return {name: state[name].detach().cpu().clone() for name in trainable_names}


def load_delta(model: nn.Module, delta: Mapping[str, torch.Tensor]) -> None:
    unexpected = set(delta) - set(model.state_dict())
    if unexpected:
        raise RuntimeError(f"delta contains unknown keys: {sorted(unexpected)}")
    incompatible = model.load_state_dict(dict(delta), strict=False)
    if incompatible.unexpected_keys:
        raise RuntimeError(f"delta load had unexpected keys: {incompatible.unexpected_keys}")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache",
        default="outputs/subgoal_cache/long_tasks0_6_replan12_direct.hdf5",
    )
    parser.add_argument("--base-checkpoint", default="pretrained/TurboVLA/checkpoints/libero/long.pth")
    parser.add_argument("--bert-path", default="pretrained/bert-base-uncased")
    parser.add_argument("--dinov3-path", default="pretrained/dinov3-vitb16")
    parser.add_argument("--output-dir", default="outputs/subgoal_training")
    parser.add_argument("--run-name", default="")
    parser.add_argument("--arm", choices=("learned_tracker", "continued_bc"), default="learned_tracker")
    parser.add_argument("--train-action-head", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=600)
    parser.add_argument("--warmup-steps", type=int, default=30)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--action-lr", type=float, default=1e-5)
    parser.add_argument("--subgoal-lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--completion-weight", type=float, default=0.1)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--val-every", type=int, default=25)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--early-stopping-patience", type=int, default=8)
    parser.add_argument("--min-delta", type=float, default=0.0)
    parser.add_argument("--adapter-hidden-dim", type=int, default=256)
    parser.add_argument("--completion-hidden-dim", type=int, default=256)
    parser.add_argument(
        "--completion-arch",
        choices=("mean_mlp", "attention"),
        default="mean_mlp",
    )
    parser.add_argument("--completion-nheads", type=int, default=8)
    parser.add_argument("--precision", choices=("bf16_amp", "fp32"), default="bf16_amp")
    parser.add_argument("--device", default="")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    positive = ("batch_size", "grad_accum_steps", "max_steps", "val_every", "log_every")
    for name in positive:
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.warmup_steps < 0 or args.warmup_steps >= args.max_steps:
        if args.max_steps == 1 and args.warmup_steps == 30:
            args.warmup_steps = 0
        else:
            parser.error("require 0 <= --warmup-steps < --max-steps")
    return args


def enabled_model_config(
    args: argparse.Namespace,
    model_config: Mapping[str, Any],
):
    from turbovla.models.configuration import SubgoalConfig, TurboVLAConfig

    config = TurboVLAConfig.from_mapping(model_config)
    config.subgoal = SubgoalConfig(
        enabled=True,
        adapter_hidden_dim=args.adapter_hidden_dim,
        completion_hidden_dim=args.completion_hidden_dim,
        completion_arch=args.completion_arch,
        completion_nheads=args.completion_nheads,
    )
    config.__post_init__()
    saved_config = config.to_dict()
    config.text.model_name_or_path = str(Path(args.bert_path).expanduser().resolve())
    config.text.local_files_only = True
    config.vision.model_name_or_path = str(Path(args.dinov3_path).expanduser().resolve())
    config.vision.local_files_only = True
    return config, saved_config


def build_enabled_model(args: argparse.Namespace, base_payload: Mapping[str, Any]):
    from turbovla.models.turbovla import TurboVLA

    model_config = base_payload.get("model_config")
    if not isinstance(model_config, Mapping):
        raise ValueError("released checkpoint is missing model_config")
    config, saved_config = enabled_model_config(args, model_config)
    model = TurboVLA(config)
    missing = audited_old_to_new_load(model, checkpoint_state_dict(base_payload))
    return model, saved_config, missing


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
    cache_path = Path(args.cache).expanduser().resolve()
    base_sha = sha256_file(base_path)
    split = inspect_cache(cache_path, base_sha)
    completion_pos_weight = train_completion_pos_weight(cache_path, split.train_indices).to(device)
    base_payload = torch.load(base_path, map_location="cpu", weights_only=False)
    if not isinstance(base_payload, Mapping):
        raise ValueError("released checkpoint payload must be a mapping")
    model, saved_config, allowed_missing = build_enabled_model(args, base_payload)
    base_metadata = dict(base_payload.get("metadata", {}))
    suite = base_payload.get("suite", "long")
    del base_payload

    trainable_names = configure_trainable(model, args.train_action_head)
    optimizer = make_optimizer(
        model,
        action_lr=args.action_lr,
        subgoal_lr=args.subgoal_lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: cosine_warmup_multiplier(step, args.warmup_steps, args.max_steps, args.min_lr_ratio),
    )

    # Cached training never uses vision projection/interaction; keep those large
    # frozen modules on CPU and move only the active path to the accelerator.
    model.text_encoder.to(device)
    model.action_head.to(device)
    model.subgoal_film.to(device)
    model.completion_head.to(device)

    generator = torch.Generator().manual_seed(args.seed)
    train_dataset = CachedConditionDataset(cache_path, split.train_indices)
    val_dataset = CachedConditionDataset(cache_path, split.val_indices)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        generator=generator,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    run_name = args.run_name or f"{args.arm}{'' if args.train_action_head else '_completion_only'}"
    delta_path = output_dir / f"{run_name}_best_delta.pth"
    merged_path = output_dir / f"{run_name}_best_merged.pth"
    report_path = output_dir / f"{run_name}_training.json"
    if not args.overwrite:
        existing = [str(path) for path in (delta_path, merged_path, report_path) if path.exists()]
        if existing:
            raise FileExistsError(f"outputs already exist; pass --overwrite: {existing}")

    print(
        f"cache train={len(train_dataset)} ({split.train_episodes} episodes), "
        f"val={len(val_dataset)} ({split.val_episodes} episodes); "
        f"allowed checkpoint missing={len(allowed_missing)}; trainable={len(trainable_names)}",
        flush=True,
    )
    iterator = iter(train_loader)
    best_loss = float("inf")
    best_step = 0
    best_metrics: dict[str, Any] | None = None
    stale_validations = 0
    history: list[dict[str, Any]] = []
    stopped_early = False

    for step in range(1, args.max_steps + 1):
        set_cached_train_mode(model)
        optimizer.zero_grad(set_to_none=True)
        train_total = train_action = train_completion = 0.0
        for _ in range(args.grad_accum_steps):
            try:
                raw_batch = next(iterator)
            except StopIteration:
                iterator = iter(train_loader)
                raw_batch = next(iterator)
            batch = move_batch(raw_batch, device)
            with amp_context(device, args.precision):
                output = compute_losses(
                    model,
                    batch,
                    arm=args.arm,
                    train_action_head=args.train_action_head,
                    completion_weight=args.completion_weight,
                    completion_pos_weight=completion_pos_weight,
                )
                scaled_loss = output["loss"] / args.grad_accum_steps
            if not torch.isfinite(scaled_loss):
                raise FloatingPointError(f"non-finite training loss at step {step}")
            scaled_loss.backward()
            train_total += float(output["loss"].detach().item()) / args.grad_accum_steps
            train_action += float(output["action_loss"].detach().item()) / args.grad_accum_steps
            train_completion += float(output["completion_loss"].detach().item()) / args.grad_accum_steps
        torch.nn.utils.clip_grad_norm_(
            [parameter for parameter in model.parameters() if parameter.requires_grad],
            args.max_grad_norm,
        )
        optimizer.step()
        scheduler.step()
        if step % args.log_every == 0 or step == 1:
            lrs = {group.get("name", str(index)): group["lr"] for index, group in enumerate(optimizer.param_groups)}
            print(
                f"step={step} loss={train_total:.6f} action={train_action:.6f} "
                f"completion={train_completion:.6f} lr={lrs}",
                flush=True,
            )

        should_validate = step % args.val_every == 0 or step == args.max_steps
        if not should_validate:
            continue
        metrics = validate(
            model,
            val_loader,
            device=device,
            precision=args.precision,
            arm=args.arm,
            train_action_head=args.train_action_head,
            completion_weight=args.completion_weight,
            completion_pos_weight=completion_pos_weight,
            action_horizon=split.action_horizon,
        )
        history.append({"step": step, **metrics})
        overall = metrics["completion_overall"]
        threshold = metrics["first_subgoal_threshold"]
        print(
            f"val step={step} loss={metrics['loss']:.6f} action_l1={metrics['action_l1']:.6f} "
            f"AUROC={overall['auroc']:.4f} AUPRC={overall['auprc']:.4f} "
            f"threshold={threshold['threshold']:.4f} early={threshold['early']} "
            f"miss={threshold['misses']} delay={threshold['mean_positive_delay_replans']:.3f}",
            flush=True,
        )
        if float(metrics["loss"]) < best_loss - args.min_delta:
            best_loss = float(metrics["loss"])
            best_step = step
            best_metrics = metrics
            stale_validations = 0
            atomic_torch_save(
                {
                    "format_version": 1,
                    "kind": "turbovla_subgoal_delta",
                    "global_step": step,
                    "arm": args.arm,
                    "train_action_head": args.train_action_head,
                    "base_checkpoint_sha256": base_sha,
                    "cache_checkpoint_sha256": split.checkpoint_sha256,
                    "completion_pos_weight": completion_pos_weight.detach().cpu(),
                    "model_config": saved_config,
                    "model_state_dict": delta_state_dict(model, trainable_names),
                    "validation": metrics,
                    "args": vars(args),
                },
                delta_path,
            )
        else:
            stale_validations += 1
            if args.early_stopping_patience > 0 and stale_validations >= args.early_stopping_patience:
                stopped_early = True
                print(f"early stopping at step {step}", flush=True)
                break

    if best_metrics is None:
        raise RuntimeError("training completed without a finite validation result")
    best_delta = torch.load(delta_path, map_location="cpu", weights_only=False)
    load_delta(model, best_delta["model_state_dict"])
    del optimizer, scheduler, best_delta
    model.cpu()
    merged_state = model.state_dict()
    if set(merged_state) != set(model.state_dict()):
        raise RuntimeError("internal merged state-dict key mismatch")
    atomic_torch_save(
        {
            "format_version": 3,
            "model_name": "TurboVLA",
            "model_config": saved_config,
            "global_step": best_step,
            "suite": suite,
            "model_state_dict": merged_state,
            "base_checkpoint_sha256": base_sha,
            "metadata": {
                **base_metadata,
                "training": "cached-condition subgoal pilot",
                "arm": args.arm,
                "train_action_head": args.train_action_head,
                "base_checkpoint_sha256": base_sha,
                "cache_path": str(cache_path),
                "validation_first_subgoal_threshold": best_metrics["first_subgoal_threshold"]["threshold"],
            },
        },
        merged_path,
    )
    report = {
        "best_step": best_step,
        "best_validation": best_metrics,
        "stopped_early": stopped_early,
        "history": history,
        "base_checkpoint": str(base_path),
        "base_checkpoint_sha256": base_sha,
        "cache": str(cache_path),
        "delta_checkpoint": str(delta_path),
        "merged_checkpoint": str(merged_path),
        "train_samples": len(train_dataset),
        "val_samples": len(val_dataset),
        "completion_pos_weight": completion_pos_weight.detach().cpu().tolist(),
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
