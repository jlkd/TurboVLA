#!/usr/bin/env python3
"""Train a task-gated action residual while preserving the released action path."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from torch import nn
from torch.utils.data import DataLoader

from experiments.libero.train_subgoal import (
    CachedConditionDataset,
    atomic_json_save,
    atomic_torch_save,
    checkpoint_state_dict,
    cosine_warmup_multiplier,
    inspect_cache,
    masked_action_l1,
    seed_everything,
    sha256_file,
)
from turbovla.models.configuration import (
    ActionResidualConfig,
    TurboVLAConfig,
)
from turbovla.subgoals import get_subgoal_task_spec


TARGET_TASK_IDS = (0, 6)
ALPHA_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
TARGET_INSTRUCTIONS = tuple(
    get_subgoal_task_spec(task_id).task_description for task_id in TARGET_TASK_IDS
)
RESIDUAL_PREFIX = "action_residual_adapter."


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache",
        default="outputs/subgoal_cache/long_tasks0_6_replan12_direct.hdf5",
    )
    parser.add_argument("--base-checkpoint", default="pretrained/TurboVLA/checkpoints/libero/long.pth")
    parser.add_argument("--bert-path", default="pretrained/bert-base-uncased")
    parser.add_argument("--dinov3-path", default="pretrained/dinov3-vitb16")
    parser.add_argument("--output-dir", default="outputs/action_residual/seed42")
    parser.add_argument("--run-name", default="long_tasks0_6_action_residual")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=600)
    parser.add_argument("--warmup-steps", type=int, default=30)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--val-every", type=int, default=25)
    parser.add_argument("--early-stopping-patience", type=int, default=8)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--condition-projection-dim", type=int, default=64)
    parser.add_argument("--state-projection-dim", type=int, default=32)
    parser.add_argument("--task-embedding-dim", type=int, default=16)
    parser.add_argument("--timestep-embedding-dim", type=int, default=16)
    parser.add_argument("--max-residual", type=float, default=0.25)
    parser.add_argument("--gripper-max-residual", type=float, default=2.0)
    parser.add_argument("--precision", choices=("bf16_amp", "fp32"), default="bf16_amp")
    parser.add_argument("--device", default="")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    for name in ("batch_size", "grad_accum_steps", "max_steps", "val_every"):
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
) -> tuple[TurboVLAConfig, dict[str, Any]]:
    config = TurboVLAConfig.from_mapping(model_config)
    config.action_residual = ActionResidualConfig(
        enabled=True,
        hidden_dim=args.hidden_dim,
        condition_projection_dim=args.condition_projection_dim,
        state_projection_dim=args.state_projection_dim,
        task_embedding_dim=args.task_embedding_dim,
        timestep_embedding_dim=args.timestep_embedding_dim,
        max_residual=args.max_residual,
        gripper_max_residual=args.gripper_max_residual,
        scale=1.0,
        target_instructions=list(TARGET_INSTRUCTIONS),
    )
    config.__post_init__()
    saved_config = config.to_dict()
    config.text.model_name_or_path = str(Path(args.bert_path).expanduser().resolve())
    config.text.local_files_only = True
    config.vision.model_name_or_path = str(Path(args.dinov3_path).expanduser().resolve())
    config.vision.local_files_only = True
    return config, saved_config


def audited_base_load(model: nn.Module, state: Mapping[str, torch.Tensor]) -> list[str]:
    incompatible = model.load_state_dict(dict(state), strict=False)
    expected = {key for key in model.state_dict() if key.startswith(RESIDUAL_PREFIX)}
    actual = set(incompatible.missing_keys)
    if actual != expected or incompatible.unexpected_keys:
        raise RuntimeError(
            "base checkpoint mismatch: "
            f"expected_missing={sorted(expected)}, actual_missing={sorted(actual)}, "
            f"unexpected={incompatible.unexpected_keys}"
        )
    return list(incompatible.missing_keys)


def audited_delta_load(model: nn.Module, state: Mapping[str, torch.Tensor]) -> None:
    state = dict(state)
    expected_names = {
        name for name in model.state_dict() if name.startswith(RESIDUAL_PREFIX)
    }
    if set(state) != expected_names:
        raise RuntimeError(
            "residual delta mismatch: "
            f"expected={sorted(expected_names)}, actual={sorted(state)}"
        )
    incompatible = model.load_state_dict(state, strict=False)
    expected_missing = set(model.state_dict()) - expected_names
    if set(incompatible.missing_keys) != expected_missing or incompatible.unexpected_keys:
        raise RuntimeError(
            "residual delta load mismatch: "
            f"missing={incompatible.missing_keys}, unexpected={incompatible.unexpected_keys}"
        )


def configure_trainable(model: nn.Module) -> list[str]:
    model.requires_grad_(False)
    adapter = getattr(model, "action_residual_adapter", None)
    if adapter is None:
        raise RuntimeError("enabled model is missing action_residual_adapter")
    adapter.requires_grad_(True)
    model.eval()
    adapter.train()
    return [name for name, parameter in model.named_parameters() if parameter.requires_grad]


def task_indices(task_ids: torch.Tensor) -> torch.Tensor:
    result = torch.full_like(task_ids, -1, dtype=torch.long)
    for index, task_id in enumerate(TARGET_TASK_IDS):
        result[task_ids == task_id] = index
    if torch.any(result < 0):
        unknown = sorted(set(task_ids[result < 0].detach().cpu().tolist()))
        raise ValueError(f"action-residual cache contains unsupported task IDs: {unknown}")
    return result


def compute_loss(
    model: nn.Module,
    batch: Mapping[str, torch.Tensor],
    *,
    residual_scale: float | None = None,
) -> dict[str, torch.Tensor]:
    predicted = model.forward_from_condition(
        batch["condition"],
        batch["state"],
        action_residual_task_indices=task_indices(batch["task_id"]),
        action_residual_scale=residual_scale,
    )
    loss, numerator, denominator = masked_action_l1(
        predicted.float(),
        batch["actions"].float(),
        batch["action_mask"],
        batch["action_label_valid"],
    )
    return {"loss": loss, "numerator": numerator, "denominator": denominator}


def make_optimizer(
    adapter: nn.Module,
    *,
    lr: float,
    weight_decay: float,
) -> torch.optim.Optimizer:
    decay = [parameter for parameter in adapter.parameters() if parameter.ndim >= 2]
    no_decay = [parameter for parameter in adapter.parameters() if parameter.ndim < 2]
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=lr,
    )


def amp_context(device: torch.device, precision: str):
    if device.type == "cuda" and precision == "bf16_amp":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def move_batch(batch: Mapping[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


@torch.inference_mode()
def validate_scales(
    model: nn.Module,
    loader: DataLoader,
    *,
    device: torch.device,
    precision: str,
    scales: Sequence[float],
) -> dict[str, Any]:
    model.eval()
    totals = {
        float(scale): {
            task_id: {"numerator": 0.0, "denominator": 0.0}
            for task_id in TARGET_TASK_IDS
        }
        for scale in scales
    }
    for raw_batch in loader:
        batch = move_batch(raw_batch, device)
        for scale in scales:
            with amp_context(device, precision):
                predicted = model.forward_from_condition(
                    batch["condition"],
                    batch["state"],
                    action_residual_task_indices=task_indices(batch["task_id"]),
                    action_residual_scale=float(scale),
                )
            for task_id in TARGET_TASK_IDS:
                selected = batch["task_id"] == task_id
                if not bool(selected.any()):
                    continue
                _, numerator, denominator = masked_action_l1(
                    predicted[selected].float(),
                    batch["actions"][selected].float(),
                    batch["action_mask"][selected],
                    batch["action_label_valid"][selected],
                )
                totals[float(scale)][task_id]["numerator"] += float(numerator.item())
                totals[float(scale)][task_id]["denominator"] += float(denominator.item())
    model.action_residual_adapter.train()
    metrics: dict[str, Any] = {}
    for scale in scales:
        per_task = {}
        for task_id in TARGET_TASK_IDS:
            values = totals[float(scale)][task_id]
            if values["denominator"] <= 0:
                raise ValueError(f"validation split has no valid labels for task {task_id}")
            per_task[str(task_id)] = values["numerator"] / values["denominator"]
        metrics[str(float(scale))] = {
            "per_task_action_l1": per_task,
            "macro_action_l1": sum(per_task.values()) / len(per_task),
        }
    return metrics


def scale_selection(metrics: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    base = metrics["0.0"]
    full = metrics["1.0"]
    base_macro = float(base["macro_action_l1"])
    full_macro = float(full["macro_action_l1"])
    full_gain = base_macro - full_macro
    full_gain_fraction = full_gain / max(base_macro, 1e-12)
    candidates = []
    for alpha in ALPHA_GRID:
        candidate = metrics[str(float(alpha))]
        per_task_ok = all(
            float(candidate["per_task_action_l1"][str(task_id)])
            <= float(base["per_task_action_l1"][str(task_id)])
            for task_id in TARGET_TASK_IDS
        )
        retained_gain = base_macro - float(candidate["macro_action_l1"])
        if per_task_ok and retained_gain >= 0.8 * max(0.0, full_gain) - 1e-12:
            candidates.append(alpha)
    selected = min(candidates) if candidates else 0.0
    return {
        "grid": list(ALPHA_GRID),
        "selection_rule": (
            "smallest alpha retaining at least 80% of alpha=1 macro gain, "
            "with neither task worse than alpha=0"
        ),
        "selected_alpha": selected,
        "full_scale_macro_gain": full_gain,
        "full_scale_macro_gain_fraction": full_gain_fraction,
        "offline_gain_gate_passed": full_gain_fraction >= 0.01,
        "metrics": dict(metrics),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    seed_everything(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    base_path = Path(args.base_checkpoint).expanduser().resolve()
    cache_path = Path(args.cache).expanduser().resolve()
    base_sha = sha256_file(base_path)
    split = inspect_cache(cache_path, base_sha)
    base_payload = torch.load(base_path, map_location="cpu", weights_only=False)
    if not isinstance(base_payload, Mapping) or not isinstance(base_payload.get("model_config"), Mapping):
        raise ValueError("released checkpoint must contain model_config")

    from turbovla.models.turbovla import TurboVLA

    config, saved_config = enabled_model_config(args, base_payload["model_config"])
    model = TurboVLA(config)
    allowed_missing = audited_base_load(model, checkpoint_state_dict(base_payload))
    base_metadata = dict(base_payload.get("metadata", {}))
    suite = base_payload.get("suite", "long")
    del base_payload
    trainable_names = configure_trainable(model)
    model.action_head.to(device)
    model.action_residual_adapter.to(device)
    optimizer = make_optimizer(
        model.action_residual_adapter,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: cosine_warmup_multiplier(
            step,
            args.warmup_steps,
            args.max_steps,
            args.min_lr_ratio,
        ),
    )

    generator = torch.Generator().manual_seed(args.seed)
    train_dataset = CachedConditionDataset(cache_path, split.train_indices)
    val_dataset = CachedConditionDataset(cache_path, split.val_indices)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        generator=generator,
        num_workers=args.num_workers,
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
    delta_path = output_dir / f"{args.run_name}_best_delta.pth"
    merged_path = output_dir / f"{args.run_name}_best_merged.pth"
    report_path = output_dir / f"{args.run_name}_training.json"
    if not args.overwrite:
        existing = [str(path) for path in (delta_path, merged_path, report_path) if path.exists()]
        if existing:
            raise FileExistsError(f"outputs already exist; pass --overwrite: {existing}")

    def save_delta(step: int, validation: Mapping[str, Any]) -> None:
        state = model.state_dict()
        atomic_torch_save(
            {
                "format_version": 1,
                "kind": "turbovla_action_residual_delta",
                "global_step": step,
                "base_checkpoint_sha256": base_sha,
                "model_config": saved_config,
                "model_state_dict": {
                    name: state[name].detach().cpu().clone() for name in trainable_names
                },
                "validation": dict(validation),
                "args": vars(args),
            },
            delta_path,
        )

    iterator = iter(train_loader)
    initial_metrics = validate_scales(
        model,
        val_loader,
        device=device,
        precision=args.precision,
        scales=(0.0, 1.0),
    )
    best_l1 = float(initial_metrics["1.0"]["macro_action_l1"])
    best_step = 0
    best_validation = initial_metrics
    save_delta(best_step, best_validation)
    stale = 0
    history = []
    for step in range(1, args.max_steps + 1):
        model.eval()
        model.action_residual_adapter.train()
        optimizer.zero_grad(set_to_none=True)
        for _ in range(args.grad_accum_steps):
            try:
                raw_batch = next(iterator)
            except StopIteration:
                iterator = iter(train_loader)
                raw_batch = next(iterator)
            batch = move_batch(raw_batch, device)
            with amp_context(device, args.precision):
                loss = compute_loss(model, batch)["loss"] / args.grad_accum_steps
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.action_residual_adapter.parameters(), args.max_grad_norm)
        optimizer.step()
        scheduler.step()
        if step % args.val_every != 0 and step != args.max_steps:
            continue
        validation = validate_scales(
            model,
            val_loader,
            device=device,
            precision=args.precision,
            scales=(0.0, 1.0),
        )
        base_metrics = validation["0.0"]
        full_metrics = validation["1.0"]
        val_l1 = float(full_metrics["macro_action_l1"])
        per_task_feasible = all(
            float(full_metrics["per_task_action_l1"][str(task_id)])
            <= float(base_metrics["per_task_action_l1"][str(task_id)])
            for task_id in TARGET_TASK_IDS
        )
        history.append(
            {
                "step": step,
                "full_scale_per_task_feasible": per_task_feasible,
                "validation": validation,
            }
        )
        print(
            f"val step={step} macro_action_l1={val_l1:.8f} "
            f"per_task_feasible={per_task_feasible}",
            flush=True,
        )
        if per_task_feasible and val_l1 < best_l1:
            best_l1 = val_l1
            best_step = step
            best_validation = validation
            stale = 0
            save_delta(step, validation)
        else:
            stale += 1
            if args.early_stopping_patience > 0 and stale >= args.early_stopping_patience:
                break

    delta = torch.load(delta_path, map_location="cpu", weights_only=False)
    audited_delta_load(model, delta["model_state_dict"])
    selection_metrics = validate_scales(
        model,
        val_loader,
        device=device,
        precision=args.precision,
        scales=ALPHA_GRID,
    )
    selection = scale_selection(selection_metrics)
    selected_alpha = float(selection["selected_alpha"])
    model.config.action_residual.scale = selected_alpha
    model.action_residual_adapter.scale = selected_alpha
    saved_config["action_residual"]["scale"] = selected_alpha
    delta["model_config"] = saved_config
    delta["validation"] = best_validation
    delta["scale_selection"] = selection
    atomic_torch_save(delta, delta_path)
    model.cpu()
    atomic_torch_save(
        {
            "format_version": 3,
            "model_name": "TurboVLA",
            "model_config": saved_config,
            "global_step": best_step,
            "suite": suite,
            "model_state_dict": model.state_dict(),
            "base_checkpoint_sha256": base_sha,
            "metadata": {
                **base_metadata,
                "training": "cached-condition task-gated action residual",
                "target_task_ids": list(TARGET_TASK_IDS),
                "base_checkpoint_sha256": base_sha,
                "cache_path": str(cache_path),
            },
        },
        merged_path,
    )
    report = {
        "best_step": best_step,
        "best_validation_action_l1": best_l1,
        "best_validation": best_validation,
        "scale_selection": selection,
        "history": history,
        "base_checkpoint": str(base_path),
        "base_checkpoint_sha256": base_sha,
        "cache": str(cache_path),
        "train_samples": len(train_dataset),
        "val_samples": len(val_dataset),
        "allowed_missing": allowed_missing,
        "trainable_names": trainable_names,
        "delta_checkpoint": str(delta_path),
        "merged_checkpoint": str(merged_path),
        "args": vars(args),
    }
    atomic_json_save(report, report_path)
    return report


def main(argv: Sequence[str] | None = None) -> None:
    report = run(parse_args(argv))
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
