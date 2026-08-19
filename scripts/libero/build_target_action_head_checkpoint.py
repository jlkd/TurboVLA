#!/usr/bin/env python3
"""Build a task-routed action head by interpolating base and continued-BC heads."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import tempfile
from typing import Any, Mapping, Sequence

import torch

from turbovla.models.configuration import TargetActionHeadConfig, TurboVLAConfig
from turbovla.subgoals import get_subgoal_task_spec


TARGET_TASK_IDS = (0, 6)
TARGET_INSTRUCTIONS = tuple(
    get_subgoal_task_spec(task_id).task_description for task_id in TARGET_TASK_IDS
)
ACTION_PREFIX = "action_head."
TARGET_PREFIX = "target_action_head."


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-checkpoint",
        default="pretrained/TurboVLA/checkpoints/libero/long.pth",
    )
    parser.add_argument(
        "--continued-bc-checkpoint",
        default=(
            "outputs/subgoal_training/attention_seed42/"
            "continued_bc_attention_best_merged.pth"
        ),
    )
    parser.add_argument(
        "--output",
        default=(
            "outputs/routed_action_head/"
            "long_tasks0_6_continued_bc_alpha075.pth"
        ),
    )
    parser.add_argument("--alpha", type=float, default=0.75)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if not 0.0 <= args.alpha <= 1.0:
        parser.error("--alpha must be in [0, 1]")
    return args


def sha256_file(path: str | Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_state_dict(payload: Any) -> dict[str, torch.Tensor]:
    if isinstance(payload, Mapping):
        for key in ("model_state_dict", "model", "state_dict"):
            value = payload.get(key)
            if isinstance(value, Mapping):
                result = {}
                for name, tensor in value.items():
                    normalized = name[7:] if name.startswith("module.") else name
                    if normalized in result:
                        raise ValueError(f"duplicate normalized state key: {normalized}")
                    if not isinstance(tensor, torch.Tensor):
                        raise ValueError(f"state value is not a tensor: {normalized}")
                    result[normalized] = tensor
                return result
    raise ValueError("checkpoint must contain model_state_dict/model/state_dict")


def normalized_core_config(payload: Mapping[str, Any]) -> dict[str, Any]:
    raw = payload.get("model_config")
    if not isinstance(raw, Mapping):
        raise ValueError("checkpoint must contain model_config")
    normalized = TurboVLAConfig.from_mapping(raw).to_dict()
    return {
        key: normalized[key]
        for key in ("name", "text", "vision", "interaction", "action")
    }


def action_head_tensors(state: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    result = {
        name[len(ACTION_PREFIX) :]: tensor
        for name, tensor in state.items()
        if name.startswith(ACTION_PREFIX)
    }
    if not result:
        raise ValueError("checkpoint has no action_head tensors")
    return result


def interpolate_action_head(
    base: Mapping[str, torch.Tensor],
    continued_bc: Mapping[str, torch.Tensor],
    alpha: float,
) -> dict[str, torch.Tensor]:
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    if set(base) != set(continued_bc):
        raise ValueError("base and continued-BC action-head key sets differ")
    interpolated = {}
    for suffix in sorted(base):
        base_tensor = base[suffix].detach().cpu()
        candidate_tensor = continued_bc[suffix].detach().cpu()
        if base_tensor.shape != candidate_tensor.shape:
            raise ValueError(f"action tensor shape mismatch for {suffix}")
        if base_tensor.dtype != candidate_tensor.dtype:
            raise ValueError(f"action tensor dtype mismatch for {suffix}")
        if base_tensor.is_floating_point() and (
            not torch.isfinite(base_tensor).all() or not torch.isfinite(candidate_tensor).all()
        ):
            raise ValueError(f"action tensor contains non-finite values for {suffix}")
        if not base_tensor.is_floating_point():
            if not torch.equal(base_tensor, candidate_tensor):
                raise ValueError(f"non-floating action tensor differs for {suffix}")
            value = base_tensor.clone()
        elif alpha == 0.0:
            value = base_tensor.clone()
        elif alpha == 1.0:
            value = candidate_tensor.to(dtype=base_tensor.dtype).clone()
        else:
            value = (
                base_tensor.float()
                + alpha * (candidate_tensor.float() - base_tensor.float())
            ).to(dtype=base_tensor.dtype)
        if value.is_floating_point() and not torch.isfinite(value).all():
            raise ValueError(f"interpolated action tensor is non-finite for {suffix}")
        interpolated[f"{TARGET_PREFIX}{suffix}"] = value
    return interpolated


def validate_candidate_provenance(
    payload: Mapping[str, Any],
    *,
    expected_base_sha256: str,
) -> None:
    recorded_values = []
    recorded = payload.get("base_checkpoint_sha256")
    if recorded:
        recorded_values.append(recorded)
    metadata = payload.get("metadata")
    if isinstance(metadata, Mapping) and metadata.get("base_checkpoint_sha256"):
        recorded_values.append(metadata["base_checkpoint_sha256"])
    if not recorded_values or any(
        str(value).lower() != expected_base_sha256.lower() for value in recorded_values
    ):
        raise ValueError(
            "continued-BC checkpoint does not record the expected base checkpoint SHA256"
        )
    if not isinstance(metadata, Mapping) or metadata.get("arm") != "continued_bc":
        raise ValueError("candidate metadata.arm must be 'continued_bc'")
    if metadata.get("train_action_head") is not True:
        raise ValueError("candidate metadata.train_action_head must be true")


def validate_source_states(
    base_state: Mapping[str, torch.Tensor],
    candidate_state: Mapping[str, torch.Tensor],
) -> None:
    for name, base_tensor in base_state.items():
        if name.startswith(ACTION_PREFIX):
            continue
        candidate_tensor = candidate_state.get(name)
        if (
            candidate_tensor is None
            or base_tensor.shape != candidate_tensor.shape
            or base_tensor.dtype != candidate_tensor.dtype
            or not torch.equal(base_tensor, candidate_tensor)
        ):
            raise ValueError(f"candidate changed non-action base tensor: {name}")
    candidate_only = set(candidate_state) - set(base_state)
    allowed_prefixes = ("subgoal_film.", "completion_head.")
    unexpected = sorted(
        name for name in candidate_only if not name.startswith(allowed_prefixes)
    )
    if unexpected:
        raise ValueError(f"candidate has unexpected extra state keys: {unexpected}")


def build_checkpoint_payload(
    base_payload: Mapping[str, Any],
    candidate_payload: Mapping[str, Any],
    *,
    base_sha256: str,
    candidate_sha256: str,
    base_path: str,
    candidate_path: str,
    alpha: float,
) -> dict[str, Any]:
    validate_candidate_provenance(
        candidate_payload,
        expected_base_sha256=base_sha256,
    )
    if normalized_core_config(base_payload) != normalized_core_config(candidate_payload):
        raise ValueError("base and continued-BC core model configs differ")
    if base_payload.get("suite") != candidate_payload.get("suite"):
        raise ValueError("base and continued-BC suites differ")

    raw_base_config = base_payload.get("model_config")
    if not isinstance(raw_base_config, Mapping):
        raise ValueError("base checkpoint must contain model_config")
    base_config = TurboVLAConfig.from_mapping(raw_base_config)
    if (
        base_config.action_residual.enabled
        or base_config.target_action_head.enabled
        or base_config.subgoal.enabled
    ):
        raise ValueError("base checkpoint must be the unadapted released model")

    base_state = checkpoint_state_dict(base_payload)
    candidate_state = checkpoint_state_dict(candidate_payload)
    optional_prefixes = (
        "action_residual_adapter.",
        "target_action_head.",
        "subgoal_film.",
        "completion_head.",
    )
    if any(name.startswith(optional_prefixes) for name in base_state):
        raise ValueError("base checkpoint contains optional adaptation state")
    validate_source_states(base_state, candidate_state)
    target_state = interpolate_action_head(
        action_head_tensors(base_state),
        action_head_tensors(candidate_state),
        alpha,
    )
    output_state = dict(base_state)
    output_state.update(target_state)
    expected_target_keys = {
        f"{TARGET_PREFIX}{name[len(ACTION_PREFIX):]}"
        for name in base_state
        if name.startswith(ACTION_PREFIX)
    }
    if set(target_state) != expected_target_keys:
        raise RuntimeError("internal target action-head key audit failed")

    config = TurboVLAConfig.from_mapping(raw_base_config)
    config.target_action_head = TargetActionHeadConfig(
        enabled=True,
        materialized_alpha=float(alpha),
        target_instructions=list(TARGET_INSTRUCTIONS),
    )
    config.__post_init__()
    metadata = dict(base_payload.get("metadata", {}))
    metadata.update(
        {
            "training": "task-routed materialized action-head interpolation",
            "target_task_ids": list(TARGET_TASK_IDS),
            "target_instructions": list(TARGET_INSTRUCTIONS),
            "materialized_alpha": float(alpha),
            "interpolation_formula": "base + alpha * (continued_bc - base)",
            "base_checkpoint": base_path,
            "base_checkpoint_sha256": base_sha256,
            "continued_bc_checkpoint": candidate_path,
            "continued_bc_checkpoint_sha256": candidate_sha256,
            "continued_bc_global_step": candidate_payload.get("global_step"),
            "target_action_tensor_count": len(target_state),
        }
    )
    return {
        "format_version": 3,
        "model_name": "TurboVLA",
        "model_config": config.to_dict(),
        "global_step": base_payload.get("global_step"),
        "suite": base_payload.get("suite"),
        "model_state_dict": output_state,
        "base_checkpoint_sha256": base_sha256,
        "continued_bc_checkpoint_sha256": candidate_sha256,
        "metadata": metadata,
    }


def atomic_torch_save(payload: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
    try:
        torch.save(dict(payload), temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def run(args: argparse.Namespace) -> Path:
    base_path = Path(args.base_checkpoint).expanduser().resolve()
    candidate_path = Path(args.continued_bc_checkpoint).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(f"output exists; pass --overwrite: {output_path}")
    if base_path == candidate_path or output_path in {base_path, candidate_path}:
        raise ValueError("base, continued-BC, and output paths must be distinct")

    base_sha = sha256_file(base_path)
    candidate_sha = sha256_file(candidate_path)
    base_payload = torch.load(base_path, map_location="cpu", weights_only=False)
    candidate_payload = torch.load(candidate_path, map_location="cpu", weights_only=False)
    if not isinstance(base_payload, Mapping) or not isinstance(candidate_payload, Mapping):
        raise ValueError("both checkpoints must be mappings")
    output = build_checkpoint_payload(
        base_payload,
        candidate_payload,
        base_sha256=base_sha,
        candidate_sha256=candidate_sha,
        base_path=str(base_path),
        candidate_path=str(candidate_path),
        alpha=args.alpha,
    )
    atomic_torch_save(output, output_path)
    print(f"saved {output_path}")
    print(f"base_sha256={base_sha}")
    print(f"continued_bc_sha256={candidate_sha}")
    print(f"alpha={args.alpha}")
    return output_path


def main(argv: Sequence[str] | None = None) -> None:
    run(parse_args(argv))


if __name__ == "__main__":
    main()
