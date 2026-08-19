"""VLA-Adapter-derived LIBERO evaluation for a TurboVLA checkpoint.

This script intentionally reuses the VLA-Adapter task/episode protocol shape,
but bypasses OpenVLA/Prismatic preprocessing and action unnormalization. The
policy adapter keeps TurboVLA's 256px DINOv3 inputs, proprio stats, hard
action min/max, and gripper sign rule.

VLA-Adapter is MIT-licensed; see ../LICENSES/VLA-Adapter.txt.
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass, field, fields
import json
import logging
import os
from pathlib import Path
import sys
from typing import Any, Optional

import imageio
import numpy as np
import tqdm

from turbovla.subgoals import (
    SUBGOAL_TASK_SPECS,
    SubgoalTaskSpec,
    get_subgoal_task_spec,
    parse_index_spec,
)


TASK_MAX_STEPS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_90": 400,
}

LIBERO_SUITES = tuple(TASK_MAX_STEPS.keys())

DEFAULT_INSTRUCTION_MODE = "task"
PHASE_SOURCES = ("none", "learned", "oracle")
DEFAULT_PHASE_SOURCE = "none"
ACTIVE_SUBGOAL_SCOPES = ("none", "phase2_only", "all")
DEFAULT_ACTIVE_SUBGOAL_SCOPE = "all"

_TASK0_SUBGOAL_SPEC = SUBGOAL_TASK_SPECS[0]
_TASK6_SUBGOAL_SPEC = SUBGOAL_TASK_SPECS[6]
TASK0_DESCRIPTION = _TASK0_SUBGOAL_SPEC.task_description
TASK0_SUBGOAL_INSTRUCTIONS = _TASK0_SUBGOAL_SPEC.active_instructions
TASK6_DESCRIPTION = _TASK6_SUBGOAL_SPEC.task_description
TASK6_SECOND_SUBGOAL_INSTRUCTION = _TASK6_SUBGOAL_SPEC.active_instructions[1]


@dataclass(frozen=True)
class OracleInstructionSpec:
    task_id: int
    task_description: str
    phase_instructions: tuple[Optional[str], str]
    predicate_names: tuple[str, str]
    predicates: tuple[tuple[str, str, str], tuple[str, str, str]]

    def resolved_phase_instructions(self) -> tuple[str, str]:
        first_instruction = self.phase_instructions[0] or self.task_description
        return first_instruction, self.phase_instructions[1]

    def summary(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "task_description": self.task_description,
            "phase_instructions": list(self.resolved_phase_instructions()),
            "predicates": {
                name: list(predicate)
                for name, predicate in zip(self.predicate_names, self.predicates)
            },
            "transition_predicate": self.predicate_names[0],
        }


ORACLE_INSTRUCTION_SPECS = {
    "oracle_task0_subgoals": OracleInstructionSpec(
        task_id=0,
        task_description=TASK0_DESCRIPTION,
        phase_instructions=TASK0_SUBGOAL_INSTRUCTIONS,
        predicate_names=("alphabet_soup_in_basket", "tomato_sauce_in_basket"),
        predicates=_TASK0_SUBGOAL_SPEC.predicates,
    ),
    "oracle_task0_after_soup": OracleInstructionSpec(
        task_id=0,
        task_description=TASK0_DESCRIPTION,
        phase_instructions=(None, TASK0_SUBGOAL_INSTRUCTIONS[1]),
        predicate_names=("alphabet_soup_in_basket", "tomato_sauce_in_basket"),
        predicates=_TASK0_SUBGOAL_SPEC.predicates,
    ),
    "oracle_task6_after_mug": OracleInstructionSpec(
        task_id=6,
        task_description=TASK6_DESCRIPTION,
        phase_instructions=(None, TASK6_SECOND_SUBGOAL_INSTRUCTION),
        predicate_names=_TASK6_SUBGOAL_SPEC.predicate_names,
        predicates=_TASK6_SUBGOAL_SPEC.predicates,
    ),
}
INSTRUCTION_MODES = (DEFAULT_INSTRUCTION_MODE, *ORACLE_INSTRUCTION_SPECS)


@dataclass
class GenerateConfig:
    ckpt_path: str = ""
    libero_root: str = ""
    dinov3_path: str = ""
    bert_path: str = ""
    stats_path: str = "experiments/libero/configs/libero_all4_stats.json"
    stats_key: str = "libero_all4_no_noops"
    normalize_binary_gripper: str = "auto"
    allow_hf_download: bool = False

    task_suite_name: str = "libero_10"
    task_ids: str = ""
    episode_ids: str = ""
    num_trials_per_task: int = 50
    max_tasks: int = -1
    num_steps_wait: int = 10
    num_open_loop_steps: int = 12
    env_img_res: int = 256
    seed: int = 7
    control_mode: str = "relative"
    mujoco_gl: str = "osmesa"
    pyopengl_platform: str = "osmesa"
    osmesa_library: str = ""
    instruction_mode: str = DEFAULT_INSTRUCTION_MODE
    phase_source: str = DEFAULT_PHASE_SOURCE
    active_subgoal_scope: str = DEFAULT_ACTIVE_SUBGOAL_SCOPE
    completion_threshold: float = 0.5
    completion_confirmations: int = 1

    save_video: bool = False
    video_out_path: str = "outputs/evaluation"
    result_json_path: str = ""
    log_path: str = ""
    dry_run_model_load: bool = False

    hidden_dim: int = 256
    nheads: int = 8
    dim_feedforward: int = 2048
    max_text_len: int = 256
    text_padding_length: int = 21
    vla_feature_enhancer_layers: int = 6
    enhancer_inner_dim: int = 1024
    action_dim: int = 7
    chunk_size: int = 12
    state_dim: int = 8
    num_state_tokens: int = 2
    text_dropout: float = 0.0
    fusion_dropout: float = 0.0
    fusion_droppath: float = 0.1
    sub_sentence_present: bool = True
    precision: str = "bf16"
    dinov3_output_hidden_states: bool = True


@dataclass
class EpisodeResult:
    success: bool
    replay_images: list[np.ndarray]
    executed_actions: list[list[float]]
    action_steps: int
    phase_switch_step: Optional[int] = None
    first_satisfied_step: dict[str, Optional[int]] = field(default_factory=dict)
    final_predicates: dict[str, bool] = field(default_factory=dict)
    first_subgoal_dislodged_after_switch: bool = False
    replans: list[dict[str, Any]] = field(default_factory=list)

    def summary(
        self,
        episode_idx: int,
        instruction_mode: str = DEFAULT_INSTRUCTION_MODE,
    ) -> dict[str, Any]:
        payload = {
            "episode_idx": episode_idx,
            "success": self.success,
            "action_steps": self.action_steps,
            "phase_switch_step": self.phase_switch_step,
            "first_satisfied_step": self.first_satisfied_step,
            "final_predicates": self.final_predicates,
            "first_subgoal_dislodged_after_switch": self.first_subgoal_dislodged_after_switch,
            "replans": self.replans,
        }
        if instruction_mode.startswith("oracle_task0_"):
            # Preserve the field emitted by the original task-0 diagnostic runs.
            payload["soup_dislodged_after_switch"] = self.first_subgoal_dislodged_after_switch
        return payload


def _parse_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    lowered = str(value).lower()
    if lowered in {"1", "true", "t", "yes", "y"}:
        return True
    if lowered in {"0", "false", "f", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected a boolean value, got {value!r}")


def parse_args() -> GenerateConfig:
    parser = argparse.ArgumentParser(
        description="VLA-Adapter-derived aligned LIBERO evaluation for TurboVLA checkpoints."
    )
    for field in fields(GenerateConfig):
        name = field.name
        default = field.default
        arg_name = f"--{name}"
        dashed_arg_name = f"--{name.replace('_', '-')}"
        kwargs = {"default": default, "help": f"default: {default}"}
        if isinstance(default, bool):
            parser.add_argument(arg_name, dashed_arg_name, type=_parse_bool, nargs="?", const=True, **kwargs)
            parser.add_argument(f"--no_{name}", f"--no-{name.replace('_', '-')}", dest=name, action="store_false")
        elif name == "precision":
            parser.add_argument(arg_name, dashed_arg_name, type=str, choices=("bf16", "fp32"), **kwargs)
        elif name == "phase_source":
            parser.add_argument(arg_name, dashed_arg_name, type=str, choices=PHASE_SOURCES, **kwargs)
        elif name == "active_subgoal_scope":
            parser.add_argument(arg_name, dashed_arg_name, type=str, choices=ACTIVE_SUBGOAL_SCOPES, **kwargs)
        elif isinstance(default, int):
            parser.add_argument(arg_name, dashed_arg_name, type=int, **kwargs)
        elif isinstance(default, float):
            parser.add_argument(arg_name, dashed_arg_name, type=float, **kwargs)
        else:
            parser.add_argument(arg_name, dashed_arg_name, type=str, **kwargs)
    return GenerateConfig(**vars(parser.parse_args()))


def _import_turbovla_adapter():
    from turbovla.evaluation.suite_policy import (
        TurboVLAPolicy,
        get_libero_dummy_action,
        rotate_libero_image,
        set_seed_everywhere,
    )

    return TurboVLAPolicy, get_libero_dummy_action, rotate_libero_image, set_seed_everywhere


def _ensure_libero_import_path(cfg: GenerateConfig) -> None:
    if cfg.mujoco_gl:
        os.environ.setdefault("MUJOCO_GL", cfg.mujoco_gl)
    if cfg.pyopengl_platform:
        os.environ.setdefault("PYOPENGL_PLATFORM", cfg.pyopengl_platform)
    if cfg.osmesa_library:
        os.environ.setdefault("OSMESA_LIBRARY", cfg.osmesa_library)
        render_lib_dir = str(Path(cfg.osmesa_library).resolve().parent)
        current_ld_path = os.environ.get("LD_LIBRARY_PATH", "")
        ld_parts = [item for item in current_ld_path.split(":") if item]
        if render_lib_dir not in ld_parts:
            os.environ["LD_LIBRARY_PATH"] = ":".join([render_lib_dir, *ld_parts])

    candidates = []
    if cfg.libero_root:
        candidates.append(Path(cfg.libero_root))
    for path in candidates:
        if path.exists():
            resolved = str(path.resolve())
            while resolved in sys.path:
                sys.path.remove(resolved)
            sys.path.insert(0, resolved)
            # A local experiments/libero package may already have claimed the
            # top-level name before the external benchmark path was selected.
            sys.modules.pop("libero", None)
            return


def _setup_logging(cfg: GenerateConfig) -> None:
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if cfg.log_path:
        Path(cfg.log_path).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(cfg.log_path, mode="w", encoding="utf-8"))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=handlers,
        force=True,
    )


def _try_set_control_mode(env, control_mode: str) -> bool:
    candidates = [
        env,
        getattr(env, "env", None),
        getattr(env, "unwrapped", None),
        getattr(getattr(env, "env", None), "env", None),
    ]
    for obj in candidates:
        if obj is None:
            continue
        if hasattr(obj, "control_mode"):
            try:
                setattr(obj, "control_mode", control_mode)
                return True
            except Exception:
                pass
        if hasattr(obj, "set_control_mode"):
            try:
                obj.set_control_mode(control_mode)
                return True
            except Exception:
                pass
    return False


def _make_libero_env(task, cfg: GenerateConfig):
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    task_description = task.language
    task_bddl_file = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env_args = {
        "bddl_file_name": str(task_bddl_file),
        "camera_heights": cfg.env_img_res,
        "camera_widths": cfg.env_img_res,
    }
    env = OffScreenRenderEnv(**env_args)
    env.seed(cfg.seed)
    _try_set_control_mode(env, cfg.control_mode)
    return env, task_description


def _save_video(path: Path, frames: list[np.ndarray], fps: int = 20) -> None:
    if not frames:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(path, [np.asarray(x) for x in frames], fps=fps)


def _result_path(cfg: GenerateConfig) -> Path:
    if cfg.result_json_path:
        return Path(cfg.result_json_path)
    ckpt_tag = Path(cfg.ckpt_path).stem
    return Path(cfg.video_out_path) / f"{ckpt_tag}_{cfg.task_suite_name}_results.json"


def _instruction_mode_spec(instruction_mode: str) -> Optional[OracleInstructionSpec]:
    if instruction_mode == DEFAULT_INSTRUCTION_MODE:
        return None
    try:
        return ORACLE_INSTRUCTION_SPECS[instruction_mode]
    except KeyError as exc:
        raise ValueError(f"Unknown instruction mode {instruction_mode!r}; choose from {INSTRUCTION_MODES}") from exc


def _resolve_episode_ids(
    cfg: GenerateConfig,
    *,
    num_available: Optional[int] = None,
) -> list[int]:
    """Resolve explicit episode IDs or the legacy first-N episode selection."""

    if str(cfg.episode_ids).strip():
        maximum = None if num_available is None else num_available - 1
        return parse_index_spec(cfg.episode_ids, minimum=0, maximum=maximum)
    if num_available is not None and cfg.num_trials_per_task > num_available:
        raise ValueError(
            f"only {num_available} initial states are available, "
            f"but num_trials_per_task={cfg.num_trials_per_task}"
        )
    return list(range(cfg.num_trials_per_task))


def _validate_phase_options(cfg: GenerateConfig, *, require_aligned_horizon: bool = False) -> None:
    if cfg.phase_source not in PHASE_SOURCES:
        raise ValueError(f"Unknown phase_source {cfg.phase_source!r}; choose from {PHASE_SOURCES}")
    if cfg.active_subgoal_scope not in ACTIVE_SUBGOAL_SCOPES:
        raise ValueError(
            f"Unknown active_subgoal_scope {cfg.active_subgoal_scope!r}; "
            f"choose from {ACTIVE_SUBGOAL_SCOPES}"
        )
    if (
        cfg.active_subgoal_scope != DEFAULT_ACTIVE_SUBGOAL_SCOPE
        and cfg.phase_source == DEFAULT_PHASE_SOURCE
    ):
        raise ValueError("active_subgoal_scope none/phase2_only requires phase_source learned or oracle")
    if not np.isfinite(cfg.completion_threshold) or not 0.0 <= cfg.completion_threshold <= 1.0:
        raise ValueError("completion_threshold must be finite and in [0, 1]")
    if cfg.completion_confirmations < 1:
        raise ValueError("completion_confirmations must be positive")
    if cfg.phase_source != DEFAULT_PHASE_SOURCE and cfg.instruction_mode != DEFAULT_INSTRUCTION_MODE:
        raise ValueError(
            "phase_source learned/oracle is incompatible with legacy instruction_mode oracle diagnostics; "
            "use --instruction_mode task"
        )
    if require_aligned_horizon and cfg.phase_source != DEFAULT_PHASE_SOURCE:
        if cfg.chunk_size != 12 or cfg.num_open_loop_steps != 12:
            raise ValueError(
                "learned/oracle phase_source requires aligned horizon-12 replans "
                "(--chunk_size 12 --num_open_loop_steps 12)"
            )


def _phase_task_spec(task_id: Optional[int], task_description: str) -> SubgoalTaskSpec:
    if task_id is None:
        matches = [
            spec
            for spec in SUBGOAL_TASK_SPECS.values()
            if spec.task_description == task_description
        ]
        if len(matches) != 1:
            raise ValueError("phase_source learned/oracle requires an explicit supported task_id")
        spec = matches[0]
    else:
        spec = get_subgoal_task_spec(task_id)
    if task_description != spec.task_description:
        raise ValueError(
            f"subgoal task {spec.task_id} expected description {spec.task_description!r}, "
            f"got {task_description!r}"
        )
    return spec


def _subgoal_state(env, spec: OracleInstructionSpec | SubgoalTaskSpec) -> dict[str, bool]:
    task_env = getattr(env, "env", None)
    eval_predicate = getattr(task_env, "_eval_predicate", None)
    if not callable(eval_predicate):
        raise RuntimeError("subgoal predicate telemetry requires LIBERO's task predicate evaluator")
    return {
        name: bool(eval_predicate(predicate))
        for name, predicate in zip(spec.predicate_names, spec.predicates)
    }


def _update_first_satisfied(
    first_satisfied_step: dict[str, Optional[int]],
    predicates: dict[str, bool],
    step: int,
) -> None:
    for name, satisfied in predicates.items():
        if satisfied and first_satisfied_step[name] is None:
            first_satisfied_step[name] = step


def _run_episode(
    cfg: GenerateConfig,
    env,
    policy,
    task_description: str,
    initial_state: np.ndarray,
    get_libero_dummy_action,
    rotate_libero_image,
    task_id: Optional[int] = None,
) -> EpisodeResult:
    _validate_phase_options(cfg)
    env.reset()
    obs = env.set_init_state(initial_state)
    action_queue: deque[np.ndarray] = deque()
    replay_images: list[np.ndarray] = []
    executed_actions: list[list[float]] = []
    dummy_action = np.asarray(get_libero_dummy_action(), dtype=np.float32)
    max_steps = TASK_MAX_STEPS[cfg.task_suite_name]
    instruction_spec = _instruction_mode_spec(cfg.instruction_mode)
    phase_spec = (
        _phase_task_spec(task_id, task_description)
        if cfg.phase_source != DEFAULT_PHASE_SOURCE
        else None
    )
    telemetry_spec: OracleInstructionSpec | SubgoalTaskSpec | None = instruction_spec or phase_spec
    oracle_mode = instruction_spec is not None
    phase_instructions = instruction_spec.resolved_phase_instructions() if instruction_spec else ()
    first_predicate_name = telemetry_spec.predicate_names[0] if telemetry_spec else ""
    phase = 0
    phase_switch_step = None
    first_satisfied_step = (
        {name: None for name in telemetry_spec.predicate_names}
        if telemetry_spec
        else {}
    )
    final_predicates: dict[str, bool] = {}
    first_subgoal_satisfied = False
    first_subgoal_dislodged_after_switch = False
    completion_confirmation_count = 0
    replans: list[dict[str, Any]] = []

    success = False
    for t in range(max_steps + cfg.num_steps_wait):
        if t < cfg.num_steps_wait:
            obs, _, _, _ = env.step(dummy_action.tolist())
            continue

        primary = rotate_libero_image(obs["agentview_image"])
        wrist = rotate_libero_image(obs["robot0_eye_in_hand_image"])
        replay_images.append(np.concatenate([primary, wrist], axis=1))
        action_step = t - cfg.num_steps_wait

        # Privileged predicate reads are audit-only for learned phase control.
        # The learned branch below switches solely from completion probabilities.
        if telemetry_spec:
            current_predicates = _subgoal_state(env, telemetry_spec)
            _update_first_satisfied(first_satisfied_step, current_predicates, action_step)
            first_subgoal_satisfied |= current_predicates[first_predicate_name]
            if (
                phase == 1
                and first_satisfied_step[first_predicate_name] is not None
                and not current_predicates[first_predicate_name]
            ):
                first_subgoal_dislodged_after_switch = True
        else:
            current_predicates = {}

        if not action_queue:
            if phase_spec is not None:
                phase_before = phase
                completion_probability: Optional[float] = None
                oracle_satisfied: Optional[bool] = None
                phase_switched = False
                action_chunk_recomputed = False
                completion_query_subgoal: Optional[str] = None
                detector_action_apply_subgoal_conditioning: Optional[bool] = None
                apply_subgoal_conditioning = True

                if phase == 0 and cfg.phase_source == "learned":
                    completion_query_subgoal = phase_spec.active_instructions[0]
                    detector_action_apply_subgoal_conditioning = cfg.active_subgoal_scope == "all"
                    apply_subgoal_conditioning = detector_action_apply_subgoal_conditioning
                    env_actions, completion_probability = policy.predict_env_action_chunk_with_completion(
                        primary,
                        wrist,
                        task_description,
                        obs,
                        active_subgoal=completion_query_subgoal,
                        execute_steps=cfg.num_open_loop_steps,
                        apply_subgoal_conditioning=detector_action_apply_subgoal_conditioning,
                    )
                    completion_probability = float(completion_probability)
                    if not np.isfinite(completion_probability) or not 0.0 <= completion_probability <= 1.0:
                        raise RuntimeError(
                            "learned completion probability must be finite and in [0, 1], "
                            f"got {completion_probability}"
                        )
                    if completion_probability >= cfg.completion_threshold:
                        completion_confirmation_count += 1
                    else:
                        completion_confirmation_count = 0
                    if completion_confirmation_count >= cfg.completion_confirmations:
                        phase = 1
                        phase_switch_step = action_step
                        phase_switched = True
                        if cfg.active_subgoal_scope != "none":
                            action_chunk_recomputed = True
                            apply_subgoal_conditioning = True
                            env_actions = policy.predict_env_action_chunk(
                                primary,
                                wrist,
                                task_description,
                                obs,
                                execute_steps=cfg.num_open_loop_steps,
                                active_subgoal=phase_spec.active_instructions[1],
                                apply_subgoal_conditioning=True,
                            )
                else:
                    if phase == 0 and cfg.phase_source == "oracle":
                        oracle_satisfied = bool(current_predicates[first_predicate_name])
                        if oracle_satisfied:
                            phase = 1
                            phase_switch_step = action_step
                            phase_switched = True
                    apply_subgoal_conditioning = (
                        cfg.active_subgoal_scope == "all"
                        or (cfg.active_subgoal_scope == "phase2_only" and phase == 1)
                    )
                    env_actions = policy.predict_env_action_chunk(
                        primary,
                        wrist,
                        task_description,
                        obs,
                        execute_steps=cfg.num_open_loop_steps,
                        active_subgoal=phase_spec.active_instructions[phase],
                        apply_subgoal_conditioning=apply_subgoal_conditioning,
                    )

                active_subgoal = phase_spec.active_instructions[phase]
                replans.append(
                    {
                        "step": action_step,
                        "phase_source": cfg.phase_source,
                        "active_subgoal_scope": cfg.active_subgoal_scope,
                        "phase_before": phase_before,
                        "phase": phase,
                        "phase_switched": phase_switched,
                        "full_instruction": task_description,
                        "active_subgoal": active_subgoal,
                        "completion_query_subgoal": completion_query_subgoal,
                        "detector_action_apply_subgoal_conditioning": detector_action_apply_subgoal_conditioning,
                        "apply_subgoal_conditioning": apply_subgoal_conditioning,
                        "completion_probability": completion_probability,
                        "completion_threshold": cfg.completion_threshold,
                        "completion_confirmation_count": completion_confirmation_count,
                        "completion_confirmations_required": cfg.completion_confirmations,
                        "oracle_first_subgoal_satisfied": oracle_satisfied,
                        "predicates": current_predicates,
                        "predicate_telemetry_used_for_control": cfg.phase_source == "oracle",
                        "action_chunk_recomputed": action_chunk_recomputed,
                    }
                )
            else:
                if oracle_mode and phase == 0 and first_subgoal_satisfied:
                    phase = 1
                    phase_switch_step = action_step
                    if not current_predicates[first_predicate_name]:
                        first_subgoal_dislodged_after_switch = True
                active_instruction = phase_instructions[phase] if oracle_mode else task_description
                if oracle_mode:
                    replans.append(
                        {
                            "step": action_step,
                            "phase": phase,
                            "instruction": active_instruction,
                            "predicates": current_predicates,
                        }
                    )
                env_actions = policy.predict_env_action_chunk(
                    primary,
                    wrist,
                    active_instruction,
                    obs,
                    execute_steps=cfg.num_open_loop_steps,
                )
            if phase_spec is not None:
                phase_actions = np.asarray(env_actions)
                if phase_actions.ndim != 2 or phase_actions.shape[0] != cfg.num_open_loop_steps:
                    raise RuntimeError(
                        "phase_source rollout requires one complete action block per replan; "
                        f"expected [{cfg.num_open_loop_steps}, D], got {phase_actions.shape}"
                    )
            action_queue.extend(np.asarray(row, dtype=np.float32) for row in env_actions)

        action = action_queue.popleft() if action_queue else dummy_action
        executed_actions.append(action.tolist())
        obs, _, done, _ = env.step(action.tolist())
        if telemetry_spec:
            final_predicates = _subgoal_state(env, telemetry_spec)
            _update_first_satisfied(first_satisfied_step, final_predicates, action_step + 1)
            first_subgoal_satisfied |= final_predicates[first_predicate_name]
            if (
                phase == 1
                and first_satisfied_step[first_predicate_name] is not None
                and not final_predicates[first_predicate_name]
            ):
                first_subgoal_dislodged_after_switch = True
        if done:
            success = True
            break

    return EpisodeResult(
        success=success,
        replay_images=replay_images,
        executed_actions=executed_actions,
        action_steps=len(executed_actions),
        phase_switch_step=phase_switch_step,
        first_satisfied_step=first_satisfied_step,
        final_predicates=final_predicates,
        first_subgoal_dislodged_after_switch=first_subgoal_dislodged_after_switch,
        replans=replans,
    )


def eval_libero(cfg: GenerateConfig) -> float:
    _setup_logging(cfg)
    _validate_phase_options(cfg, require_aligned_horizon=True)
    if not cfg.ckpt_path:
        raise ValueError("--ckpt_path is required for TurboVLA evaluation.")
    if not Path(cfg.ckpt_path).exists():
        raise FileNotFoundError(f"TurboVLA checkpoint not found: {cfg.ckpt_path}")
    if not cfg.dinov3_path:
        raise ValueError("--dinov3_path is required")
    if not cfg.bert_path:
        raise ValueError("--bert_path is required")
    if not Path(cfg.stats_path).is_file():
        raise FileNotFoundError(f"stats file not found: {cfg.stats_path}")
    if cfg.task_suite_name not in LIBERO_SUITES:
        raise ValueError(f"Unknown task suite {cfg.task_suite_name}; choose from {LIBERO_SUITES}")
    instruction_spec = _instruction_mode_spec(cfg.instruction_mode)
    if instruction_spec and cfg.task_suite_name != "libero_10":
        raise ValueError("oracle instruction modes are only defined for libero_10")
    if cfg.phase_source != DEFAULT_PHASE_SOURCE and cfg.task_suite_name != "libero_10":
        raise ValueError("learned/oracle phase_source is only defined for libero_10")

    requested_episode_ids = (
        _resolve_episode_ids(cfg)
        if str(cfg.episode_ids).strip()
        else None
    )

    if cfg.num_open_loop_steps != cfg.chunk_size:
        logging.warning(
            "num_open_loop_steps=%s differs from chunk_size=%s; this is an ablation, not the default aligned protocol.",
            cfg.num_open_loop_steps,
            cfg.chunk_size,
        )

    (
        TurboVLAPolicy,
        get_libero_dummy_action,
        rotate_libero_image,
        set_seed_everywhere,
    ) = _import_turbovla_adapter()
    set_seed_everywhere(cfg.seed)

    logging.info("Loading TurboVLA policy from %s", cfg.ckpt_path)
    policy = TurboVLAPolicy(
        ckpt_path=cfg.ckpt_path,
        dinov3_path=cfg.dinov3_path,
        bert_path=cfg.bert_path,
        stats_path=cfg.stats_path,
        stats_key=cfg.stats_key,
        normalize_binary_gripper=cfg.normalize_binary_gripper,
        allow_hf_download=cfg.allow_hf_download,
        hidden_dim=cfg.hidden_dim,
        nheads=cfg.nheads,
        dim_feedforward=cfg.dim_feedforward,
        max_text_len=cfg.max_text_len,
        text_padding_length=cfg.text_padding_length,
        vla_feature_enhancer_layers=cfg.vla_feature_enhancer_layers,
        enhancer_inner_dim=cfg.enhancer_inner_dim,
        action_dim=cfg.action_dim,
        chunk_size=cfg.chunk_size,
        state_dim=cfg.state_dim,
        num_state_tokens=cfg.num_state_tokens,
        text_dropout=cfg.text_dropout,
        fusion_dropout=cfg.fusion_dropout,
        fusion_droppath=cfg.fusion_droppath,
        sub_sentence_present=cfg.sub_sentence_present,
        precision=cfg.precision,
        dinov3_output_hidden_states=cfg.dinov3_output_hidden_states,
    )
    if cfg.phase_source != DEFAULT_PHASE_SOURCE:
        policy.require_subgoal_support(require_completion=cfg.phase_source == "learned")

    if cfg.dry_run_model_load:
        logging.info("dry_run_model_load=True; exiting before LIBERO rollout.")
        return 0.0

    _ensure_libero_import_path(cfg)
    from libero.libero import benchmark

    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[cfg.task_suite_name]()
    n_tasks = task_suite.n_tasks if cfg.max_tasks <= 0 else min(cfg.max_tasks, task_suite.n_tasks)
    if cfg.task_ids:
        task_ids = [int(item.strip()) for item in cfg.task_ids.split(",") if item.strip()]
        if not task_ids:
            raise ValueError("--task_ids did not contain any task indices")
        invalid = [task_id for task_id in task_ids if task_id < 0 or task_id >= task_suite.n_tasks]
        if invalid:
            raise ValueError(f"task ids out of range for {cfg.task_suite_name}: {invalid}")
        if len(set(task_ids)) != len(task_ids):
            raise ValueError("--task_ids cannot contain duplicates")
    else:
        task_ids = list(range(n_tasks))
    if instruction_spec and task_ids != [instruction_spec.task_id]:
        raise ValueError(
            f"{cfg.instruction_mode} requires exactly --task_ids {instruction_spec.task_id}"
        )
    phase_specs: dict[int, SubgoalTaskSpec] = {}
    if cfg.phase_source != DEFAULT_PHASE_SOURCE:
        for task_id in task_ids:
            phase_specs[task_id] = get_subgoal_task_spec(task_id)

    summary = {
        "script": "turbovla_libero_evaluation",
        "ckpt_path": cfg.ckpt_path,
        "task_suite_name": cfg.task_suite_name,
        "requested_task_ids": task_ids,
        "requested_episode_ids": requested_episode_ids,
        "num_trials_per_task": cfg.num_trials_per_task,
        "num_open_loop_steps": cfg.num_open_loop_steps,
        "instruction_mode": cfg.instruction_mode,
        "oracle_instruction_spec": instruction_spec.summary() if instruction_spec else None,
        "phase_source": cfg.phase_source,
        "active_subgoal_scope": cfg.active_subgoal_scope,
        "completion_threshold": cfg.completion_threshold,
        "completion_confirmations": cfg.completion_confirmations,
        "phase_predicate_telemetry": cfg.phase_source != DEFAULT_PHASE_SOURCE,
        "predicate_telemetry_used_for_control": cfg.phase_source == "oracle",
        "subgoal_task_specs": {
            str(task_id): spec.as_dict()
            for task_id, spec in phase_specs.items()
        },
        "seed": cfg.seed,
        "precision": cfg.precision,
        "dinov3_output_hidden_states": cfg.dinov3_output_hidden_states,
        "tasks": [],
        "total_episodes": 0,
        "total_successes": 0,
        "overall_success_rate": 0.0,
    }

    total_episodes = 0
    total_successes = 0
    video_root = Path(cfg.video_out_path) / Path(cfg.ckpt_path).stem / cfg.task_suite_name
    video_root.mkdir(parents=True, exist_ok=True)

    for task_id in tqdm.tqdm(task_ids, desc="tasks"):
        # The released 500-episode results evaluated each task in an isolated
        # process. Resetting here preserves that exact seed contract when a
        # single invocation evaluates multiple task IDs.
        set_seed_everywhere(cfg.seed)
        task = task_suite.get_task(task_id)
        if instruction_spec and task.language != instruction_spec.task_description:
            raise ValueError(
                f"{cfg.instruction_mode} expected {instruction_spec.task_description!r}, got {task.language!r}"
            )
        if task_id in phase_specs and task.language != phase_specs[task_id].task_description:
            raise ValueError(
                f"subgoal task {task_id} expected {phase_specs[task_id].task_description!r}, "
                f"got {task.language!r}"
            )
        initial_states = task_suite.get_task_init_states(task_id)
        if not str(cfg.episode_ids).strip() and cfg.num_trials_per_task > len(initial_states):
            raise ValueError(
                f"{cfg.task_suite_name} task {task_id} has only {len(initial_states)} initial states, "
                f"but num_trials_per_task={cfg.num_trials_per_task}"
            )
        try:
            episode_ids = _resolve_episode_ids(cfg, num_available=len(initial_states))
        except ValueError as exc:
            raise ValueError(
                f"invalid episode selection for {cfg.task_suite_name} task {task_id} "
                f"with {len(initial_states)} initial states: {exc}"
            ) from exc

        env, task_description = _make_libero_env(task, cfg)
        task_successes = 0
        task_episodes = 0
        episode_results: list[dict[str, Any]] = []
        try:
            for episode_idx in tqdm.tqdm(episode_ids, desc=f"task {task_id}", leave=False):
                episode_result = _run_episode(
                    cfg,
                    env,
                    policy,
                    task_description,
                    initial_states[episode_idx],
                    get_libero_dummy_action,
                    rotate_libero_image,
                    task_id=task_id,
                )
                success = episode_result.success
                task_episodes += 1
                total_episodes += 1
                if success:
                    task_successes += 1
                    total_successes += 1

                suffix = "success" if success else "failure"
                logging.info(
                    "task=%d episode=%d success=%s running=%d/%d %.1f%%",
                    task_id,
                    episode_idx,
                    success,
                    total_successes,
                    total_episodes,
                    100.0 * total_successes / max(total_episodes, 1),
                )
                if cfg.save_video:
                    _save_video(
                        video_root / f"task{task_id:02d}_ep{episode_idx:03d}_{suffix}.mp4",
                        episode_result.replay_images,
                    )
                episode_results.append(episode_result.summary(episode_idx, cfg.instruction_mode))
        finally:
            env.close()

        task_rate = task_successes / max(task_episodes, 1)
        summary["tasks"].append(
            {
                "task_id": task_id,
                "task_description": task_description,
                "requested_episode_ids": episode_ids,
                "episodes": task_episodes,
                "successes": task_successes,
                "success_rate": task_rate,
                "episode_results": episode_results,
            }
        )
        logging.info("task=%d success_rate=%.4f (%d/%d)", task_id, task_rate, task_successes, task_episodes)

    final_rate = total_successes / max(total_episodes, 1)
    summary["total_episodes"] = total_episodes
    summary["total_successes"] = total_successes
    summary["overall_success_rate"] = final_rate

    result_path = _result_path(cfg)
    result_path.parent.mkdir(parents=True, exist_ok=True)
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    logging.info("Final success rate: %.4f (%d/%d)", final_rate, total_successes, total_episodes)
    logging.info("Saved result json: %s", result_path)
    return final_rate


def main():
    eval_libero(parse_args())


if __name__ == "__main__":
    main()
