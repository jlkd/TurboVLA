"""Shared subgoal specifications and pure cache-building utilities.

The simulator-facing feature-cache script deliberately keeps its transition
bookkeeping here so the no-op, chunking, and predicate-latch contract can be
tested without importing LIBERO, MuJoCo, TensorFlow, or the TurboVLA model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

import numpy as np


DEFAULT_ACTION_HORIZON = 12
DEFAULT_NOOP_THRESHOLD = 1e-4


@dataclass(frozen=True)
class SubgoalTaskSpec:
    """Ordered two-subgoal specification for one LIBERO-Long task."""

    task_id: int
    task_description: str
    raw_hdf5_name: str
    active_instructions: tuple[str, str]
    predicate_names: tuple[str, str]
    predicates: tuple[tuple[str, str, str], tuple[str, str, str]]

    def as_dict(self) -> dict[str, object]:
        return {
            "task_id": self.task_id,
            "task_description": self.task_description,
            "raw_hdf5_name": self.raw_hdf5_name,
            "active_instructions": list(self.active_instructions),
            "predicate_names": list(self.predicate_names),
            "predicates": [list(predicate) for predicate in self.predicates],
        }


SUBGOAL_TASK_SPECS: dict[int, SubgoalTaskSpec] = {
    0: SubgoalTaskSpec(
        task_id=0,
        task_description="put both the alphabet soup and the tomato sauce in the basket",
        raw_hdf5_name=(
            "LIVING_ROOM_SCENE2_put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket_demo.hdf5"
        ),
        active_instructions=(
            "pick up the alphabet soup and place it in the basket",
            "pick up the tomato sauce and place it in the basket",
        ),
        predicate_names=("alphabet_soup_in_basket", "tomato_sauce_in_basket"),
        predicates=(
            ("in", "alphabet_soup_1", "basket_1_contain_region"),
            ("in", "tomato_sauce_1", "basket_1_contain_region"),
        ),
    ),
    6: SubgoalTaskSpec(
        task_id=6,
        task_description=(
            "put the white mug on the plate and put the chocolate pudding to the right of the plate"
        ),
        raw_hdf5_name=(
            "LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate_and_put_the_chocolate_pudding_"
            "to_the_right_of_the_plate_demo.hdf5"
        ),
        active_instructions=(
            "put the white mug on the plate",
            "put the chocolate pudding to the right of the plate",
        ),
        predicate_names=("white_mug_on_plate", "chocolate_pudding_right_of_plate"),
        predicates=(
            ("on", "porcelain_mug_1", "plate_1"),
            ("on", "chocolate_pudding_1", "living_room_table_plate_right_region"),
        ),
    ),
}


def get_subgoal_task_spec(task_id: int) -> SubgoalTaskSpec:
    try:
        return SUBGOAL_TASK_SPECS[int(task_id)]
    except KeyError as exc:
        supported = ", ".join(str(item) for item in sorted(SUBGOAL_TASK_SPECS))
        raise ValueError(f"unsupported subgoal task {task_id}; choose from {supported}") from exc


def parse_index_spec(value: str, *, minimum: int = 0, maximum: int | None = None) -> list[int]:
    """Parse comma-separated indices and inclusive ``start:end`` ranges.

    ``0:49`` therefore means all 50 official LIBERO demonstrations.  A hyphen
    is accepted as an equivalent inclusive range separator for CLI ergonomics.
    Duplicate indices are removed while preserving first occurrence order.
    """

    raw = str(value).strip()
    if not raw:
        raise ValueError("index specification cannot be empty")

    parsed: list[int] = []
    seen: set[int] = set()
    for token in raw.split(","):
        token = token.strip()
        if not token:
            raise ValueError(f"empty item in index specification {value!r}")
        separator = ":" if ":" in token else ("-" if "-" in token[1:] else None)
        if separator is None:
            items: Iterable[int] = (int(token),)
        else:
            parts = token.split(separator)
            if len(parts) != 2 or not parts[0] or not parts[1]:
                raise ValueError(f"invalid inclusive range {token!r}")
            start, end = (int(item) for item in parts)
            if end < start:
                raise ValueError(f"descending range is not allowed: {token!r}")
            items = range(start, end + 1)

        for index in items:
            if index < minimum:
                raise ValueError(f"index {index} is below minimum {minimum}")
            if maximum is not None and index > maximum:
                raise ValueError(f"index {index} exceeds maximum {maximum}")
            if index not in seen:
                parsed.append(index)
                seen.add(index)
    return parsed


def is_noop_action(
    action: Sequence[float] | np.ndarray,
    previous_kept_action: Sequence[float] | np.ndarray | None = None,
    *,
    threshold: float = DEFAULT_NOOP_THRESHOLD,
) -> bool:
    """Return the exact no-op decision used by dataset regeneration.

    The first candidate ignores gripper state.  Later candidates are removed
    only when their arm command is near zero and their gripper command equals
    the previous *kept* action's gripper command.
    """

    current = np.asarray(action, dtype=np.float32).reshape(-1)
    if current.size < 2:
        raise ValueError(f"action must contain arm and gripper dimensions, got {current.shape}")
    arm_is_zero = float(np.linalg.norm(current[:-1])) < float(threshold)
    if previous_kept_action is None:
        return arm_is_zero
    previous = np.asarray(previous_kept_action, dtype=np.float32).reshape(-1)
    if previous.shape != current.shape:
        raise ValueError(f"action shape changed from {previous.shape} to {current.shape}")
    return arm_is_zero and bool(current[-1] == previous[-1])


def filter_noop_actions(
    actions: Sequence[Sequence[float]] | np.ndarray,
    *,
    threshold: float = DEFAULT_NOOP_THRESHOLD,
) -> tuple[np.ndarray, np.ndarray]:
    """Return source indices and actions retained by regeneration filtering."""

    array = np.asarray(actions, dtype=np.float32)
    if array.ndim != 2 or array.shape[0] == 0:
        raise ValueError(f"actions must be a non-empty [T,D] array, got {array.shape}")
    kept_indices: list[int] = []
    kept_actions: list[np.ndarray] = []
    previous: np.ndarray | None = None
    for index, action in enumerate(array):
        if is_noop_action(action, previous, threshold=threshold):
            continue
        kept_indices.append(index)
        kept_actions.append(action.copy())
        previous = action
    if not kept_actions:
        raise ValueError("no actions remain after no-op filtering")
    return np.asarray(kept_indices, dtype=np.int64), np.stack(kept_actions).astype(np.float32)


def build_action_chunk(
    actions: Sequence[Sequence[float]] | np.ndarray,
    start: int,
    *,
    horizon: int = DEFAULT_ACTION_HORIZON,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a last-action-padded action chunk and validity mask."""

    array = np.asarray(actions, dtype=np.float32)
    if array.ndim != 2 or array.shape[0] == 0:
        raise ValueError(f"actions must be a non-empty [T,D] array, got {array.shape}")
    if horizon < 1:
        raise ValueError("horizon must be positive")
    if start < 0 or start >= len(array):
        raise IndexError(f"chunk start {start} is outside 0..{len(array) - 1}")
    valid_length = min(int(horizon), len(array) - int(start))
    chunk = array[start : start + valid_length]
    if valid_length < horizon:
        padding = np.repeat(chunk[-1][None, :], horizon - valid_length, axis=0)
        chunk = np.concatenate([chunk, padding], axis=0)
    mask = np.zeros(horizon, dtype=np.float32)
    mask[:valid_length] = 1.0
    return chunk.astype(np.float32, copy=False), mask


def direct_state_pair(source_action_index: int, state_count: int) -> tuple[int, int | None]:
    """Return raw pre/post state indices for one source action.

    Official LIBERO HDF5 trajectories store action ``j`` beside its pre-action
    state ``states[j]``.  The defensible direct-state label for its post-action
    boundary is therefore ``states[j + 1]`` when that snapshot exists.  The
    final action has no recorded post snapshot and must be executed from its
    restored pre-action state if a post label is required.
    """

    source_action_index = int(source_action_index)
    state_count = int(state_count)
    if state_count < 1:
        raise ValueError("state_count must be positive")
    if source_action_index < 0 or source_action_index >= state_count:
        raise IndexError(
            f"source action {source_action_index} has no aligned pre-action state "
            f"in a {state_count}-state trajectory"
        )
    post_index = source_action_index + 1
    return source_action_index, post_index if post_index < state_count else None


@dataclass
class PredicateTrace:
    """Track instantaneous labels, first-completion order, and a persistent phase."""

    predicate_names: tuple[str, str]
    first_satisfied_tick: int | None = None
    second_satisfied_tick: int | None = None
    first_latched: bool = False
    first_false_after_latch: bool = False

    def observe(self, predicates: Mapping[str, bool], *, tick: int) -> tuple[bool, bool]:
        missing = [name for name in self.predicate_names if name not in predicates]
        if missing:
            raise KeyError(f"predicate observation is missing {missing}")
        first = bool(predicates[self.predicate_names[0]])
        second = bool(predicates[self.predicate_names[1]])
        if self.first_latched and not first:
            self.first_false_after_latch = True
        if first and self.first_satisfied_tick is None:
            self.first_satisfied_tick = int(tick)
        if second and self.second_satisfied_tick is None:
            self.second_satisfied_tick = int(tick)
        self.first_latched = self.first_latched or first
        return first, second

    @property
    def phase(self) -> int:
        return int(self.first_latched)

    @property
    def complete(self) -> bool:
        return self.first_satisfied_tick is not None and self.second_satisfied_tick is not None

    @property
    def first_before_second(self) -> bool:
        return bool(
            self.complete
            and int(self.first_satisfied_tick) < int(self.second_satisfied_tick)
        )
