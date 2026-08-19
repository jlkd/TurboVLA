import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import h5py
import numpy as np
import torch

from scripts.libero.cache_rehearsal_features import (
    EXPECTED_FULL_SAMPLE_COUNT,
    OFFSCOPE_TASK_IDS,
    PendingSample,
    RehearsalCacheWriter,
    _cache_demo,
    _encode_and_append,
    demo_boundaries,
    parse_args,
    raw_hdf5_path,
    validate_args,
)


CONDITION_SHAPE = (533, 256)


def cache_batch(count: int) -> dict[str, np.ndarray]:
    return {
        "condition": np.zeros((count, *CONDITION_SHAPE), dtype=np.float16),
        "state": np.zeros((count, 8), dtype=np.float32),
        "actions": np.zeros((count, 12, 7), dtype=np.float32),
        "action_mask": np.ones((count, 12), dtype=np.float32),
        "action_label_valid": np.ones(count, dtype=np.uint8),
        "task_id": np.ones(count, dtype=np.int16),
        "demo_id": np.arange(count, dtype=np.int16),
        "kept_step_index": np.arange(count, dtype=np.int32),
        "source_action_index": np.arange(count, dtype=np.int32),
        "split": np.zeros(count, dtype=np.uint8),
    }


class RehearsalCacheArgumentsTest(unittest.TestCase):
    def test_defaults_are_offscope_only_and_use_shared_cache_directory(self):
        args = parse_args([])

        task_ids, episode_ids = validate_args(args)
        self.assertEqual(task_ids, list(OFFSCOPE_TASK_IDS))
        self.assertEqual(episode_ids, list(range(50)))
        self.assertEqual(
            args.output,
            "outputs/subgoal_cache/long_offscope8_replan12_direct.hdf5",
        )
        self.assertEqual(args.image_size, 256)
        self.assertEqual(args.chunk_size, 12)
        self.assertEqual(EXPECTED_FULL_SAMPLE_COUNT, 9380)

    def test_target_tasks_and_invalid_sample_limit_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "restricted to off-scope tasks"):
            parse_args(["--task-ids", "0,1"])
        with self.assertRaisesRegex(ValueError, "must be -1 or positive"):
            parse_args(["--max-samples", "0"])


class RehearsalBoundaryTest(unittest.TestCase):
    def test_boundaries_follow_kept_actions_and_stride_twelve(self):
        initial_noop = np.zeros((1, 7), dtype=np.float32)
        kept = np.zeros((25, 7), dtype=np.float32)
        kept[:, 0] = 0.1
        actions = np.concatenate([initial_noop, kept], axis=0)

        source_indices, kept_actions, boundaries = demo_boundaries(actions)

        np.testing.assert_array_equal(source_indices, np.arange(1, 26))
        np.testing.assert_array_equal(kept_actions, kept)
        np.testing.assert_array_equal(boundaries, np.asarray([0, 12, 24]))
        np.testing.assert_array_equal(source_indices[boundaries], [1, 13, 25])

    def test_raw_path_uses_the_bddl_stem(self):
        task = SimpleNamespace(bddl_file="KITCHEN_SCENE7_demo_task.bddl")

        self.assertEqual(
            raw_hdf5_path("/datasets/libero_10", task),
            Path("/datasets/libero_10/KITCHEN_SCENE7_demo_task_demo.hdf5"),
        )

    def test_direct_restore_resets_environment_before_first_state(self):
        class FakeEnv:
            def __init__(self):
                self.events = []

            def reset(self):
                self.events.append("reset")

            def set_init_state(self, state):
                self.events.append("set_init_state")
                return {"state": np.asarray(state, dtype=np.float32)}

        env = FakeEnv()
        demo = {
            "actions": np.asarray([[0.1, 0, 0, 0, 0, 0, 1]], dtype=np.float32),
            "states": np.arange(8, dtype=np.float64).reshape(1, 8),
        }
        args = SimpleNamespace(
            chunk_size=12,
            noop_threshold=1e-4,
            max_samples=1,
            image_size=256,
            feature_batch_size=8,
        )
        pending = []
        image = np.zeros((256, 256, 3), dtype=np.uint8)

        with patch(
            "scripts.libero.cache_rehearsal_features._explicit_camera_pair",
            return_value=(image, image),
        ):
            result = _cache_demo(
                env=env,
                demo_group=demo,
                task_id=1,
                demo_id=0,
                instruction="instruction",
                args=args,
                action_min=-np.ones(7, dtype=np.float32),
                action_max=np.ones(7, dtype=np.float32),
                normalize_gripper=False,
                policy=None,
                writer=SimpleNamespace(count=0),
                pending=pending,
                rotate_image=lambda value: value,
                state_from_obs=lambda obs: obs["state"],
            )

        self.assertEqual(env.events, ["reset", "set_init_state"])
        self.assertEqual(result["cached_samples"], 1)
        self.assertEqual(len(pending), 1)
        self.assertEqual(pending[0].source_action_index, 0)


class RehearsalCacheWriterTest(unittest.TestCase):
    def test_writer_emits_common_schema_and_all_valid_action_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cache.hdf5"
            writer = RehearsalCacheWriter(path)
            writer.append(cache_batch(2))
            writer.close()

            with h5py.File(path, "r") as handle:
                samples = handle["samples"]
                expected_core = {
                    "condition",
                    "state",
                    "actions",
                    "action_mask",
                    "action_label_valid",
                    "task_id",
                    "demo_id",
                    "split",
                }
                self.assertTrue(expected_core.issubset(samples.keys()))
                self.assertEqual(samples["condition"].shape, (2, 533, 256))
                self.assertEqual(samples["condition"].dtype, np.dtype(np.float16))
                self.assertEqual(samples["state"].shape, (2, 8))
                self.assertEqual(samples["actions"].shape, (2, 12, 7))
                np.testing.assert_array_equal(samples["action_label_valid"][:], [1, 1])

    def test_writer_validates_entire_batch_before_resizing(self):
        with tempfile.TemporaryDirectory() as directory:
            writer = RehearsalCacheWriter(Path(directory) / "cache.hdf5")
            malformed = cache_batch(2)
            malformed["state"] = np.zeros((1, 8), dtype=np.float32)

            with self.assertRaisesRegex(ValueError, "state has shape"):
                writer.append(malformed)
            self.assertEqual(writer.count, 0)
            writer.close()


class _FakeModel:
    def __init__(self) -> None:
        self.instructions = None

    def encode_condition(self, instructions, samples):
        self.instructions = list(instructions)
        batch_size = len(instructions)
        values = torch.arange(batch_size, dtype=torch.float32).reshape(-1, 1, 1)
        return values.expand(batch_size, *CONDITION_SHAPE)


class _FakePolicy:
    def __init__(self) -> None:
        self.model = _FakeModel()

    def _build_batch(self, primary, wrist, states):
        normalized = torch.from_numpy(np.stack(states)).float() + 0.5
        return {"pixels": torch.zeros(len(primary), 1)}, normalized

    @staticmethod
    def _prepare_model_inputs(samples, states):
        return samples, states


class RehearsalEncodingTest(unittest.TestCase):
    @staticmethod
    def _pending(demo_id: int, task_id: int, value: float) -> PendingSample:
        return PendingSample(
            primary_image=np.zeros((2, 2, 3), dtype=np.uint8),
            wrist_image=np.zeros((2, 2, 3), dtype=np.uint8),
            raw_state=np.full(8, value, dtype=np.float32),
            instruction=f"instruction {task_id}",
            actions=np.full((12, 7), value, dtype=np.float32),
            action_mask=np.ones(12, dtype=np.float32),
            task_id=task_id,
            demo_id=demo_id,
            kept_step_index=12,
            source_action_index=13,
        )

    def test_encoding_sets_episode_fixed_split_and_valid_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            writer = RehearsalCacheWriter(Path(directory) / "cache.hdf5")
            policy = _FakePolicy()
            pending = [self._pending(39, 1, 1.0), self._pending(40, 9, 2.0)]

            _encode_and_append(pending, policy=policy, writer=writer)

            self.assertEqual(pending, [])
            self.assertEqual(writer.count, 2)
            self.assertEqual(policy.model.instructions, ["instruction 1", "instruction 9"])
            np.testing.assert_array_equal(writer.datasets["split"][:], [0, 1])
            np.testing.assert_array_equal(writer.datasets["action_label_valid"][:], [1, 1])
            np.testing.assert_allclose(writer.datasets["state"][:], [[1.5] * 8, [2.5] * 8])
            self.assertEqual(float(writer.datasets["condition"][0, 0, 0]), 0.0)
            self.assertEqual(float(writer.datasets["condition"][1, 0, 0]), 1.0)
            writer.close()


if __name__ == "__main__":
    unittest.main()
