import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np
import torch
from torch import nn

from experiments.libero import train_per_task_specialists as trainer
from turbovla.models.configuration import TurboVLAConfig


class ConstantHead(nn.Module):
    def __init__(self, value: float) -> None:
        super().__init__()
        self.value = nn.Parameter(torch.tensor(value))

    def forward(self, condition, state):
        return self.value.expand(condition.shape[0], 12, 7)


def _write_cache(path: Path) -> None:
    # One valid train and validation row per task, plus one masked task-6 row.
    rows = [
        (0, 0, 0, 1),
        (0, 40, 1, 1),
        (6, 0, 0, 1),
        (6, 1, 0, 0),
        (6, 40, 1, 1),
    ]
    count = len(rows)
    with h5py.File(path, "w") as handle:
        handle.attrs["state_source"] = "direct"
        handle.attrs["checkpoint_sha256"] = "base-sha"
        handle.attrs["action_horizon"] = 12
        samples = handle.create_group("samples")
        samples.create_dataset(
            "condition", data=np.zeros((count, 533, 256), dtype=np.float16)
        )
        samples.create_dataset("state", data=np.zeros((count, 8), dtype=np.float32))
        samples.create_dataset(
            "actions", data=np.zeros((count, 12, 7), dtype=np.float32)
        )
        samples.create_dataset(
            "action_mask", data=np.ones((count, 12), dtype=np.float32)
        )
        samples.create_dataset(
            "task_id", data=np.asarray([row[0] for row in rows], dtype=np.int16)
        )
        samples.create_dataset(
            "demo_id", data=np.asarray([row[1] for row in rows], dtype=np.int16)
        )
        samples.create_dataset(
            "split", data=np.asarray([row[2] for row in rows], dtype=np.uint8)
        )
        samples.create_dataset(
            "action_label_valid",
            data=np.asarray([row[3] for row in rows], dtype=np.uint8),
        )


def _checkpoint_states():
    base = {
        **{f"shared.{index}": torch.tensor(float(index)) for index in range(602)},
        **{
            f"action_head.parameter_{index}": torch.tensor(float(index))
            for index in range(70)
        },
    }
    joint = {name: value.clone() for name, value in base.items()}
    for name in joint:
        if name.startswith(trainer.ACTION_PREFIX):
            joint[name] = joint[name] + 1
    joint.update(
        {f"completion_head.extra_{index}": torch.tensor(float(index)) for index in range(20)}
    )
    config = TurboVLAConfig().to_dict()
    base_payload = {
        "model_config": config,
        "suite": "long",
        "model_state_dict": base,
    }
    joint_payload = {
        "model_config": config,
        "suite": "long",
        "base_checkpoint_sha256": "base-sha",
        "metadata": {
            "arm": "continued_bc",
            "train_action_head": True,
            "base_checkpoint_sha256": "base-sha",
        },
        "model_state_dict": joint,
    }
    return base_payload, joint_payload


class PerTaskSpecialistTrainerTest(unittest.TestCase):
    def test_cli_defaults_are_the_fixed_primary_protocol(self):
        args = trainer.parse_args([])
        self.assertEqual((args.batch_size, args.grad_accum_steps), (4, 4))
        self.assertEqual((args.max_steps, args.warmup_steps, args.val_every), (200, 20, 25))
        self.assertEqual(args.lr, 3e-6)
        self.assertEqual(args.weight_decay, 1e-4)
        self.assertEqual(args.precision, "bf16_amp")
        self.assertEqual(args.seed, 42)
        self.assertEqual(args.min_macro_gain, 1e-4)

        smoke = trainer.parse_args(["--smoke"])
        self.assertEqual((smoke.max_steps, smoke.warmup_steps, smoke.val_every), (1, 0, 1))
        with self.assertRaises(SystemExit):
            trainer.parse_args(["--max-steps", "201"])

    def test_exact_sampler_yields_effective_batch_sixteen(self):
        sampler = trainer.ExactTaskBatchSampler(
            5,
            optimizer_steps=3,
            grad_accum_steps=4,
            microbatch_size=4,
            seed=42,
        )
        batches = list(sampler)
        self.assertEqual(len(batches), 12)
        self.assertTrue(all(len(batch) == 4 for batch in batches))
        self.assertTrue(all(0 <= index < 5 for batch in batches for index in batch))
        self.assertEqual(
            batches,
            list(
                trainer.ExactTaskBatchSampler(
                    5,
                    optimizer_steps=3,
                    grad_accum_steps=4,
                    microbatch_size=4,
                    seed=42,
                )
            ),
        )

    def test_cache_audit_filters_invalid_rows_taskwise(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "target.h5"
            _write_cache(path)
            audit = trainer.inspect_target_cache(
                path,
                base_sha256="base-sha",
                require_full_demos=False,
            )
            self.assertEqual(audit.invalid_pairs, ((6, 1),))
            self.assertEqual(audit.invalid_rows, 1)
            self.assertEqual(len(audit.task_valid_train_indices[0]), 1)
            self.assertEqual(len(audit.task_valid_train_indices[6]), 1)
            self.assertEqual(len(audit.task_train_indices[6]), 2)
            dataset = trainer.CachedTaskActions(
                path,
                audit.task_valid_train_indices[6],
                6,
            )
            row = dataset[0]
            self.assertEqual(row["task_id"].item(), 6)
            self.assertEqual(row["action_label_valid"].item(), 1.0)
            dataset.close()

    def test_pure_masked_action_l1_and_gradient(self):
        head = ConstantHead(1.0)
        mask = torch.zeros(2, 12)
        mask[0, :2] = 1
        mask[1, :4] = 1
        batch = {
            "condition": torch.zeros(2, 3, 2),
            "state": torch.zeros(2, 8),
            "actions": torch.zeros(2, 12, 7),
            "action_mask": mask,
            "action_label_valid": torch.tensor([1.0, 0.0]),
        }
        output = trainer.compute_action_loss(head, batch)
        self.assertAlmostEqual(output["loss"].item(), 1.0)
        self.assertEqual(output["denominator"].item(), 14.0)
        output["loss"].backward()
        self.assertIsNotNone(head.value.grad)

    def test_joint_source_audit_and_merge_preserve_every_shared_tensor(self):
        base_payload, joint_payload = _checkpoint_states()
        base, joint_action, audit = trainer.audit_checkpoint_sources(
            base_payload,
            joint_payload,
            base_sha256="base-sha",
        )
        self.assertEqual(audit["base_tensor_count"], 672)
        self.assertEqual(audit["joint_tensor_count"], 692)
        self.assertEqual(audit["action_tensor_count"], 70)
        self.assertTrue(audit["shared_tensors_identical"])

        selected = {name: value + 1 for name, value in joint_action.items()}
        merged = trainer.merge_specialist_state(base, selected)
        self.assertEqual(set(merged), set(base))
        for name in base:
            if name.startswith(trainer.ACTION_PREFIX):
                self.assertFalse(torch.equal(merged[name], base[name]))
            else:
                self.assertTrue(torch.equal(merged[name], base[name]))

        broken = _checkpoint_states()[1]
        broken["model_state_dict"]["shared.0"] += 1
        with self.assertRaisesRegex(RuntimeError, "changed shared tensor"):
            trainer.audit_checkpoint_sources(
                base_payload,
                broken,
                base_sha256="base-sha",
            )

    def test_offline_gate_is_taskwise_and_requires_absolute_macro_gain(self):
        passing = {
            0: {
                "step0_validation_action_l1": 0.0670,
                "best_validation_action_l1": 0.0668,
            },
            6: {
                "step0_validation_action_l1": 0.0666,
                "best_validation_action_l1": 0.0665,
            },
        }
        gate = trainer.offline_gate(passing)
        self.assertTrue(gate["passed"])
        self.assertAlmostEqual(gate["macro_gain"], 0.00015)
        self.assertTrue(gate["per_task"]["0"]["non_worse"])

        too_small = {
            0: {
                "step0_validation_action_l1": 0.0670,
                "best_validation_action_l1": 0.06695,
            },
            6: {
                "step0_validation_action_l1": 0.0666,
                "best_validation_action_l1": 0.06655,
            },
        }
        self.assertFalse(trainer.offline_gate(too_small)["passed"])

        regressed = dict(passing)
        regressed[6] = {
            "step0_validation_action_l1": 0.0666,
            "best_validation_action_l1": 0.0667,
        }
        self.assertFalse(trainer.offline_gate(regressed)["passed"])

    def test_rollout_gate_is_fixed_and_not_used_for_selection(self):
        protocol = trainer.rollout_preregistration()
        self.assertFalse(protocol["protocol"]["checkpoint_selection_uses_rollouts"])
        self.assertEqual(protocol["enriched_screen"]["episodes"], 39)
        self.assertEqual(len(protocol["enriched_screen"]["episode_ids"]["0"]), 22)
        self.assertEqual(len(protocol["enriched_screen"]["episode_ids"]["6"]), 17)
        self.assertEqual(protocol["full_target_evaluation"]["episodes"], 100)
        self.assertIn("480/500", protocol["full_suite_gate_after_packaging"])


if __name__ == "__main__":
    unittest.main()
