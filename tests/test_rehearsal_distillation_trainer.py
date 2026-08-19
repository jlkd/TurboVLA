import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np
import torch
from torch import nn

from experiments.libero import train_rehearsal_distillation as trainer


class ConstantHead(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = nn.Parameter(torch.tensor(float(value)))

    def forward(self, condition, state):
        return self.value.expand(condition.shape[0], 12, 7)


class ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.action_head = nn.Linear(2, 2)
        self.frozen = nn.Linear(2, 2)


def _write_cache(path, task_ids, *, expert):
    rows = []
    for task_id in task_ids:
        rows.extend(((task_id, 0, 0), (task_id, 40, 1)))
    count = len(rows)
    with h5py.File(path, "w") as handle:
        handle.attrs["state_source"] = "direct"
        handle.attrs["checkpoint_sha256"] = "base-sha"
        handle.attrs["action_horizon"] = 12
        samples = handle.create_group("samples")
        samples.create_dataset("condition", data=np.zeros((count, 533, 256), dtype=np.float16))
        samples.create_dataset("state", data=np.zeros((count, 8), dtype=np.float32))
        samples.create_dataset("task_id", data=np.asarray([row[0] for row in rows], dtype=np.int16))
        samples.create_dataset("demo_id", data=np.asarray([row[1] for row in rows], dtype=np.int16))
        samples.create_dataset("split", data=np.asarray([row[2] for row in rows], dtype=np.uint8))
        if expert:
            samples.create_dataset("actions", data=np.zeros((count, 12, 7), dtype=np.float32))
            samples.create_dataset("action_mask", data=np.ones((count, 12), dtype=np.float32))
            validity = np.ones(count, dtype=np.uint8)
            validity[0] = 0
            samples.create_dataset("action_label_valid", data=validity)


class RehearsalDistillationTrainerTest(unittest.TestCase):
    def test_sampler_has_exact_effective_batch_quotas(self):
        positions = {}
        position_to_task = {}
        cursor = 0
        for task_id in trainer.ALL_TASK_IDS:
            positions[task_id] = list(range(cursor, cursor + 20))
            position_to_task.update({value: task_id for value in positions[task_id]})
            cursor += 20
        sampler = trainer.ExactRehearsalBatchSampler(positions, optimizer_steps=2, seed=42)
        batches = list(sampler)
        self.assertEqual(len(batches), 8)
        for batch in batches:
            self.assertEqual(len(batch), 8)
            tasks = [position_to_task[position] for position in batch]
            self.assertEqual(tasks.count(0), 2)
            self.assertEqual(tasks.count(6), 2)
        first_step_tasks = [position_to_task[position] for batch in batches[:4] for position in batch]
        self.assertEqual(first_step_tasks.count(0), 8)
        self.assertEqual(first_step_tasks.count(6), 8)
        for task_id in trainer.RETENTION_TASK_IDS:
            self.assertEqual(first_step_tasks.count(task_id), 2)

    def test_loss_balances_expert_and_teacher_groups_and_backpropagates(self):
        student = ConstantHead(0.5)
        teacher = ConstantHead(0.0).requires_grad_(False)
        batch = {
            "condition": torch.zeros(8, 3, 2),
            "state": torch.zeros(8, 8),
            "actions": torch.cat((torch.ones(4, 12, 7), torch.zeros(4, 12, 7))),
            "action_mask": torch.ones(8, 12),
            "action_label_valid": torch.ones(8),
            "is_target": torch.tensor([True] * 4 + [False] * 4),
        }
        output = trainer.compute_rehearsal_loss(student, teacher, batch)
        self.assertAlmostEqual(output["target_expert_l1"].item(), 0.5)
        self.assertAlmostEqual(output["retention_teacher_l1"].item(), 0.5)
        self.assertAlmostEqual(output["loss"].item(), 0.5)
        output["loss"].backward()
        self.assertIsNotNone(student.value.grad)
        self.assertIsNone(teacher.value.grad)

    def test_offline_gate_and_rank_are_frozen_and_taskwise(self):
        base = {
            "target_expert_l1": {"0": 0.10, "6": 0.10},
            "retention_macro_l1": 0.0,
        }
        global_bc = {
            "target_expert_l1": {"0": 0.08, "6": 0.08},
            "retention_teacher_l1": {
                str(task_id): 0.02 for task_id in trainer.RETENTION_TASK_IDS
            },
            "retention_macro_l1": 0.02,
        }
        candidate = {
            "target_expert_l1": {"0": 0.081, "6": 0.081},
            "retention_teacher_l1": {
                str(task_id): 0.003 for task_id in trainer.RETENTION_TASK_IDS
            },
            "retention_macro_l1": 0.003,
        }
        passed = trainer.offline_gate(candidate, base_reference=base, global_reference=global_bc)
        self.assertTrue(passed["passed"])
        self.assertAlmostEqual(passed["min_target_gain_retained"], 0.95)
        self.assertAlmostEqual(passed["retention_macro"]["drift_recovered"], 0.85)

        failed_candidate = dict(candidate)
        failed_candidate["target_expert_l1"] = {"0": 0.085, "6": 0.081}
        failed = trainer.offline_gate(
            failed_candidate,
            base_reference=base,
            global_reference=global_bc,
        )
        self.assertFalse(failed["passed"])
        self.assertLess(trainer.selection_rank(passed, 50), trainer.selection_rank(failed, 25))

    def test_cache_contract_and_fixed_split(self):
        with tempfile.TemporaryDirectory() as directory:
            target_path = Path(directory) / "target.h5"
            retention_path = Path(directory) / "retention.h5"
            _write_cache(target_path, trainer.TARGET_TASK_IDS, expert=True)
            _write_cache(retention_path, trainer.RETENTION_TASK_IDS, expert=False)
            target = trainer.inspect_action_cache(
                target_path,
                expected_task_ids=trainer.TARGET_TASK_IDS,
                base_sha256="base-sha",
                require_expert_actions=True,
                require_full_demos=False,
            )
            retention = trainer.inspect_action_cache(
                retention_path,
                expected_task_ids=trainer.RETENTION_TASK_IDS,
                base_sha256="base-sha",
                require_expert_actions=False,
                require_full_demos=False,
            )
            self.assertEqual((target.train_episodes, target.val_episodes), (2, 2))
            self.assertEqual((retention.train_episodes, retention.val_episodes), (8, 8))
            dataset = trainer.CachedRehearsalDataset(
                target_path,
                retention_path,
                target.train_indices,
                retention.train_indices,
            )
            invalid = next(dataset[index] for index in range(len(dataset)) if dataset[index]["task_id"] == 0)
            self.assertEqual(invalid["action_label_valid"].item(), 0.0)
            dataset.close()

    def test_global_action_overlay_and_freezing_are_exact(self):
        model = ToyModel()
        base = {name: value.detach().clone() for name, value in model.state_dict().items()}
        global_state = {name: value.detach().clone() for name, value in base.items()}
        global_state["action_head.weight"].fill_(2.0)
        global_state["action_head.bias"].fill_(3.0)
        global_state["completion_head.fake"] = torch.tensor(1.0)
        names = trainer.overlay_global_action_head(model, base, global_state)
        self.assertEqual(set(names), {"action_head.weight", "action_head.bias"})
        torch.testing.assert_close(model.action_head.weight, torch.full_like(model.action_head.weight, 2.0))
        torch.testing.assert_close(model.frozen.weight, base["frozen.weight"])
        trainable = trainer.configure_trainable(model)
        self.assertEqual(set(trainable), {"action_head.weight", "action_head.bias"})
        self.assertFalse(model.frozen.weight.requires_grad)

    def test_cli_defaults_encode_preregistered_primary(self):
        args = trainer.parse_args([])
        self.assertEqual((args.batch_size, args.grad_accum_steps), (8, 4))
        self.assertEqual((args.max_steps, args.warmup_steps, args.val_every), (600, 50, 25))
        self.assertEqual(args.lr, 1e-5)
        self.assertEqual(args.seed, 42)
        self.assertEqual(args.min_target_gain_retained, 0.90)
        self.assertEqual(args.min_retention_drift_recovered, 0.80)

    def test_rollout_preregistration_is_fixed_before_candidate_results(self):
        protocol = trainer.rollout_preregistration()
        screen = protocol["enriched_screen"]
        self.assertEqual(screen["episodes"], 80)
        self.assertEqual(len(screen["target_episode_ids"]["0"]), 22)
        self.assertEqual(len(screen["target_episode_ids"]["6"]), 15)
        self.assertEqual(
            sum(len(values) for values in screen["retention_episode_ids"].values()),
            43,
        )
        self.assertEqual(protocol["full_evaluation"]["episodes"], 500)
        self.assertFalse(protocol["protocol"]["checkpoint_selection_uses_rollouts"])


if __name__ == "__main__":
    unittest.main()
