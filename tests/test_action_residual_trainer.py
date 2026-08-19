import unittest

import torch
from torch import nn

from experiments.libero import train_action_residual as trainer
from turbovla.models.action_head import ActionResidualAdapter
from turbovla.models.configuration import (
    ActionHeadConfig,
    ActionResidualConfig,
    TurboVLAConfig,
)


class _AuditModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = nn.Linear(2, 2)
        self.action_head = nn.Linear(2, 2)
        self.action_residual_adapter = nn.Linear(2, 2)


class _LossModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.value = nn.Parameter(torch.tensor(1.0))
        self.last_indices = None
        self.last_scale = None

    def forward_from_condition(
        self,
        condition,
        state,
        *,
        action_residual_task_indices,
        action_residual_scale=None,
    ):
        self.last_indices = action_residual_task_indices.detach().clone()
        self.last_scale = action_residual_scale
        return self.value.expand(condition.shape[0], 12, 7)


def _batch():
    action_mask = torch.zeros(2, 12)
    action_mask[:, :2] = 1.0
    return {
        "condition": torch.zeros(2, 533, 256),
        "state": torch.zeros(2, 8),
        "actions": torch.zeros(2, 12, 7),
        "action_mask": action_mask,
        "action_label_valid": torch.tensor([1.0, 0.0]),
        "task_id": torch.tensor([0, 6]),
    }


def _scale_metrics(macros):
    return {
        str(float(alpha)): {
            "macro_action_l1": macro,
            "per_task_action_l1": {"0": macro, "6": macro},
        }
        for alpha, macro in zip(trainer.ALPHA_GRID, macros)
    }


class ActionResidualTrainerTest(unittest.TestCase):
    def test_cli_smoke_defaults(self):
        args = trainer.parse_args(["--max-steps", "1"])
        self.assertEqual(args.seed, 42)
        self.assertEqual(args.warmup_steps, 0)
        self.assertEqual(args.max_residual, 0.25)
        self.assertEqual(args.gripper_max_residual, 2.0)
        self.assertEqual(args.cache, "outputs/subgoal_cache/long_tasks0_6_replan12_direct.hdf5")

    def test_config_uses_exact_target_instructions_and_selected_architecture(self):
        args = trainer.parse_args(["--max-steps", "1"])
        config, saved = trainer.enabled_model_config(args, TurboVLAConfig().to_dict())
        self.assertTrue(config.action_residual.enabled)
        self.assertEqual(tuple(config.action_residual.target_instructions), trainer.TARGET_INSTRUCTIONS)
        self.assertEqual(saved["action_residual"]["target_instructions"], list(trainer.TARGET_INSTRUCTIONS))
        adapter = ActionResidualAdapter(config.action_residual, ActionHeadConfig(), 256)
        self.assertEqual(sum(parameter.numel() for parameter in adapter.parameters()), 35_799)

    def test_base_and_delta_load_audits_require_exact_residual_key_set(self):
        model = _AuditModel()
        full = model.state_dict()
        old = {
            name: tensor
            for name, tensor in full.items()
            if not name.startswith(trainer.RESIDUAL_PREFIX)
        }
        missing = trainer.audited_base_load(model, old)
        self.assertEqual(set(missing), {
            "action_residual_adapter.weight",
            "action_residual_adapter.bias",
        })
        partial_old = {**old, "action_residual_adapter.weight": full["action_residual_adapter.weight"]}
        with self.assertRaisesRegex(RuntimeError, "expected_missing"):
            trainer.audited_base_load(model, partial_old)

        delta = {
            name: tensor
            for name, tensor in full.items()
            if name.startswith(trainer.RESIDUAL_PREFIX)
        }
        trainer.audited_delta_load(model, delta)
        with self.assertRaisesRegex(RuntimeError, "delta mismatch"):
            trainer.audited_delta_load(
                model,
                {"action_residual_adapter.weight": delta["action_residual_adapter.weight"]},
            )

    def test_freeze_policy_updates_only_adapter(self):
        model = _AuditModel()
        names = trainer.configure_trainable(model)
        self.assertEqual(set(names), {
            "action_residual_adapter.weight",
            "action_residual_adapter.bias",
        })
        self.assertFalse(model.training)
        self.assertFalse(model.action_head.training)
        self.assertTrue(model.action_residual_adapter.training)
        self.assertTrue(all(not parameter.requires_grad for parameter in model.base.parameters()))
        self.assertTrue(all(not parameter.requires_grad for parameter in model.action_head.parameters()))

    def test_loss_routes_tasks_and_respects_action_validity_mask(self):
        model = _LossModel()
        output = trainer.compute_loss(model, _batch(), residual_scale=0.5)
        self.assertEqual(model.last_indices.tolist(), [0, 1])
        self.assertEqual(model.last_scale, 0.5)
        self.assertAlmostEqual(float(output["loss"]), 1.0)
        self.assertEqual(float(output["denominator"]), 14.0)
        output["loss"].backward()
        self.assertIsNotNone(model.value.grad)
        with self.assertRaisesRegex(ValueError, "unsupported task IDs"):
            trainer.task_indices(torch.tensor([0, 1]))

    def test_scale_selection_uses_smallest_alpha_retaining_eighty_percent(self):
        metrics = _scale_metrics([1.0, 0.9, 0.84, 0.83, 0.8])
        selection = trainer.scale_selection(metrics)
        self.assertEqual(selection["selected_alpha"], 0.5)
        self.assertTrue(selection["offline_gain_gate_passed"])

        regressed = _scale_metrics([1.0, 1.01, 1.02, 1.03, 1.04])
        selection = trainer.scale_selection(regressed)
        self.assertEqual(selection["selected_alpha"], 0.0)
        self.assertFalse(selection["offline_gain_gate_passed"])


if __name__ == "__main__":
    unittest.main()
