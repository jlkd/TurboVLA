import unittest
from unittest import mock

import torch
from torch import nn

from scripts.libero import build_target_action_head_checkpoint as target_builder
from turbovla.models import turbovla as model_module
from turbovla.models.configuration import (
    ActionHeadConfig,
    ActionResidualConfig,
    InteractionConfig,
    SubgoalConfig,
    TargetActionHeadConfig,
    TextEncoderConfig,
    TurboVLAConfig,
    VisionEncoderConfig,
)


class _FakeTextEncoder(nn.Module):
    def __init__(self, _config, hidden_dim):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.calls = []

    def forward(self, instructions, device):
        normalized = [str(item) for item in instructions]
        self.calls.append(normalized)
        batch_size = len(normalized)
        dims = torch.arange(self.hidden_dim, device=device, dtype=torch.float32) / 10.0
        tokens = torch.empty((batch_size, 3, self.hidden_dim), device=device)
        for index, instruction in enumerate(normalized):
            base = float(len(instruction))
            tokens[index, 0] = base + dims
            tokens[index, 1] = base + 2.0 + dims
            tokens[index, 2] = 1000.0 + dims
        key_padding_mask = torch.tensor(
            [[False, False, True]] * batch_size,
            device=device,
            dtype=torch.bool,
        )
        self_attention = torch.eye(3, device=device, dtype=torch.bool).expand(
            batch_size, -1, -1
        ).clone()
        return tokens, key_padding_mask, self_attention


class _FakeVisionEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.hidden_size = 4
        self.num_patches = 2

    def forward(self, pixel_values):
        batch_size, num_views = pixel_values.shape[:2]
        values = torch.arange(
            batch_size * num_views * self.num_patches * self.hidden_size,
            device=pixel_values.device,
            dtype=pixel_values.dtype,
        )
        return values.view(batch_size, num_views, self.num_patches, self.hidden_size)


class _FakeInteraction(nn.Module):
    def __init__(self, _config):
        super().__init__()
        self.last_key_padding_mask = None
        self.last_self_attention_masks = None

    def forward(
        self,
        visual_tokens,
        text_tokens,
        text_key_padding_mask,
        text_self_attention_masks,
    ):
        self.last_key_padding_mask = text_key_padding_mask.clone()
        self.last_self_attention_masks = text_self_attention_masks.clone()
        return visual_tokens, text_tokens


def _config(
    subgoal_enabled,
    completion_arch="mean_mlp",
    completion_nheads=8,
    action_residual=None,
    target_action_head=None,
):
    return TurboVLAConfig(
        text=TextEncoderConfig(padding_length=3, max_length=8),
        vision=VisionEncoderConfig(
            model_name_or_path="fake",
            image_size=2,
            num_views=2,
            frozen=True,
            compute_precision="fp32",
            dropout=0.0,
        ),
        interaction=InteractionConfig(
            hidden_dim=4,
            nheads=2,
            num_layers=1,
            dim_feedforward=8,
            enhancer_inner_dim=8,
            text_dropout=0.0,
            fusion_dropout=0.0,
            fusion_droppath=0.0,
            compute_precision="fp32",
        ),
        action=ActionHeadConfig(
            action_dim=2,
            state_dim=8,
            horizon=2,
            num_state_tokens=1,
            num_layers=1,
            mlp_hidden_dim=8,
            state_hidden_dim=4,
            dropout=0.0,
        ),
        action_residual=action_residual or ActionResidualConfig(),
        target_action_head=target_action_head or TargetActionHeadConfig(),
        subgoal=SubgoalConfig(
            enabled=subgoal_enabled,
            adapter_hidden_dim=6,
            completion_hidden_dim=5,
            completion_arch=completion_arch,
            completion_nheads=completion_nheads,
        ),
    )


def _build_from_config(config):
    with (
        mock.patch.object(model_module, "TurboVLATextEncoder", _FakeTextEncoder),
        mock.patch.object(model_module, "DINOv3VisionEncoder", _FakeVisionEncoder),
        mock.patch.object(model_module, "VisionLanguageInteraction", _FakeInteraction),
    ):
        model = model_module.TurboVLA(config)
    model.eval()
    return model


def _build_model(subgoal_enabled, completion_arch="mean_mlp", completion_nheads=8):
    return _build_from_config(
        _config(subgoal_enabled, completion_arch, completion_nheads)
    )


def _inputs(batch_size=2):
    samples = {"dinov3": torch.zeros(batch_size, 2, 3, 2, 2)}
    instructions = [f"full task {index}" for index in range(batch_size)]
    active_subgoals = [f"active {index}" for index in range(batch_size)]
    state = torch.zeros(batch_size, 8)
    return instructions, active_subgoals, samples, state


class SubgoalModelTest(unittest.TestCase):
    def test_target_action_head_routes_only_exact_instructions(self):
        torch.manual_seed(21)
        target_config = TargetActionHeadConfig(
            enabled=True,
            materialized_alpha=0.75,
            target_instructions=["full task 0"],
        )
        model = _build_from_config(
            _config(False, target_action_head=target_config)
        )
        model.target_action_head.load_state_dict(model.action_head.state_dict(), strict=True)
        with torch.no_grad():
            model.target_action_head.decoder.action_projection.layers[-1].bias.add_(1.0)
        instructions, _, samples, state = _inputs()
        condition = model.encode_condition(instructions, samples)
        base_actions = model.forward_from_condition(condition, state)
        routed = model(instructions, samples, state)

        self.assertEqual(
            model.target_action_mask(instructions, device=state.device).tolist(),
            [True, False],
        )
        self.assertFalse(torch.equal(routed[0], base_actions[0]))
        torch.testing.assert_close(routed[1], base_actions[1], rtol=0.0, atol=0.0)
        direct_target = model.target_action_head(condition[:1], state[:1])
        torch.testing.assert_close(routed[:1], direct_target, rtol=0.0, atol=0.0)
        self.assertEqual(
            model.target_action_mask(
                ["Full task 0", "full task 0 "],
                device=state.device,
            ).tolist(),
            [False, False],
        )
        bypassed = model.forward_from_condition(
            condition,
            state.unsqueeze(1),
            target_action_head_mask=torch.zeros(2, dtype=torch.bool),
        )
        torch.testing.assert_close(bypassed, base_actions, rtol=0.0, atol=0.0)

    def test_built_target_head_checkpoint_is_strict_loadable(self):
        torch.manual_seed(22)
        base = _build_model(subgoal_enabled=False)
        candidate = _build_model(subgoal_enabled=False)
        candidate.load_state_dict(base.state_dict(), strict=True)
        with torch.no_grad():
            candidate.action_head.decoder.action_projection.layers[-1].bias.add_(0.4)
        base_payload = {
            "model_config": base.config.to_dict(),
            "model_state_dict": base.state_dict(),
            "suite": "long",
            "global_step": 60_000,
            "metadata": {},
        }
        candidate_payload = {
            "model_config": candidate.config.to_dict(),
            "model_state_dict": candidate.state_dict(),
            "suite": "long",
            "global_step": 400,
            "base_checkpoint_sha256": "base-sha",
            "metadata": {
                "base_checkpoint_sha256": "base-sha",
                "arm": "continued_bc",
                "train_action_head": True,
            },
        }
        output = target_builder.build_checkpoint_payload(
            base_payload,
            candidate_payload,
            base_sha256="base-sha",
            candidate_sha256="candidate-sha",
            base_path="base.pth",
            candidate_path="continued.pth",
            alpha=0.75,
        )
        restored_config = TurboVLAConfig.from_mapping(output["model_config"])
        restored = _build_from_config(restored_config)
        restored.load_state_dict(output["model_state_dict"], strict=True)
        self.assertTrue(restored.config.target_action_head.enabled)
        self.assertEqual(restored.config.target_action_head.materialized_alpha, 0.75)
        for name, base_tensor in base.action_head.state_dict().items():
            expected = base_tensor + 0.75 * (
                candidate.action_head.state_dict()[name] - base_tensor
            )
            torch.testing.assert_close(restored.target_action_head.state_dict()[name], expected)

    def test_old_mean_pilot_config_and_state_dict_remain_strictly_compatible(self):
        torch.manual_seed(0)
        source = _build_model(subgoal_enabled=True)
        legacy_payload = source.config.to_dict()
        legacy_payload["subgoal"].pop("completion_arch")
        legacy_payload["subgoal"].pop("completion_nheads")
        restored_config = TurboVLAConfig.from_mapping(legacy_payload)
        self.assertEqual(restored_config.subgoal.completion_arch, "mean_mlp")
        self.assertEqual(restored_config.subgoal.completion_nheads, 8)
        restored = _build_from_config(restored_config)
        restored.load_state_dict(source.state_dict(), strict=True)
        mean_keys = {
            key for key in source.state_dict() if key.startswith("completion_head.")
        }
        self.assertEqual(
            mean_keys,
            {
                "completion_head.input_norm.weight",
                "completion_head.input_norm.bias",
                "completion_head.hidden.weight",
                "completion_head.hidden.bias",
                "completion_head.output.weight",
                "completion_head.output.bias",
            },
        )

    def test_attention_completion_is_finite_query_dependent_and_trainable(self):
        torch.manual_seed(5)
        model = _build_model(
            subgoal_enabled=True,
            completion_arch="attention",
            completion_nheads=2,
        )
        instructions, _, samples, _ = _inputs()
        condition = model.encode_condition(instructions, samples)
        first = model.predict_completion_from_condition(condition, ["a", "a"])
        second = model.predict_completion_from_condition(condition, ["much longer", "much longer"])

        self.assertEqual(tuple(first.shape), (2,))
        self.assertTrue(torch.isfinite(first).all())
        self.assertFalse(torch.allclose(first, second))
        first.sum().backward()
        gradient = model.completion_head.attention.in_proj_weight.grad
        self.assertIsNotNone(gradient)
        self.assertTrue(torch.isfinite(gradient).all())

    def test_attention_completion_requires_divisible_hidden_dimension(self):
        with self.assertRaisesRegex(ValueError, "completion_nheads"):
            _config(True, completion_arch="attention", completion_nheads=3)

    def test_legacy_config_defaults_disabled_and_adds_no_state_dict_parameters(self):
        config = TurboVLAConfig.from_mapping({"name": "TurboVLA"})
        self.assertFalse(config.subgoal.enabled)

        model = _build_model(subgoal_enabled=False)
        keys = set(model.state_dict())
        self.assertFalse(any(key.startswith("subgoal_film.") for key in keys))
        self.assertFalse(any(key.startswith("completion_head.") for key in keys))
        self.assertFalse(any(key.startswith("action_residual_adapter.") for key in keys))

    def test_action_residual_is_exactly_gated_and_freezes_base_action_path(self):
        torch.manual_seed(13)
        residual_config = ActionResidualConfig(
            enabled=True,
            hidden_dim=8,
            condition_projection_dim=4,
            state_projection_dim=3,
            task_embedding_dim=2,
            timestep_embedding_dim=2,
            max_residual=0.25,
            target_instructions=["full task 0"],
        )
        model = _build_from_config(_config(False, action_residual=residual_config))
        instructions, _, samples, state = _inputs()
        condition = model.encode_condition(instructions, samples)
        base_actions = model.forward_from_condition(condition, state)

        zero_initialized = model(
            instructions,
            samples,
            state,
        )
        torch.testing.assert_close(zero_initialized, base_actions, rtol=0.0, atol=0.0)
        with torch.no_grad():
            model.action_residual_adapter.output.bias.copy_(torch.tensor([0.5, -0.5]))

        routed = model(instructions, samples, state)
        scale_zero = model(instructions, samples, state, action_residual_scale=0.0)
        torch.testing.assert_close(scale_zero, base_actions, rtol=0.0, atol=0.0)
        torch.testing.assert_close(routed[1], base_actions[1], rtol=0.0, atol=0.0)
        self.assertFalse(torch.equal(routed[0], base_actions[0]))
        indices = model.action_residual_task_indices(instructions, device=state.device)
        self.assertEqual(indices.tolist(), [0, -1])

        model.zero_grad(set_to_none=True)
        routed[0].sum().backward()
        self.assertIsNotNone(model.action_residual_adapter.output.weight.grad)
        self.assertTrue(
            all(parameter.grad is None for parameter in model.action_head.parameters())
        )

    def test_disabled_forward_and_cached_condition_preserve_legacy_api(self):
        torch.manual_seed(1)
        model = _build_model(subgoal_enabled=False)
        instructions, active_subgoals, samples, state = _inputs()

        condition = model.encode_condition(instructions, samples)
        cached_actions = model.forward_from_condition(condition, state)
        legacy_actions = model(instructions, samples, state)
        ignored_subgoal_actions = model(instructions, samples, state, active_subgoals)

        self.assertEqual(tuple(legacy_actions.shape), (2, 2, 2))
        torch.testing.assert_close(cached_actions, legacy_actions, rtol=0.0, atol=0.0)
        torch.testing.assert_close(legacy_actions, ignored_subgoal_actions, rtol=0.0, atol=0.0)
        with self.assertRaisesRegex(RuntimeError, "completion prediction is disabled"):
            model.predict_completion_from_condition(condition, active_subgoals)

    def test_zero_initialized_film_preserves_actions_and_supports_bypass(self):
        torch.manual_seed(2)
        model = _build_model(subgoal_enabled=True)
        instructions, active_subgoals, samples, state = _inputs()
        condition = model.encode_condition(instructions, samples)

        baseline = model.forward_from_condition(condition, state)
        conditioned = model.forward_from_condition(condition, state, active_subgoals)
        bypassed = model.forward_from_condition(
            condition,
            state,
            active_subgoals,
            apply_subgoal_conditioning=False,
        )

        torch.testing.assert_close(conditioned, baseline, rtol=0.0, atol=0.0)
        torch.testing.assert_close(bypassed, baseline, rtol=0.0, atol=0.0)
        self.assertEqual(torch.count_nonzero(model.subgoal_film.output.weight).item(), 0)
        self.assertEqual(torch.count_nonzero(model.subgoal_film.output.bias).item(), 0)
        self.assertTrue(any(key.startswith("subgoal_film.") for key in model.state_dict()))
        self.assertTrue(any(key.startswith("completion_head.") for key in model.state_dict()))

    def test_nonzero_film_bypass_exactly_matches_full_instruction_actions(self):
        torch.manual_seed(12)
        model = _build_model(subgoal_enabled=True)
        instructions, active_subgoals, samples, state = _inputs()
        condition = model.encode_condition(instructions, samples)

        with torch.no_grad():
            hidden_dim = model.config.interaction.hidden_dim
            model.subgoal_film.output.bias[hidden_dim:].copy_(
                torch.tensor([0.5, -0.25, 0.75, -1.0])
            )

        full_instruction_actions = model.forward_from_condition(condition, state)
        bypassed_actions, bypassed_logits = model.forward_from_condition_with_completion(
            condition,
            state,
            active_subgoals,
            apply_subgoal_conditioning=False,
        )
        conditioned_actions, conditioned_logits = model.forward_from_condition_with_completion(
            condition,
            state,
            active_subgoals,
            apply_subgoal_conditioning=True,
        )

        torch.testing.assert_close(
            bypassed_actions,
            full_instruction_actions,
            rtol=0.0,
            atol=0.0,
        )
        torch.testing.assert_close(bypassed_logits, conditioned_logits, rtol=0.0, atol=0.0)
        self.assertFalse(torch.equal(conditioned_actions, full_instruction_actions))

    def test_active_subgoal_pooling_ignores_padding(self):
        model = _build_model(subgoal_enabled=True)
        pooled = model._encode_active_subgoals(
            ["abcd"],
            batch_size=1,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        expected = 5.0 + torch.arange(4, dtype=torch.float32) / 10.0
        torch.testing.assert_close(pooled[0], expected)

    def test_completion_from_cached_condition_and_joint_forward_shapes(self):
        torch.manual_seed(3)
        model = _build_model(subgoal_enabled=True)
        instructions, active_subgoals, samples, state = _inputs()
        condition = model.encode_condition(instructions, samples)
        full_calls_before = list(model.text_encoder.calls)

        logits = model.predict_completion_from_condition(condition, active_subgoals)
        actions, joint_logits = model.forward_from_condition_with_completion(
            condition,
            state,
            active_subgoals,
            apply_subgoal_conditioning=False,
        )
        direct_actions, direct_logits = model.forward_with_completion(
            instructions,
            samples,
            state,
            active_subgoals,
            apply_subgoal_conditioning=False,
        )

        self.assertEqual(tuple(actions.shape), (2, 2, 2))
        self.assertEqual(tuple(logits.shape), (2,))
        torch.testing.assert_close(logits, joint_logits)
        torch.testing.assert_close(joint_logits, direct_logits)
        torch.testing.assert_close(actions, direct_actions)
        self.assertEqual(full_calls_before, [instructions])
        self.assertEqual(model.text_encoder.calls[1], active_subgoals)

    def test_action_and_completion_losses_reach_new_parameters(self):
        torch.manual_seed(4)
        model = _build_model(subgoal_enabled=True)
        instructions, active_subgoals, samples, state = _inputs()
        actions, logits = model.forward_with_completion(
            instructions,
            samples,
            state,
            active_subgoals,
        )
        (actions.square().mean() + logits.square().mean()).backward()

        self.assertIsNotNone(model.subgoal_film.output.weight.grad)
        self.assertIsNotNone(model.completion_head.output.weight.grad)
        self.assertTrue(torch.isfinite(model.subgoal_film.output.weight.grad).all())
        self.assertTrue(torch.isfinite(model.completion_head.output.weight.grad).all())

    def test_active_subgoal_batch_must_match_cached_condition(self):
        model = _build_model(subgoal_enabled=True)
        instructions, _, samples, state = _inputs()
        condition = model.encode_condition(instructions, samples)
        with self.assertRaisesRegex(ValueError, "batch size"):
            model.forward_from_condition(condition, state, ["only one"])
        with self.assertRaisesRegex(TypeError, "sequence of strings"):
            model.predict_completion_from_condition(condition, "not-a-list")


if __name__ == "__main__":
    unittest.main()
