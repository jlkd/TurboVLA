import unittest

import torch

from scripts.libero import build_target_action_head_checkpoint as builder
from turbovla.models.configuration import TargetActionHeadConfig, TurboVLAConfig


def _states():
    base = {
        "backbone.weight": torch.tensor([9.0]),
        "action_head.weight": torch.tensor([[1.0, 3.0]], dtype=torch.float32),
        "action_head.bias": torch.tensor([2.0], dtype=torch.float32),
    }
    candidate = {
        "backbone.weight": base["backbone.weight"].clone(),
        "action_head.weight": torch.tensor([[5.0, 7.0]], dtype=torch.float32),
        "action_head.bias": torch.tensor([6.0], dtype=torch.float32),
        "subgoal_film.weight": torch.tensor([1.0]),
        "completion_head.weight": torch.tensor([2.0]),
    }
    return base, candidate


def _payloads():
    base_state, candidate_state = _states()
    config = TurboVLAConfig().to_dict()
    base = {
        "model_config": config,
        "model_state_dict": base_state,
        "suite": "long",
        "global_step": 60_000,
        "metadata": {},
    }
    candidate = {
        "model_config": config,
        "model_state_dict": candidate_state,
        "suite": "long",
        "global_step": 425,
        "base_checkpoint_sha256": "base-sha",
        "metadata": {
            "base_checkpoint_sha256": "base-sha",
            "arm": "continued_bc",
            "train_action_head": True,
        },
    }
    return base, candidate


class TargetActionHeadBuilderTest(unittest.TestCase):
    def test_cli_defaults_to_predeclared_alpha(self):
        args = builder.parse_args([])
        self.assertEqual(args.alpha, 0.75)
        self.assertIn("continued_bc_attention_best_merged.pth", args.continued_bc_checkpoint)

    def test_interpolation_endpoints_and_midpoint_are_exact(self):
        base, candidate = _states()
        base_action = builder.action_head_tensors(base)
        candidate_action = builder.action_head_tensors(candidate)
        at_base = builder.interpolate_action_head(base_action, candidate_action, 0.0)
        at_mid = builder.interpolate_action_head(base_action, candidate_action, 0.75)
        at_candidate = builder.interpolate_action_head(base_action, candidate_action, 1.0)
        torch.testing.assert_close(
            at_base["target_action_head.weight"],
            base["action_head.weight"],
            rtol=0.0,
            atol=0.0,
        )
        expected = base["action_head.weight"] + 0.75 * (
            candidate["action_head.weight"] - base["action_head.weight"]
        )
        torch.testing.assert_close(
            at_mid["target_action_head.weight"], expected, rtol=0.0, atol=0.0
        )
        torch.testing.assert_close(
            at_candidate["target_action_head.weight"],
            candidate["action_head.weight"],
            rtol=0.0,
            atol=0.0,
        )

    def test_interpolation_rejects_missing_mismatched_and_nonfinite_tensors(self):
        base, candidate = _states()
        base_action = builder.action_head_tensors(base)
        candidate_action = builder.action_head_tensors(candidate)
        with self.assertRaisesRegex(ValueError, "key sets"):
            builder.interpolate_action_head(base_action, {"weight": candidate_action["weight"]}, 0.5)
        bad_dtype = dict(candidate_action)
        bad_dtype["bias"] = bad_dtype["bias"].to(torch.float16)
        with self.assertRaisesRegex(ValueError, "dtype"):
            builder.interpolate_action_head(base_action, bad_dtype, 0.5)
        nonfinite = dict(candidate_action)
        nonfinite["bias"] = torch.tensor([float("nan")])
        with self.assertRaisesRegex(ValueError, "non-finite"):
            builder.interpolate_action_head(base_action, nonfinite, 0.5)

    def test_payload_keeps_base_and_materializes_only_routed_head(self):
        base, candidate = _payloads()
        output = builder.build_checkpoint_payload(
            base,
            candidate,
            base_sha256="base-sha",
            candidate_sha256="candidate-sha",
            base_path="base.pth",
            candidate_path="candidate.pth",
            alpha=0.75,
        )
        state = output["model_state_dict"]
        torch.testing.assert_close(
            state["backbone.weight"], base["model_state_dict"]["backbone.weight"]
        )
        self.assertIn("target_action_head.weight", state)
        config = TurboVLAConfig.from_mapping(output["model_config"])
        self.assertTrue(config.target_action_head.enabled)
        self.assertEqual(config.target_action_head.materialized_alpha, 0.75)
        self.assertEqual(
            tuple(config.target_action_head.target_instructions),
            builder.TARGET_INSTRUCTIONS,
        )
        self.assertEqual(output["base_checkpoint_sha256"], "base-sha")
        self.assertEqual(output["continued_bc_checkpoint_sha256"], "candidate-sha")

    def test_payload_rejects_wrong_provenance_and_non_action_changes(self):
        base, candidate = _payloads()
        candidate["metadata"]["base_checkpoint_sha256"] = "conflict"
        with self.assertRaisesRegex(ValueError, "SHA256"):
            builder.build_checkpoint_payload(
                base,
                candidate,
                base_sha256="base-sha",
                candidate_sha256="candidate-sha",
                base_path="base.pth",
                candidate_path="candidate.pth",
                alpha=0.75,
            )

        base, candidate = _payloads()
        candidate["model_state_dict"]["backbone.weight"] = torch.tensor([8.0])
        with self.assertRaisesRegex(ValueError, "non-action"):
            builder.build_checkpoint_payload(
                base,
                candidate,
                base_sha256="base-sha",
                candidate_sha256="candidate-sha",
                base_path="base.pth",
                candidate_path="candidate.pth",
                alpha=0.75,
            )

        base, candidate = _payloads()
        candidate["model_state_dict"]["unexpected.weight"] = torch.tensor([1.0])
        with self.assertRaisesRegex(ValueError, "unexpected extra"):
            builder.build_checkpoint_payload(
                base,
                candidate,
                base_sha256="base-sha",
                candidate_sha256="candidate-sha",
                base_path="base.pth",
                candidate_path="candidate.pth",
                alpha=0.75,
            )

    def test_config_rejects_ambiguous_or_empty_routes(self):
        with self.assertRaisesRegex(ValueError, "duplicates"):
            TurboVLAConfig(
                target_action_head=TargetActionHeadConfig(
                    enabled=True,
                    target_instructions=["same", "same"],
                )
            )
        with self.assertRaisesRegex(ValueError, "empty"):
            TurboVLAConfig(
                target_action_head=TargetActionHeadConfig(
                    enabled=True,
                    target_instructions=[""],
                )
            )


if __name__ == "__main__":
    unittest.main()
