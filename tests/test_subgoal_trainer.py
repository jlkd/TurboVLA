import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np
import torch
from torch import nn

from experiments.libero import train_subgoal as trainer


def _write_cache(path: Path, *, split=(0, 0, 1, 1), sha="abc123") -> None:
    count = len(split)
    with h5py.File(path, "w") as handle:
        handle.attrs["checkpoint_sha256"] = sha
        handle.attrs["action_horizon"] = 12
        handle.attrs["state_source"] = "direct"
        samples = handle.create_group("samples")
        samples.create_dataset("condition", data=np.zeros((count, 533, 256), dtype=np.float16))
        samples.create_dataset("state", data=np.zeros((count, 8), dtype=np.float32))
        samples.create_dataset("actions", data=np.zeros((count, 12, 7), dtype=np.float32))
        samples.create_dataset("action_mask", data=np.ones((count, 12), dtype=np.float32))
        predicates = np.asarray(((0, 0), (1, 1), (0, 0), (1, 1))[:count], dtype=np.uint8)
        samples.create_dataset("predicate_current", data=predicates)
        samples.create_dataset("phase_latched", data=np.asarray((0, 1, 0, 1)[:count], dtype=np.uint8))
        samples.create_dataset("action_label_valid", data=np.ones(count, dtype=np.uint8))
        samples.create_dataset("task_id", data=np.asarray((0, 0, 6, 6)[:count], dtype=np.int16))
        samples.create_dataset("demo_id", data=np.asarray((0, 0, 40, 40)[:count], dtype=np.int16))
        samples.create_dataset("kept_step_index", data=np.arange(count, dtype=np.int32) * 12)
        samples.create_dataset("split", data=np.asarray(split, dtype=np.uint8))


class _CheckpointModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = nn.Linear(2, 2)
        self.subgoal_film = nn.Linear(2, 2)
        self.completion_head = nn.Linear(2, 1)


class _FakePilotModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.action_value = nn.Parameter(torch.tensor(1.0))
        self.completion_value = nn.Parameter(torch.tensor(0.0))
        self.action_head = nn.Linear(1, 1)
        self.subgoal_film = nn.Linear(1, 1)
        self.completion_head = nn.Linear(1, 1)
        self.text_encoder = nn.Sequential(nn.Linear(1, 1), nn.Dropout(0.5))
        self.last_action_queries = None
        self.last_apply = None
        self.last_completion_queries = None
        self.last_completion_batch = None

    def forward_from_condition(
        self,
        condition,
        state,
        active_subgoals,
        *,
        apply_subgoal_conditioning=True,
    ):
        self.last_action_queries = list(active_subgoals)
        self.last_apply = apply_subgoal_conditioning
        batch = condition.shape[0]
        return self.action_value.expand(batch, 12, 7)

    def predict_completion_from_condition(self, condition, active_subgoals):
        self.last_completion_queries = list(active_subgoals)
        self.last_completion_batch = tuple(condition.shape)
        return self.completion_value.expand(condition.shape[0])


def _batch():
    return {
        "condition": torch.zeros(2, 533, 256),
        "state": torch.zeros(2, 8),
        "actions": torch.zeros(2, 12, 7),
        "action_mask": torch.ones(2, 12),
        "predicate_current": torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
        "phase_latched": torch.tensor([False, True]),
        "action_label_valid": torch.tensor([1.0, 0.0]),
        "task_id": torch.tensor([0, 6]),
        "demo_id": torch.tensor([0, 40]),
        "kept_step_index": torch.tensor([0, 12]),
    }


class SubgoalTrainerTest(unittest.TestCase):
    def test_cache_schema_and_lazy_dataset_use_episode_fixed_splits(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cache.h5"
            _write_cache(path)
            split = trainer.inspect_cache(path, base_sha256="abc123")
            self.assertEqual(split.train_indices.tolist(), [0, 1])
            self.assertEqual(split.val_indices.tolist(), [2, 3])
            self.assertEqual((split.train_episodes, split.val_episodes), (1, 1))
            dataset = trainer.CachedConditionDataset(path, split.val_indices)
            item = dataset[0]
            self.assertEqual(tuple(item["condition"].shape), (533, 256))
            self.assertEqual(int(item["task_id"]), 6)
            dataset.close()

            pos_weight = trainer.train_completion_pos_weight(path, split.train_indices)
            torch.testing.assert_close(pos_weight, torch.ones(2))

            with self.assertRaisesRegex(ValueError, "SHA256"):
                trainer.inspect_cache(path, base_sha256="wrong")

    def test_cache_rejects_an_episode_crossing_splits(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cache.h5"
            _write_cache(path, split=(0, 1, 1, 1))
            with self.assertRaisesRegex(ValueError, "both train and validation"):
                trainer.inspect_cache(path)

    def test_cache_rejects_non_direct_state_source(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cache.h5"
            _write_cache(path)
            with h5py.File(path, "r+") as handle:
                handle.attrs["state_source"] = "sequential"
            with self.assertRaisesRegex(ValueError, "state_source"):
                trainer.inspect_cache(path)

    def test_old_checkpoint_load_allows_only_new_module_keys(self):
        model = _CheckpointModel()
        full = model.state_dict()
        old = {key: value for key, value in full.items() if key.startswith("base.")}
        missing = trainer.audited_old_to_new_load(model, old)
        self.assertTrue(missing)
        self.assertTrue(all(key.startswith(trainer.NEW_PARAMETER_PREFIXES) for key in missing))

        incomplete = {"base.weight": full["base.weight"]}
        with self.assertRaisesRegex(RuntimeError, "base.bias"):
            trainer.audited_old_to_new_load(model, incomplete)

        partial_new = {**old, "subgoal_film.weight": full["subgoal_film.weight"]}
        with self.assertRaisesRegex(RuntimeError, "expected_missing"):
            trainer.audited_old_to_new_load(model, partial_new)

    def test_learned_tracker_uses_phase_queries_both_completion_queries_and_valid_action_mask(self):
        model = _FakePilotModel()
        output = trainer.compute_losses(
            model,
            _batch(),
            arm="learned_tracker",
            train_action_head=True,
            completion_weight=1.0,
        )
        task0 = trainer.get_subgoal_task_spec(0)
        task6 = trainer.get_subgoal_task_spec(6)
        self.assertEqual(model.last_action_queries, [task0.active_instructions[0], task6.active_instructions[1]])
        self.assertEqual(
            model.last_completion_queries,
            [*task0.active_instructions, *task6.active_instructions],
        )
        self.assertEqual(model.last_completion_batch, (4, 533, 256))
        self.assertTrue(model.last_apply)
        self.assertAlmostEqual(float(output["action_loss"]), 1.0, places=6)
        self.assertAlmostEqual(float(output["completion_loss"]), np.log(2.0), places=6)
        output["loss"].backward()
        self.assertIsNotNone(model.action_value.grad)
        self.assertIsNotNone(model.completion_value.grad)

    def test_continued_bc_bypasses_film_and_completion_only_skips_action_decoder(self):
        model = _FakePilotModel()
        trainer.compute_losses(
            model,
            _batch(),
            arm="continued_bc",
            train_action_head=True,
            completion_weight=1.0,
        )
        self.assertFalse(model.last_apply)

        model.last_action_queries = None
        output = trainer.compute_losses(
            model,
            _batch(),
            arm="learned_tracker",
            train_action_head=False,
            completion_weight=1.0,
        )
        self.assertIsNone(model.last_action_queries)
        self.assertEqual(float(output["action_loss"]), 0.0)

    def test_binary_ranking_metrics_are_exact_for_perfect_scores_and_ties(self):
        perfect = trainer.binary_auroc_auprc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
        self.assertAlmostEqual(perfect["auroc"], 1.0)
        self.assertAlmostEqual(perfect["auprc"], 1.0)
        tied = trainer.binary_auroc_auprc([0, 1], [0.5, 0.5])
        self.assertAlmostEqual(tied["auroc"], 0.5)
        self.assertAlmostEqual(tied["auprc"], 0.5)

    def test_validation_threshold_reports_episode_timing(self):
        scores = [0.1, 0.8, 0.9, 0.2, 0.7, 0.8]
        phases = [0, 1, 1, 0, 1, 1]
        tasks = [0, 0, 0, 6, 6, 6]
        demos = [40, 40, 40, 40, 40, 40]
        steps = [0, 12, 24, 0, 12, 24]
        selected = trainer.select_validation_threshold(scores, phases, tasks, demos, steps)
        self.assertEqual(selected["early"], 0)
        self.assertEqual(selected["misses"], 0)
        self.assertEqual(selected["delayed"], 0)
        self.assertAlmostEqual(selected["threshold"], 0.7)
        self.assertTrue(selected["early_gate_feasible"])

    def test_validation_threshold_enforces_zero_early_gate_before_misses(self):
        scores = []
        phases = []
        tasks = []
        demos = []
        steps = []
        for demo in range(20):
            if demo == 0:
                before, after = 0.8, 0.9
            elif demo < 3:
                before, after = 0.1, 0.7
            else:
                before, after = 0.1, 0.9
            scores.extend([before, after])
            phases.extend([0, 1])
            tasks.extend([0, 0])
            demos.extend([demo, demo])
            steps.extend([0, 12])

        selected = trainer.select_validation_threshold(scores, phases, tasks, demos, steps)
        self.assertTrue(selected["early_gate_feasible"])
        self.assertEqual(selected["early"], 0)
        self.assertEqual(selected["misses"], 2)
        self.assertAlmostEqual(selected["threshold"], 0.9)

    def test_scheduler_and_one_step_cli_smoke_contract(self):
        self.assertAlmostEqual(trainer.cosine_warmup_multiplier(0, 0, 4, 0.1), 1.0)
        self.assertAlmostEqual(trainer.cosine_warmup_multiplier(3, 0, 4, 0.1), 0.1)
        args = trainer.parse_args(["--max-steps", "1"])
        self.assertEqual(args.max_steps, 1)
        self.assertEqual(args.warmup_steps, 0)
        self.assertEqual((args.batch_size, args.grad_accum_steps), (8, 4))
        self.assertEqual(args.seed, 42)
        self.assertAlmostEqual(args.completion_weight, 0.1)

    def test_attention_cli_is_written_to_enabled_model_config(self):
        args = trainer.parse_args(
            [
                "--max-steps",
                "1",
                "--completion-arch",
                "attention",
                "--completion-nheads",
                "4",
            ]
        )
        _, saved_config = trainer.enabled_model_config(args, {"name": "TurboVLA"})
        self.assertEqual(saved_config["subgoal"]["completion_arch"], "attention")
        self.assertEqual(saved_config["subgoal"]["completion_nheads"], 4)

    def test_trainable_and_optimizer_policies_keep_text_eval_and_biases_no_decay(self):
        model = _FakePilotModel()
        names = trainer.configure_trainable(model, train_action_head=True)
        self.assertTrue(all(not name.startswith("text_encoder.") for name in names))
        trainer.set_cached_train_mode(model)
        self.assertTrue(model.action_head.training)
        self.assertFalse(model.text_encoder.training)
        optimizer = trainer.make_optimizer(
            model,
            action_lr=1e-5,
            subgoal_lr=1e-4,
            weight_decay=0.01,
        )
        groups = {group["name"]: group for group in optimizer.param_groups}
        self.assertEqual(groups["action_decay"]["weight_decay"], 0.01)
        self.assertEqual(groups["action_no_decay"]["weight_decay"], 0.0)
        self.assertEqual(groups["subgoal_no_decay"]["weight_decay"], 0.0)


if __name__ == "__main__":
    unittest.main()
