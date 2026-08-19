# LIBERO

This directory contains the released LIBERO recipe and public entry points for the root `turbovla` package. The configuration uses two DINOv3 views, an online BERT encoder, 7-D actions, and a chunk size of 12. The task and episode rollout protocol is the VLA-Adapter-derived implementation under `third_party/vla_adapter/`.

## Layout

```text
../../turbovla/             model, RLDS data, training, and policy code
configs/                    released mixed-suite normalization statistics
train.py                    public mixed-suite training entry point
evaluate.py                 public single-checkpoint evaluation entry point
../../scripts/libero/       data, statistics, and evaluation utilities
../../third_party/          VLA-Adapter rollout protocol and license
```

## Environment

The reference environment used PyTorch 2.3.1, torchvision 0.18.1, transformers 4.56, TensorFlow 2.20, and tensorflow-datasets 4.9.3.

```bash
pip install -e ".[libero]"
```

Install LIBERO separately. DINOv3 and GroundingDINO weights are not included.

## Data

```text
data/libero/
|-- libero_10_no_noops/1.0.0/
|-- libero_goal_no_noops/1.0.0/
|-- libero_object_no_noops/1.0.0/
`-- libero_spatial_no_noops/1.0.0/
```

The repository does not redistribute demonstrations. Use `scripts/libero/regenerate_libero_no_noops.py` with the official LIBERO data, then convert the derived trajectories to TFDS/RLDS. Released normalization statistics are in `experiments/libero/configs/libero_all4_stats.json`.

## Training

The released recipe uses full DINOv3 ViT-B unfreezing, global batch 256 on four GPUs, 80k optimizer steps, 10k warmup steps, learning rate `5e-5`, seed 42, FP32 policy parameters, and BF16 autocast for DINOv3.

```bash
torchrun --nproc_per_node=4 experiments/libero/train.py \
  --dataset_dir data/libero/libero_10_no_noops/1.0.0 \
  --dataset_dirs "data/libero/libero_10_no_noops/1.0.0,data/libero/libero_goal_no_noops/1.0.0,data/libero/libero_object_no_noops/1.0.0,data/libero/libero_spatial_no_noops/1.0.0" \
  --stats_path experiments/libero/configs/libero_all4_stats.json \
  --stats_key libero_all4_no_noops \
  --dinov3_path facebook/dinov3-vitb16-pretrain-lvd1689m \
  --bert_path google-bert/bert-base-uncased \
  --allow_hf_download \
  --pretrained_init_ckpt /path/to/groundingdino_swint_ogc.pth \
  --checkpoint_dir outputs/checkpoints
```

## Evaluation

One invocation evaluates one checkpoint on one suite. Checkpoint selection and multi-GPU scheduling are intentionally outside the evaluator.

```bash
python experiments/libero/evaluate.py \
  --ckpt_path pretrained/TurboVLA/checkpoints/libero/libero_object.pth \
  --dinov3_path /path/to/dinov3-vitb \
  --bert_path /path/to/bert-base-uncased \
  --stats_path experiments/libero/configs/libero_all4_stats.json \
  --stats_key libero_all4_no_noops \
  --task_suite_name libero_object \
  --num_trials_per_task 50 \
  --chunk_size 12 \
  --num_open_loop_steps 12 \
  --seed 7 \
  --precision bf16 \
  --result_json_path outputs/evaluation/object.json
```


Use `--dry_run_model_load true` to validate checkpoint compatibility without a simulator rollout. Complete release checkpoints contain BERT, DINOv3, the vision-language interaction module, and the action head in one strict-loadable state dict. `configs/online_text_layout.json` stores tokenizer padding metadata for the 40 standard instructions; it contains no embeddings or cached model outputs.

### Learned sequential-task subgoal tracking

The learned tracker pilot targets LIBERO-Long tasks 0 and 6 at the released
12-action replanning horizon. Run these commands from the repository root.

#### 1. Build the direct-state feature cache

`--raw-hdf5-root` must contain the official `libero_10/` HDF5 directory. The
cache command records the released checkpoint's frozen, full-instruction
condition at native 256px resolution, together with task-specific subgoal
queries, action chunks, and predicate-derived phase labels:

```bash
python scripts/libero/cache_subgoal_features.py \
  --raw-hdf5-root /path/to/LIBERO-datasets \
  --libero-root /path/to/LIBERO \
  --checkpoint pretrained/TurboVLA/checkpoints/libero/long.pth \
  --dinov3-path pretrained/dinov3-vitb16 \
  --bert-path pretrained/bert-base-uncased \
  --task-ids 0,6 \
  --episode-ids 0:49 \
  --state-source direct \
  --chunk-size 12 \
  --image-size 256 \
  --precision bf16 \
  --output outputs/subgoal_cache/long_tasks0_6_replan12_direct.hdf5
```

Direct-state rows are **snapshot-aligned**: each observation is rendered after
independently restoring the official raw state associated with its source
action index, and its action target comes from that same source trajectory.
This avoids accumulated replay drift and preserves observation/action indexing.
It is not a continuous demonstration or policy rollout distribution: no
intervening 12-step trajectory is reconstructed between cached snapshots, so
offline cache metrics do not establish closed-loop success. The sibling JSON
summary records hashes, state provenance, and predicate-order audits.
`--state-source sequential` remains a diagnostic comparison only, and the
trainer intentionally rejects a non-direct cache.

#### 2. Train the attention tracker and matched continued-BC control

The attention completion head uses the active subgoal phrase as a query over
the complete cached condition. The learned arm also enables subgoal FiLM on the
action path; `continued_bc` bypasses that conditioning while retaining the same
cache, split, completion objective, and action-head training contract.

```bash
python experiments/libero/train_subgoal.py \
  --cache outputs/subgoal_cache/long_tasks0_6_replan12_direct.hdf5 \
  --base-checkpoint pretrained/TurboVLA/checkpoints/libero/long.pth \
  --dinov3-path pretrained/dinov3-vitb16 \
  --bert-path pretrained/bert-base-uncased \
  --arm learned_tracker \
  --completion-arch attention \
  --completion-nheads 8 \
  --train-action-head \
  --batch-size 8 \
  --grad-accum-steps 4 \
  --max-steps 600 \
  --warmup-steps 30 \
  --val-every 25 \
  --precision bf16_amp \
  --seed 42 \
  --run-name learned_tracker_attention \
  --output-dir outputs/subgoal_training

python experiments/libero/train_subgoal.py \
  --cache outputs/subgoal_cache/long_tasks0_6_replan12_direct.hdf5 \
  --base-checkpoint pretrained/TurboVLA/checkpoints/libero/long.pth \
  --dinov3-path pretrained/dinov3-vitb16 \
  --bert-path pretrained/bert-base-uncased \
  --arm continued_bc \
  --completion-arch attention \
  --completion-nheads 8 \
  --train-action-head \
  --batch-size 8 \
  --grad-accum-steps 4 \
  --max-steps 600 \
  --warmup-steps 30 \
  --val-every 25 \
  --precision bf16_amp \
  --seed 42 \
  --run-name continued_bc_attention \
  --output-dir outputs/subgoal_training
```

Each run writes a best delta, a merged evaluation checkpoint, and a training
JSON. For each learned-phase rollout, use
`best_validation.first_subgoal_threshold.threshold` from the corresponding
training JSON as its deployment threshold. The report also contains action L1,
first-query AUROC/AUPRC, and per-episode early/missed/delayed switch telemetry.

#### 3. Run matched learned or oracle phase evaluation

The following example evaluates the learned tracker. Replace `0.70` with the
selected validation threshold from the learned training JSON:

```bash
python experiments/libero/evaluate.py \
  --ckpt_path outputs/subgoal_training/learned_tracker_attention_best_merged.pth \
  --libero_root /path/to/LIBERO \
  --dinov3_path pretrained/dinov3-vitb16 \
  --bert_path pretrained/bert-base-uncased \
  --stats_path experiments/libero/configs/libero_all4_stats.json \
  --stats_key libero_all4_no_noops \
  --task_suite_name libero_10 \
  --task_ids 0,6 \
  --episode_ids 0:49 \
  --chunk_size 12 \
  --num_open_loop_steps 12 \
  --phase_source learned \
  --completion_threshold 0.70 \
  --completion_confirmations 1 \
  --seed 7 \
  --precision bf16 \
  --save_video true \
  --video_out_path outputs/evaluation/visualizations_subgoal \
  --log_path outputs/evaluation/long_tasks0_6_learned.log \
  --result_json_path outputs/evaluation/long_tasks0_6_learned.json
```

Phase-source semantics are:

- `none` is the default released behavior and repeatedly conditions actions on
  the complete task instruction without subgoal phase control.
- `learned` always retains the complete task instruction and passes the active
  subgoal separately. While the first subgoal is active, each horizon-12 replan
  jointly predicts an action chunk and completion probability. Threshold
  confirmations must be consecutive; once confirmed, the external phase latch
  cannot revert, and the same boundary's action chunk is recomputed with phase
  2. Simulator predicates are recorded as privileged read-only audit telemetry
  and never affect learned phase or action decisions.
- `oracle` uses the exact simulator predicate only to choose and latch the phase
  at a replan boundary. Actions still receive the complete instruction and
  active subgoal separately. This is a **diagnostic-only oracle**, not a
  deployable policy or valid benchmark protocol.

Learned and oracle phase sources are restricted to the exact supported task-0
and task-6 descriptions, require `--chunk_size 12 --num_open_loop_steps 12`,
and cannot be combined with the legacy oracle `--instruction_mode` options.
For a matched continued-BC control, use
`continued_bc_attention_best_merged.pth` with `--phase_source learned`. For the
oracle diagnostic, use the learned merged checkpoint with `--phase_source
oracle`; its completion threshold is not used for switching.

`--episode_ids` accepts comma-separated IDs and inclusive ranges, such as
`1,4,7:10`. Duplicates are removed while preserving first occurrence order,
and IDs are validated against each task's available initial states. An explicit
selection takes precedence over `--num_trials_per_task`; the original episode
ID is retained in JSON telemetry and video filenames. When the option is unset,
evaluation keeps the existing first-N behavior. Use the identical episode
selection for baseline, continued-BC, learned, and oracle runs before making
paired comparisons.

#### 4. Visualize offline and online results

This command works before new rollout JSONs exist and writes both PNG and SVG:

```bash
python scripts/libero/visualize_subgoal_tracker.py \
  --learned-training-json outputs/subgoal_training/learned_tracker_attention_training.json \
  --control-training-json outputs/subgoal_training/continued_bc_attention_training.json \
  --baseline-log outputs/evaluation/long_50trials_mj332.log \
  --output outputs/evaluation/long_subgoal_tracker_summary.png
```

After matched online runs finish, add their JSONs. A JSON containing both tasks
can be supplied directly; per-task results use repeatable `TASK_ID=PATH`
bindings:

```bash
python scripts/libero/visualize_subgoal_tracker.py \
  --learned-training-json outputs/subgoal_training/learned_tracker_attention_training.json \
  --control-training-json outputs/subgoal_training/continued_bc_attention_training.json \
  --baseline-log outputs/evaluation/long_50trials_mj332.log \
  --control-rollout-json 0=outputs/evaluation/task0_continued_bc.json \
  --control-rollout-json 6=outputs/evaluation/task6_continued_bc.json \
  --learned-rollout-json 0=outputs/evaluation/task0_learned.json \
  --learned-rollout-json 6=outputs/evaluation/task6_learned.json \
  --oracle-rollout-json 0=outputs/evaluation/task0_oracle_diagnostic.json \
  --oracle-rollout-json 6=outputs/evaluation/task6_oracle_diagnostic.json \
  --output outputs/evaluation/long_subgoal_tracker_summary.png
```

The figure shows offline action and completion curves, selected-threshold
episode timing, matched online success, and exact episode-level fixes and
regressions. Its footer explicitly distinguishes snapshot-aligned direct-state
cache evidence from closed-loop rollouts and labels oracle results diagnostic.

### Sequential-task subgoal diagnostics

The evaluator includes oracle-only instruction modes for diagnosing persistent
subgoal tracking in LIBERO-Long tasks 0 and 6:

```bash
# Use single-object prompts for both phases.
--task_suite_name libero_10 --task_ids 0 \
--instruction_mode oracle_task0_subgoals

# Preserve the compound instruction until soup is placed, then use tomato-only.
--task_suite_name libero_10 --task_ids 0 \
--instruction_mode oracle_task0_after_soup

# Preserve task 6's compound instruction until the mug is on the plate, then
# persistently request the pudding placement.
--task_suite_name libero_10 --task_ids 6 \
--instruction_mode oracle_task6_after_mug
```

The modes latch first-subgoal completion and switch only at action-chunk
replanning boundaries. They record per-episode predicate and replan telemetry,
plus the resolved oracle mode specification, in the result JSON. They use
simulator ground-truth predicates and therefore are diagnostic ablations, not
valid benchmark protocols.

The task-6 second-phase instruction is absent from the checkpoint's 40 standard
training instructions. Task-6 results therefore also measure prompt transfer;
a null or negative result cannot by itself reject persistent subgoal guidance.

The rollout protocol is derived from [VLA-Adapter](https://github.com/OpenHelix-Team/VLA-Adapter/commit/23fa0c9c159e2aa04341cdd3e924f44061311060). See `third_party/licenses/VLA-Adapter.txt` for the retained license and attribution.
