# Reproducing the routed TurboVLA 477/500 result

This document is the handoff for reproducing the best observed TurboVLA
LIBERO-Long result in this workspace.

The result is the **routed alpha=1 continued-BC action head** evaluated with an
open-loop horizon and action-chunk size of 12:

| Split | Tasks | Successes |
|---|---|---:|
| Target | 0 and 6 | 88/100 |
| Retention | 1, 2, 3, 4, 5, 7, 8, 9 | 389/400 |
| Measured split total | all 10 tasks | **477/500 (95.4%)** |

The released horizon-12 baseline is 469/500, so the observed change is +8/500.
This is the best observed result, but it did **not** pass the preregistered
strict gate: target regressions were 3 rather than at most 2, and one off-scope
episode differed from the released route in the primary run.

## Prompt for the next chat

Give the next agent this instruction:

> Work in `/home/jykd/TurboVLA`. Read
> `experiments/libero/REPRODUCE_ROUTED_477.md` completely before acting. Do not
> overwrite any canonical checkpoint, JSON, log, or report. First perform the
> artifact and source-hash checks. Then use a new `_repro` output directory to
> rebuild or rerun only the stage I request. Preserve horizon 12, seed 7,
> BF16, ordinary task instructions, and `phase_source=none`. Report archived
> verification separately from new simulator outcomes.

## What the method is

The winning candidate does **not** use instruction decomposition, an attention
completion detector, a phase threshold, or an oracle predicate at inference.

It contains two action heads:

1. The unchanged released TurboVLA action head handles every ordinary task.
2. A second action head, copied from the task-0/task-6 continued-BC model,
   handles exactly these two canonical instruction strings:

   - `put both the alphabet soup and the tomato sauce in the basket`
   - `put the white mug on the plate and put the chocolate pudding to the right of the plate`

Routing is exact Python string membership. Case changes, whitespace changes,
or paraphrases intentionally fall back to the released head. At alpha=1, all
70 target-head tensors equal the continued-BC action-head tensors. The 672
released tensors remain unchanged.

## Three meanings of “reproduce”

Keep these claims separate.

1. **Verify the published artifacts.** Matching the hashes below guarantees
   that the archived checkpoint and 477/500 analysis are identical.
2. **Rerun the evaluation protocol.** This tests the same model under the same
   settings, but CUDA/MuJoCo execution is not certified bitwise deterministic.
   Task 3 episode 32 failed once in the primary routed split, while five later
   routed repeats and five released-base repeats all succeeded in 208 steps.
   Therefore a faithful rerun can plausibly score 477 or 478.
3. **Rebuild from demonstrations.** Cache generation and continued-BC training
   are included below. GPU training can introduce small numerical differences;
   use the archived continued-BC checkpoint when exact artifact identity is the
   goal.

## Workspace and environment

Run every command from:

```bash
cd /home/jykd/TurboVLA
```

Audited environment:

- TurboVLA Git HEAD: `c7c2ba9f94ef3a734c5033be96ef3f3f5a5f3c18`
- LIBERO Git HEAD: `8f1084e3132a39270c3a13ebe37270a43ece2a01`
- Python: 3.10.20
- PyTorch: 2.7.1+cu128
- Transformers under `PYTHONNOUSERSITE=1`: 4.56.0
- timm: 1.0.28
- NumPy: 2.2.6
- h5py: 3.16.0
- MuJoCo: 3.3.2
- robosuite: 1.4.1
- Original GPU: NVIDIA RTX 5080, 16 GB

Important: Git HEAD alone is insufficient. The routing, evaluation, cache, and
training changes are currently modified or untracked in this workspace. Check
the critical source hashes before rebuilding or evaluating.

## 1. Verify source and artifact identity

### Critical source hashes

```bash
sha256sum \
  scripts/libero/cache_subgoal_features.py \
  experiments/libero/train_subgoal.py \
  scripts/libero/build_target_action_head_checkpoint.py \
  scripts/libero/visualize_routed_action_head.py \
  experiments/libero/evaluate.py \
  third_party/vla_adapter/vla_adapter/rollout.py \
  turbovla/models/action_head.py \
  turbovla/models/configuration.py \
  turbovla/models/turbovla.py \
  turbovla/evaluation/policy.py \
  turbovla/evaluation/suite_policy.py \
  experiments/libero/configs/libero_all4_stats.json
```

Expected output, in the same order:

```text
7507286af197b54808c1ef4eceefab39eca83a73646d2a5161e3557b8bce4b59  scripts/libero/cache_subgoal_features.py
4619108e8760cb4075742b0ec103c50df371487518036cc80f11ff5fd1e1e1c1  experiments/libero/train_subgoal.py
237e27659e76bed0f3e45a62ce0314bd800d28adb0fe4116293a37e4a948d462  scripts/libero/build_target_action_head_checkpoint.py
9d863602928e90f405b5c3d2d0cba2205f6ea66c56e18c5dac1723af795f005f  scripts/libero/visualize_routed_action_head.py
0fb15edd6f694d99cd48d4eaed9b0e8a3db0fe5300fc68af256bf35032ffb042  experiments/libero/evaluate.py
1408bff0c56dc68cceb01a5339e41e43fd0431b777fa9d9594fcd13ae385fddd  third_party/vla_adapter/vla_adapter/rollout.py
027954576050faf69883de16b3ff5c3f373c69509f73af71d5e3528232bcc835  turbovla/models/action_head.py
4bba26908e5939a076b6b01608a68548882e25ae1611c89225d1db0a733e95b5  turbovla/models/configuration.py
46e942cb40836c89c0d4de6e7673feebb95fa98ce6ffca4b8630e25ec7c863e6  turbovla/models/turbovla.py
37ff8cf18eabc7f56b82d5172739ede152d67a31a4ce5457658e90a809d70d10  turbovla/evaluation/policy.py
c91ba677db67b8cb4f2dd8f1106fec76d3d748f978847c4b90c00e4693ac7fe7  turbovla/evaluation/suite_policy.py
b6a26530cceee6748481995067bfa5570a48a4d22990730dc187fbfa1cc24827  experiments/libero/configs/libero_all4_stats.json
```

If any critical source hash differs, inspect the diff before running. Do not
silently claim that a changed workspace reproduced the archived protocol.

### Checkpoint, cache, and result hashes

```bash
sha256sum \
  pretrained/TurboVLA/checkpoints/libero/long.pth \
  outputs/subgoal_cache/long_tasks0_6_replan12_direct.hdf5 \
  outputs/subgoal_cache/long_tasks0_6_replan12_direct.json \
  outputs/subgoal_training/attention_seed42/continued_bc_attention_best_merged.pth \
  outputs/subgoal_training/attention_seed42/continued_bc_attention_training.json \
  outputs/routed_action_head/long_tasks0_6_continued_bc_alpha100.pth \
  outputs/evaluation/routed_action_head_alpha100/full_tasks0_6_50.json \
  outputs/evaluation/routed_action_head_alpha100/full_offscope_8tasks_50.json \
  outputs/evaluation/routed_action_head_comparison/routed_action_head_summary.report.json
```

Expected output:

```text
96123b539df63573860b853d37964f41ae47f1b9cdddd2431fb9095eea4945f3  pretrained/TurboVLA/checkpoints/libero/long.pth
464419a860d89dbc4dfa3993ce42a1305b0b65041b17cca4c958ee2500bd1e80  outputs/subgoal_cache/long_tasks0_6_replan12_direct.hdf5
938c0376bd6e11410d71ffda52e6fcf008b49f71d7bef6501aabeb8a2981d418  outputs/subgoal_cache/long_tasks0_6_replan12_direct.json
cc86c03440054bdd081ad854a7d06e08ec3b47d7714d377a3c0d18c5d3f6ef13  outputs/subgoal_training/attention_seed42/continued_bc_attention_best_merged.pth
5badd2545faf4b135c0e94cf446d44454592af72d428a332a324c0f9d813e757  outputs/subgoal_training/attention_seed42/continued_bc_attention_training.json
b41c750b3826c36103393320c16b771d2a2e182b14061694beff8ca6e41a99bb  outputs/routed_action_head/long_tasks0_6_continued_bc_alpha100.pth
94a4ac0e1f37acbb9458159aa64133af186325324a067ab18ac6fa4e2cb72f01  outputs/evaluation/routed_action_head_alpha100/full_tasks0_6_50.json
8cc81d6640a2b5513c6148b4235e9fa8d8590a14b0f2ff04ec3b85eaa67c56c8  outputs/evaluation/routed_action_head_alpha100/full_offscope_8tasks_50.json
fc861ac71f229946c8f3ce847080a336565051610a7277166749a479374dbaf1  outputs/evaluation/routed_action_head_comparison/routed_action_head_summary.report.json
```

These hashes are the fastest and strongest reproduction of the published
result. Preserve these files; never use `--overwrite` on them during a rerun.

## 2. Verify the archived result semantically

```bash
env PYTHONNOUSERSITE=1 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
/home/jykd/miniconda3/envs/turbovla-libero/bin/python - <<'PY'
import json
import torch

checkpoint_path = "outputs/routed_action_head/long_tasks0_6_continued_bc_alpha100.pth"
target_path = "outputs/evaluation/routed_action_head_alpha100/full_tasks0_6_50.json"
retention_path = "outputs/evaluation/routed_action_head_alpha100/full_offscope_8tasks_50.json"

payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
state = payload["model_state_dict"]
target_config = payload["model_config"]["target_action_head"]
assert len(state) == 742
assert sum(k.startswith("action_head.") for k in state) == 70
assert sum(k.startswith("target_action_head.") for k in state) == 70
assert target_config["enabled"] is True
assert target_config["materialized_alpha"] == 1.0
assert target_config["target_instructions"] == [
    "put both the alphabet soup and the tomato sauce in the basket",
    "put the white mug on the plate and put the chocolate pudding to the right of the plate",
]

target = json.load(open(target_path))
retention = json.load(open(retention_path))
assert target["requested_task_ids"] == [0, 6]
assert retention["requested_task_ids"] == [1, 2, 3, 4, 5, 7, 8, 9]
assert target["num_open_loop_steps"] == retention["num_open_loop_steps"] == 12
assert target["seed"] == retention["seed"] == 7
assert target["precision"] == retention["precision"] == "bf16"
assert target["instruction_mode"] == retention["instruction_mode"] == "task"
assert target["phase_source"] == retention["phase_source"] == "none"
assert [x["successes"] for x in target["tasks"]] == [44, 44]
assert [x["successes"] for x in retention["tasks"]] == [48, 50, 48, 48, 49, 50, 47, 49]
assert target["total_successes"] == 88
assert retention["total_successes"] == 389
assert target["total_successes"] + retention["total_successes"] == 477
print("PASS: archived routed result is 477/500 with the expected protocol")
PY
```

Expected task-local failure episodes:

| Task | Successes | Failures |
|---:|---:|---|
| 0 | 44/50 | 1, 18, 21, 32, 42, 49 |
| 1 | 48/50 | 41, 46 |
| 2 | 50/50 | none |
| 3 | 48/50 | 2, 32 |
| 4 | 48/50 | 2, 11 |
| 5 | 49/50 | 45 |
| 6 | 44/50 | 11, 12, 27, 32, 38, 49 |
| 7 | 50/50 | none |
| 8 | 47/50 | 6, 12, 28 |
| 9 | 49/50 | 30 |

## 3. Rebuild the routed alpha=1 checkpoint

This step is CPU-only. Build to a new path; do not overwrite the canonical
checkpoint.

```bash
env USE_TF=0 USE_FLAX=0 PYTHONNOUSERSITE=1 \
TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
/home/jykd/miniconda3/envs/turbovla-libero/bin/python -s \
scripts/libero/build_target_action_head_checkpoint.py \
  --base-checkpoint pretrained/TurboVLA/checkpoints/libero/long.pth \
  --continued-bc-checkpoint outputs/subgoal_training/attention_seed42/continued_bc_attention_best_merged.pth \
  --alpha 1.0 \
  --output outputs/routed_action_head/long_tasks0_6_continued_bc_alpha100_repro.pth
```

PyTorch archive bytes are not the identity contract for a newly serialized
file. Compare the payload and every tensor with the canonical checkpoint:

```bash
env PYTHONNOUSERSITE=1 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
/home/jykd/miniconda3/envs/turbovla-libero/bin/python - <<'PY'
import torch

canonical = torch.load(
    "outputs/routed_action_head/long_tasks0_6_continued_bc_alpha100.pth",
    map_location="cpu", weights_only=False,
)
rebuilt = torch.load(
    "outputs/routed_action_head/long_tasks0_6_continued_bc_alpha100_repro.pth",
    map_location="cpu", weights_only=False,
)
assert canonical["model_config"] == rebuilt["model_config"]
assert canonical["suite"] == rebuilt["suite"]
assert canonical["base_checkpoint_sha256"] == rebuilt["base_checkpoint_sha256"]
assert canonical["continued_bc_checkpoint_sha256"] == rebuilt["continued_bc_checkpoint_sha256"]
left = canonical["model_state_dict"]
right = rebuilt["model_state_dict"]
assert left.keys() == right.keys()
for name in left:
    assert torch.equal(left[name], right[name]), name
print("PASS: rebuilt routed checkpoint is tensor-identical to canonical")
PY
```

## 4. Rerun the horizon-12 evaluation

Create a new output directory:

```bash
mkdir -p outputs/evaluation/routed_action_head_alpha100_repro
```

Use the canonical checkpoint for the closest protocol reproduction. If the
rebuild comparison above passed, the `_repro.pth` checkpoint is equivalent.

### Target tasks 0 and 6

```bash
nice -n 10 ionice -c 2 -n 7 env \
  OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 \
  USE_TF=0 USE_FLAX=0 PYTHONNOUSERSITE=1 \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
  /home/jykd/miniconda3/envs/turbovla-libero/bin/python -s \
  experiments/libero/evaluate.py \
  --ckpt_path outputs/routed_action_head/long_tasks0_6_continued_bc_alpha100.pth \
  --dinov3_path pretrained/dinov3-vitb16 \
  --bert_path pretrained/bert-base-uncased \
  --stats_path experiments/libero/configs/libero_all4_stats.json \
  --stats_key libero_all4_no_noops \
  --task_suite_name libero_10 \
  --task_ids 0,6 --episode_ids 0:49 --num_trials_per_task 50 \
  --num_open_loop_steps 12 --chunk_size 12 \
  --env_img_res 256 --num_steps_wait 10 --control_mode relative \
  --seed 7 --precision bf16 \
  --instruction_mode task --phase_source none --active_subgoal_scope all \
  --libero_root /home/jykd/LIBERO \
  --mujoco_gl egl --pyopengl_platform egl \
  --allow_hf_download false --save_video false \
  --log_path outputs/evaluation/routed_action_head_alpha100_repro/full_tasks0_6_50.log \
  --result_json_path outputs/evaluation/routed_action_head_alpha100_repro/full_tasks0_6_50.json
```

The archived run took about 6 minutes and produced 44/50 on both tasks.

### Retention tasks 1, 2, 3, 4, 5, 7, 8, and 9

```bash
nice -n 10 ionice -c 2 -n 7 env \
  OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 \
  USE_TF=0 USE_FLAX=0 PYTHONNOUSERSITE=1 \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
  /home/jykd/miniconda3/envs/turbovla-libero/bin/python -s \
  experiments/libero/evaluate.py \
  --ckpt_path outputs/routed_action_head/long_tasks0_6_continued_bc_alpha100.pth \
  --dinov3_path pretrained/dinov3-vitb16 \
  --bert_path pretrained/bert-base-uncased \
  --stats_path experiments/libero/configs/libero_all4_stats.json \
  --stats_key libero_all4_no_noops \
  --task_suite_name libero_10 \
  --task_ids 1,2,3,4,5,7,8,9 --episode_ids 0:49 --num_trials_per_task 50 \
  --num_open_loop_steps 12 --chunk_size 12 \
  --env_img_res 256 --num_steps_wait 10 --control_mode relative \
  --seed 7 --precision bf16 \
  --instruction_mode task --phase_source none --active_subgoal_scope all \
  --libero_root /home/jykd/LIBERO \
  --mujoco_gl egl --pyopengl_platform egl \
  --allow_hf_download false --save_video false \
  --log_path outputs/evaluation/routed_action_head_alpha100_repro/full_offscope_8tasks_50.log \
  --result_json_path outputs/evaluation/routed_action_head_alpha100_repro/full_offscope_8tasks_50.json
```

The archived run took about 22 minutes and produced 389/400. Evaluate the two
splits sequentially, not concurrently, on the single GPU.

### Summarize the rerun without overwriting the primary analysis

```bash
env PYTHONNOUSERSITE=1 \
/home/jykd/miniconda3/envs/turbovla-libero/bin/python - <<'PY'
import json

root = "outputs/evaluation/routed_action_head_alpha100_repro"
target = json.load(open(f"{root}/full_tasks0_6_50.json"))
retention = json.load(open(f"{root}/full_offscope_8tasks_50.json"))
totals = [x["successes"] for x in target["tasks"] + retention["tasks"]]
print("task order:", [0, 6, 1, 2, 3, 4, 5, 7, 8, 9])
print("task successes:", totals)
print("target:", target["total_successes"], "/100")
print("retention:", retention["total_successes"], "/400")
print("combined:", target["total_successes"] + retention["total_successes"], "/500")
PY
```

If task 3 episode 32 changes, preserve the new result and report it as
simulator variability. Do not replace or rewrite the archived 477/500 result.

## 5. Regenerate the published visualization and report

This uses the archived primary JSONs, the alpha=0.75 comparison, and the ten
non-replacing task-3/episode-32 repeat diagnostics:

```bash
/home/jykd/miniconda3/envs/turbovla-libero/bin/python -s \
scripts/libero/visualize_routed_action_head.py \
  --baseline-log outputs/evaluation/long_50trials_mj332.log \
  --baseline-json outputs/evaluation/long_50trials_mj332.json \
  --global-bc-json outputs/evaluation/subgoal_continued_bc_seed42/long_all10_50.json \
  --routed-json 0.75=outputs/evaluation/routed_action_head_alpha075/full_tasks0_6_50.json \
  --routed-smoke-json 0.75=outputs/evaluation/routed_action_head_alpha075/screen_offscope_ep0.json \
  --routed-json 1=outputs/evaluation/routed_action_head_alpha100/full_tasks0_6_50.json \
  --routed-offscope-json 1=outputs/evaluation/routed_action_head_alpha100/full_offscope_8tasks_50.json \
  --parity-repeat-json BASE=outputs/evaluation/routed_action_head_alpha100/repeat_task3_ep32_base_0.json \
  --parity-repeat-json BASE=outputs/evaluation/routed_action_head_alpha100/repeat_task3_ep32_base_1.json \
  --parity-repeat-json BASE=outputs/evaluation/routed_action_head_alpha100/repeat_task3_ep32_base_2.json \
  --parity-repeat-json BASE=outputs/evaluation/routed_action_head_alpha100/repeat_task3_ep32_base_3.json \
  --parity-repeat-json BASE=outputs/evaluation/routed_action_head_alpha100/repeat_task3_ep32_base_4.json \
  --parity-repeat-json ROUTED=outputs/evaluation/routed_action_head_alpha100/repeat_task3_ep32_routed_0.json \
  --parity-repeat-json ROUTED=outputs/evaluation/routed_action_head_alpha100/repeat_task3_ep32_routed_1.json \
  --parity-repeat-json ROUTED=outputs/evaluation/routed_action_head_alpha100/repeat_task3_ep32_routed_2.json \
  --parity-repeat-json ROUTED=outputs/evaluation/routed_action_head_alpha100/repeat_task3_ep32_routed_3.json \
  --parity-repeat-json ROUTED=outputs/evaluation/routed_action_head_alpha100/repeat_task3_ep32_routed_4.json \
  --output outputs/evaluation/routed_action_head_comparison/routed_action_head_summary_repro.png
```

The script writes PNG, SVG, report JSON, and Markdown. The canonical outputs
have these hashes:

```text
8d61d370ad6833f3b610023bae3daed6a3059cb3a2915a1d4ef0049fb0a95da5  routed_action_head_summary.png
e56b1a87de60bdedac77147f74744d1dacf2ec270a22393522d6405702867a80  routed_action_head_summary.svg
fc861ac71f229946c8f3ce847080a336565051610a7277166749a479374dbaf1  routed_action_head_summary.report.json
f4b499da0f1d5e0050d2d4740a97a2f013abd9c7a9c99db083cddcbcb4413608  routed_action_head_summary.report.md
```

The audited rerender reproduced the PNG, report JSON, and Markdown bytes
exactly. Matplotlib gives SVG elements fresh internal IDs and embeds a creation
timestamp, so a visually identical rerender need not reproduce the canonical
SVG byte hash.

## 6. Optional full lineage: regenerate the feature cache

Skip this section when the archived cache hash matches. It restores official
raw demonstration states, renders native 256px observations, and caches the
released horizon-12 condition at replan-aligned frames.

Required raw HDF5 files:

| Task | SHA-256 |
|---:|---|
| 0 | `3173ebc709b064683956b757ae8737909457d730aa305b23c5735292e59066af` |
| 6 | `75988131f8f443d68108bbfaacc22dab229ece93f141362524e69a2c49a23516` |

Generate into new `_repro` artifacts:

```bash
nice -n 10 ionice -c 2 -n 7 env \
  OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 \
  USE_TF=0 USE_FLAX=0 PYTHONNOUSERSITE=1 \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
  /home/jykd/miniconda3/envs/turbovla-libero/bin/python -s \
  scripts/libero/cache_subgoal_features.py \
  --raw-hdf5-root /home/jykd/Downloads/LIBERO-datasets \
  --libero-root /home/jykd/LIBERO \
  --checkpoint pretrained/TurboVLA/checkpoints/libero/long.pth \
  --dinov3-path pretrained/dinov3-vitb16 \
  --bert-path pretrained/bert-base-uncased \
  --stats-path experiments/libero/configs/libero_all4_stats.json \
  --stats-key libero_all4_no_noops \
  --normalize-binary-gripper false \
  --task-ids 0,6 --episode-ids 0:49 \
  --state-source direct --feature-batch-size 8 \
  --chunk-size 12 --image-size 256 --settle-steps 10 \
  --noop-threshold 0.0001 --seed 0 --precision bf16 --device cuda \
  --mujoco-gl egl --pyopengl-platform egl \
  --output outputs/subgoal_cache/long_tasks0_6_replan12_direct_repro.hdf5 \
  --summary-path outputs/subgoal_cache/long_tasks0_6_replan12_direct_repro.json
```

Expected structure:

- 2,328 samples total
- 1,855 train samples from demos 0–39
- 473 validation samples from demos 40–49
- condition shape `[2328, 533, 256]`, float16
- state shape `[2328, 8]`
- action chunks shape `[2328, 12, 7]`
- cache format `turbovla_subgoal_replan_feature_cache`, version 2

The archived cache is about 628 MB and took roughly 2–3 minutes on this
machine. Compare the new summary, source hashes, counts, and finite values. A
new HDF5 byte hash can differ because of serialization details; the archived
cache remains the identity reference.

## 7. Optional full lineage: retrain continued BC

Skip this section when the archived continued-BC checkpoint hash matches.
Training uses cached expert states for tasks 0 and 6. Although the checkpoint
configuration includes an attention completion head, the continued-BC action
path bypasses subgoal FiLM; the improvement comes from updating the action
head on expert action chunks.

Use a new output directory and the reproduced cache if rebuilding the full
lineage:

```bash
env USE_TF=0 USE_FLAX=0 PYTHONNOUSERSITE=1 \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
  /home/jykd/miniconda3/envs/turbovla-libero/bin/python -s \
  experiments/libero/train_subgoal.py \
  --cache outputs/subgoal_cache/long_tasks0_6_replan12_direct_repro.hdf5 \
  --base-checkpoint pretrained/TurboVLA/checkpoints/libero/long.pth \
  --bert-path pretrained/bert-base-uncased \
  --dinov3-path pretrained/dinov3-vitb16 \
  --arm continued_bc --train-action-head \
  --completion-arch attention --completion-nheads 8 \
  --completion-hidden-dim 256 --completion-weight 0.1 \
  --batch-size 8 --grad-accum-steps 4 \
  --max-steps 600 --warmup-steps 50 --min-lr-ratio 0.1 \
  --val-every 25 --log-every 10 --early-stopping-patience 0 \
  --min-delta 0 --action-lr 1e-5 --subgoal-lr 1e-4 \
  --weight-decay 1e-4 --max-grad-norm 1.0 \
  --adapter-hidden-dim 256 --num-workers 0 \
  --seed 42 --device cuda --precision bf16_amp \
  --output-dir outputs/subgoal_training/attention_seed42_repro \
  --run-name continued_bc_attention_repro
```

Archived training facts:

- base SHA-256: `96123b539df63573860b853d37964f41ae47f1b9cdddd2431fb9095eea4945f3`
- fixed split: 1,855 train / 473 validation samples
- selected checkpoint step: 425
- archived merged SHA-256:
  `cc86c03440054bdd081ad854a7d06e08ec3b47d7714d377a3c0d18c5d3f6ef13`
- all 70 released action-head tensors changed; the other 602 released tensors
  remained bitwise unchanged in the continued-BC checkpoint

Retraining can be numerically non-bitwise even with the same seed. To
reproduce the published 477/500 artifact, route the archived continued-BC
checkpoint, not a newly trained approximation.

To evaluate the newly trained lineage instead, repeat the build command from
section 3 with
`outputs/subgoal_training/attention_seed42_repro/continued_bc_attention_repro_best_merged.pth`
as `--continued-bc-checkpoint` and write to a new checkpoint path. Treat its
rollout as a new experiment, not as verification of the archived 477/500 run.

## Final reporting template

Report these separately:

```text
Artifact verification: PASS/FAIL (hashes and semantic checks)
Checkpoint rebuild: PASS/FAIL (tensor-identical, not merely same file size)
New target rerun: task0 X/50, task6 Y/50, total Z/100
New retention rerun: [t1, t2, t3, t4, t5, t7, t8, t9], total W/400
New combined result: (Z + W)/500
Archived primary result: 477/500
Known caveat: task3 episode32 simulator variability
Strict-gate status: FAIL unless a new preregistered experiment says otherwise
```

Do not call a rerun “the same 477/500 result” solely because the aggregate
matches. Check the checkpoint identity, task-local episode IDs, and protocol
fields as well.
