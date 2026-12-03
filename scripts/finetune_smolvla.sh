#!/usr/bin/env bash
# Fine-tune lerobot/smolvla_base on the oracle dataset (plan §2-9).
#
# Usage:
#   bash scripts/finetune_smolvla.sh data/taska_oracle_v0 outputs/smolvla_taska_v0 [steps] [batch] [extra args...]
#
#   extra args go to scripts/train_smolvla.py / lerobot_train, e.g. vision encoder training:
#     --policy.freeze_vision_encoder=false --vision_lr 1e-5
#
# Notes
#  * The dataset root must contain the LeRobotDataset written by scripts/collect_demos.py
#    (repo_id "local/taska_oracle_v0" by default; --dataset.repo_id must match).
#  * SmolVLA pads state/action to 32 dims, so our 8-D state / 7-D action need no config change.
#  * vision encoder frozen, expert-only training are the smolvla defaults.
#  * scripts/train_smolvla.py wraps lerobot_train: trainable weights in float32 (lerobot trains them in bf16,
#    which rounds small updates away), optional vision encoder + connector training.
#  * the LR schedule decays over min(steps, 30000); pass --policy.scheduler_decay_steps=<steps> for longer runs.
#  * POLICY_PATH (default lerobot/smolvla_base) starts from another checkpoint, e.g. to continue one of ours
#    (add --init_fp32 <checkpoint>/model.safetensors so its float32 weights are not rounded to bf16 on load).
#  * smolvla_base expects cameras observation.images.camera1..3; --rename_map maps ours onto camera1/2
#    (camera3 is simply absent).  The map is saved in the checkpoint's preprocessor, so eval_smolvla.py
#    can keep feeding agentview/wrist.
set -euo pipefail
DATA_ROOT=${1:?dataset root}
OUT_DIR=${2:?output dir}
STEPS=${3:-20000}
BATCH=${4:-16}
EXTRA=("${@:5}")
REPO_ID=${REPO_ID:-local/taska_oracle_v0}
POLICY_PATH=${POLICY_PATH:-lerobot/smolvla_base}
PY=${PY:-$HOME/miniconda3/envs/taska/bin/python}
export MUJOCO_GL=egl
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-2}   # RTX A5000 24GB by default

$PY "$(dirname "$0")/train_smolvla.py" \
  --policy.path="$POLICY_PATH" \
  --policy.push_to_hub=false \
  --dataset.repo_id="$REPO_ID" \
  --dataset.root="$DATA_ROOT" \
  --rename_map='{"observation.images.agentview": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}' \
  --output_dir="$OUT_DIR" \
  --job_name=smolvla_taska \
  --batch_size="$BATCH" \
  --steps="$STEPS" \
  --save_freq=2000 \
  --log_freq=100 \
  --policy.device=cuda \
  --wandb.enable=false \
  "${EXTRA[@]}"
