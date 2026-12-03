#!/usr/bin/env bash
# Waits for the v2 training (PID 3769471) to exit, then runs the oracle-reader/oracle-judge eval.
cd /home/sscc22/workspace/task_a_env
while kill -0 3769471 2>/dev/null; do sleep 60; done
CKPT=outputs/smolvla_taska_v2/checkpoints/last/pretrained_model
[ -d "$CKPT" ] || { echo "no checkpoint: $CKPT"; exit 1; }
MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=2 ~/miniconda3/envs/taska/bin/python scripts/eval_smolvla.py --ckpt "$CKPT" \
    --episodes 20 --run-dir runs/eval_v2_oracle --n-action-steps 10 --orchestrator oracle
