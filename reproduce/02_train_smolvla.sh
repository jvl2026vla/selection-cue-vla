#!/usr/bin/env bash
# SmolVLA 미세조정 (B 방식: 행동 전문가 + 시각 인코더(SigLIP)·커넥터 학습, 언어 모델 동결, 학습 가중치 fp32).
#   bash reproduce/02_train_smolvla.sh NAME            # 2만 스텝  -> outputs/smolvla_taska_NAME_vis/checkpoints/020000
#   bash reproduce/02_train_smolvla.sh NAME continue   # 2만에서 이어 2만 더 -> outputs/smolvla_taska_NAME_vis_from20k/checkpoints/020000 (누적 4만)
# 24 GB GPU 기준 --vision_grad_ckpt 필요. 시작 모델 lerobot/smolvla_base 는 처음 실행 때 Hugging Face에서 받는다.
set -euo pipefail
cd "$(dirname "$0")/.."; source reproduce/common.sh
NAME=${1:?예: v6focus}; DATA=data/taska_oracle_$NAME
B=(--vlm_fp32 --policy.freeze_vision_encoder=false --vision_lr 1e-5 --vision_grad_ckpt)
if [ "${2:-}" = continue ]; then
  # 논문의 "학습 2배": 새 실행으로 20k 가중치(fp32 그대로)에서 시작, AdamW 새로, 40k 일정의 코사인, 데이터 순서 seed 2000.
  # 이 실행의 checkpoints/020000 (누적 4만)을 평가에 썼다.
  INIT=outputs/smolvla_taska_${NAME}_vis/checkpoints/020000/pretrained_model
  POLICY_PATH=$INIT REPO_ID=local/taska_oracle_$NAME bash scripts/finetune_smolvla.sh $DATA outputs/smolvla_taska_${NAME}_vis_from20k \
      40000 16 "${B[@]}" --init_fp32 $INIT/model.safetensors --policy.scheduler_decay_steps=40000 --seed=2000
else
  REPO_ID=local/taska_oracle_$NAME bash scripts/finetune_smolvla.sh $DATA outputs/smolvla_taska_${NAME}_vis 20000 16 "${B[@]}"
fi
