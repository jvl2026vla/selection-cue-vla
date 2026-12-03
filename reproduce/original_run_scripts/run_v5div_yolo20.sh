#!/bin/bash
# v5div(목표 종류 모두 칠하기, 컬러 배경) 2만·4만 모델을 YOLO 칠하기로 명령 20개 평가 — v6focus YOLO 평가와 같은 시드·설정
cd /home/sscc22/workspace/task_a_env
PY=$HOME/miniconda3/envs/taska/bin/python
run() {  # gpu ckpt tag
  echo "$(date) eval_v5div_$3_yolo (GPU $1)"
  CUDA_VISIBLE_DEVICES=$1 $PY scripts/eval_smolvla.py --ckpt $2 --phased --episodes 20 --seed 10000 --n-action-steps 10 \
      --orchestrator oracle --judge oracle --run-dir runs/eval_v5div_$3_yolo \
      --override highlight.enabled=true highlight.segmenter=yolo > runs/eval_v5div_$3_yolo.log 2>&1
  echo "$(date) eval_v5div_$3_yolo exit $?"
}
run 0 outputs/smolvla_taska_v5div_vis/checkpoints/020000/pretrained_model 20k &
run 2 outputs/smolvla_taska_v5div_vis_from20k/checkpoints/020000/pretrained_model 40k &
wait
echo "$(date) all done"
