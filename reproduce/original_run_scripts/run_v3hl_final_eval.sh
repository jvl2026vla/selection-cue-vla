#!/bin/bash
# v3hl 60k 최종 체크포인트: 정답 분할 칠하기 평가(GPU 2), YOLO 칠하기 평가(GPU 0), 칠하기 실험(GPU 1) 동시 실행
cd /home/sscc22/workspace/task_a_env
PY=/home/sscc22/miniconda3/envs/taska/bin/python
CK=outputs/smolvla_taska_v3hl/checkpoints/last/pretrained_model
export MUJOCO_GL=egl
echo "$(date) start"
CUDA_VISIBLE_DEVICES=2 $PY scripts/eval_smolvla.py --ckpt $CK --episodes 20 --n-action-steps 10 --orchestrator oracle \
  --run-dir runs/eval_v3hl_oracle --override highlight.enabled=true > runs/eval_v3hl_oracle.log 2>&1 &
P1=$!
CUDA_VISIBLE_DEVICES=0 $PY scripts/eval_smolvla.py --ckpt $CK --episodes 20 --n-action-steps 10 --orchestrator oracle \
  --run-dir runs/eval_v3hl_yolo --override highlight.enabled=true highlight.segmenter=yolo > runs/eval_v3hl_yolo.log 2>&1 &
P2=$!
for i in 0 1; do
  CUDA_VISIBLE_DEVICES=1 $PY scripts/probe_language_grounding.py --ckpt $CK --scenes 15 --seed $((20000 + 15*i)) \
    --out runs/probe_hl_v3hl60k/part$i --override highlight.enabled=true > runs/probe_hl_v3hl60k_part$i.log 2>&1 &
  eval P$((3+i))=\$!
done
wait $P1; echo "$(date) eval oracle exit $?"
wait $P2; echo "$(date) eval yolo exit $?"
wait $P3; echo "$(date) probe part0 exit $?"
wait $P4; echo "$(date) probe part1 exit $?"
