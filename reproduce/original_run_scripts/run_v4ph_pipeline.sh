#!/bin/bash
# v4ph: 단계별(집기/들어올리기/옮겨 놓기) 데모 병합 -> SmolVLA 60k 학습 (GPU 2, A5000)
# 판정 탐침(VLM)이 GPU 2에서 아직 돌고 있으면 GPU 3으로 옮겨 이어서 돌린다 (결과 파일에서 재개).
cd /home/sscc22/workspace/task_a_env
PY=/home/sscc22/miniconda3/envs/taska/bin/python
while pgrep -f "[c]ollect_demos.py --phased" >/dev/null; do sleep 60; done
echo "$(date) demos done"
$PY scripts/merge_demo_shards.py --out data/taska_oracle_v4ph --repo-id local/taska_oracle_v4ph \
    data/taska_oracle_v4ph_shards/shard{0..9} || { echo "merge failed"; exit 1; }
if pgrep -f "[e]val_phase_judge_probe.py" >/dev/null; then
  pkill -f "[e]val_phase_judge_probe.py"; sleep 20
  echo "$(date) judge probe moved to GPU 3"
  CUDA_VISIBLE_DEVICES=3 nohup $PY scripts/eval_phase_judge_probe.py --probe data/phase_judge_probe \
      --out runs/phase_judge_probe >> runs/phase_judge_probe.log 2>&1 &
fi
until [ "$(nvidia-smi -i 2 --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 20000 ]; do sleep 60; done
echo "$(date) train start"
CUDA_VISIBLE_DEVICES=2 REPO_ID=local/taska_oracle_v4ph bash scripts/finetune_smolvla.sh \
    data/taska_oracle_v4ph outputs/smolvla_taska_v4ph 60000 16 > outputs/smolvla_taska_v4ph.train.log 2>&1
echo "$(date) smolvla train exit $?"
