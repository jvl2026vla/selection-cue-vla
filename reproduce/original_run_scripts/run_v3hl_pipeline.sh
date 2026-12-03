#!/usr/bin/env bash
# v3hl: highlight demos -> merge -> SmolVLA fine-tune (GPU 2); YOLO data -> YOLO train (GPU 3).
cd /home/sscc22/workspace/task_a_env
PY=~/miniconda3/envs/taska/bin/python
(
  for p in 2943255 2943256 2943257 2943258; do while kill -0 $p 2>/dev/null; do sleep 30; done; done
  echo "$(date) yolo data done: $(ls data/yolo_parts/images/train | wc -l) train / $(ls data/yolo_parts/images/val | wc -l) val images"
  CUDA_VISIBLE_DEVICES=3 bash scripts/train_yolo_parts.sh data/yolo_parts 60 512 yolo11s-seg.pt > outputs/yolo_parts/train.log 2>&1
  echo "$(date) yolo train exit $?"
) &
(
  for p in 2929369 2929373 2929374 2929375 2929376 2929377 2929378 2929379; do while kill -0 $p 2>/dev/null; do sleep 30; done; done
  echo "$(date) demos done"
  $PY scripts/merge_demo_shards.py --out data/taska_oracle_v3hl --repo-id local/taska_oracle_v3hl \
      data/taska_oracle_v3hl_shards/shard{0..7} || { echo "merge failed"; exit 1; }
  CUDA_VISIBLE_DEVICES=2 REPO_ID=local/taska_oracle_v3hl bash scripts/finetune_smolvla.sh \
      data/taska_oracle_v3hl outputs/smolvla_taska_v3hl 60000 16 > outputs/smolvla_taska_v3hl.train.log 2>&1
  echo "$(date) smolvla train exit $?"
) &
wait
