#!/usr/bin/env bash
# 올려 둔 데이터·체크포인트를 저장소가 기대하는 경로로 받는다. 저장소 루트에서:
#   HF_OWNER=<사용자_또는_조직> bash huggingface/download_from_hf.sh [data|models|all]
set -euo pipefail
: "${HF_OWNER:?HF_OWNER 필요}"
cd "$(dirname "$0")/.."
WHAT=${1:-all}
if [ $WHAT = data ] || [ $WHAT = all ]; then
  for n in v5div v6focus; do
    hf download $HF_OWNER/selection-cue-taska-$n --repo-type dataset --local-dir data/taska_oracle_$n --exclude README.md
  done
fi
if [ $WHAT = models ] || [ $WHAT = all ]; then
  hf download $HF_OWNER/selection-cue-smolvla --local-dir checkpoints
  mkdir -p outputs/yolo_parts/train/weights
  cp checkpoints/yolo11s_seg_parts/best.pt outputs/yolo_parts/train/weights/best.pt   # configs/default.yaml 경로
fi
echo "체크포인트 예: checkpoints/v6focus_20k  (eval 의 --ckpt 로 그대로 사용)"
