#!/usr/bin/env bash
# 부품 분할기 YOLO11s-seg (부록). 시뮬레이터 자동 라벨 데이터 생성 후 60 에폭, 512 px.
#   bash reproduce/04_train_yolo.sh  -> outputs/yolo_parts/train/weights/best.pt (configs/default.yaml highlight.yolo.weights)
# 시작 가중치 yolo11s-seg.pt (Ultralytics) 를 outputs/yolo_parts/ 에 먼저 둘 것.
set -euo pipefail
cd "$(dirname "$0")/.."; source reproduce/common.sh
$PY scripts/make_yolo_dataset.py --out data/yolo_parts --scenes 60 --seed 50000 --every 16 --val-from 50216
PY=$PY bash scripts/train_yolo_parts.sh data/yolo_parts 60 512 yolo11s-seg.pt
