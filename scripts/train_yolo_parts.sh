#!/usr/bin/env bash
# Train the part segmenter used by highlight.segmenter=yolo (taska/perception/highlight.py).
#   CUDA_VISIBLE_DEVICES=3 bash scripts/train_yolo_parts.sh [data_dir] [epochs] [imgsz] [model]
# Output: $OUT/train/weights/best.pt, OUT default outputs/yolo_parts (the path in configs/default.yaml
# highlight.yolo.weights); the start model is read from outputs/yolo_parts/$MODEL
set -euo pipefail
DATA=${1:-data/yolo_parts}
EPOCHS=${2:-60}
IMGSZ=${3:-512}
MODEL=${4:-yolo11s-seg.pt}
PY=${PY:-~/miniconda3/envs/taska/bin/python}
OUT=${OUT:-outputs/yolo_parts}
cd "$(dirname "$0")/.."
# no flips/hsv shifts that would change what a part type looks like; mosaic helps the small parts
$PY - <<PYEOF
import os
from ultralytics import YOLO
YOLO("outputs/yolo_parts/$MODEL").train(
    data="$DATA/data.yaml", epochs=$EPOCHS, imgsz=$IMGSZ, batch=32, device=0, workers=8,
    project=os.path.abspath("$OUT"), name="train", exist_ok=True, patience=20,
    fliplr=0.0, hsv_h=0.0, hsv_s=0.2, hsv_v=0.2, degrees=0.0, mosaic=1.0, plots=True)
PYEOF
