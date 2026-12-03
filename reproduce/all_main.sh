#!/usr/bin/env bash
# 논문 핵심 비교(중복색칠 vs 단일색칠) 전체 재현. GPU 1장 기준 수일 걸린다.
set -euo pipefail
cd "$(dirname "$0")/.."
bash reproduce/04_train_yolo.sh
bash reproduce/01_collect_data.sh multi
bash reproduce/01_collect_data.sh single
bash reproduce/02_train_smolvla.sh v5div
bash reproduce/02_train_smolvla.sh v5div continue
bash reproduce/02_train_smolvla.sh v6focus
bash reproduce/03_evaluate.sh outputs/smolvla_taska_v5div_vis/checkpoints/020000/pretrained_model multi v5div_20k
bash reproduce/03_evaluate.sh outputs/smolvla_taska_v5div_vis_from20k/checkpoints/020000/pretrained_model multi v5div_40k
bash reproduce/03_evaluate.sh outputs/smolvla_taska_v6focus_vis/checkpoints/020000/pretrained_model single v6focus_20k
