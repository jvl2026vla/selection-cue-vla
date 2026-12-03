#!/usr/bin/env bash
# 논문 평가 묶음.  bash reproduce/03_evaluate.sh CKPT multi|single TAG
#   CKPT: .../pretrained_model 폴더,  TAG: 결과 폴더 이름 (예: v6focus_20k)
# 만드는 것 (runs/ 아래):
#   eval_TAG_oracle        20 명령 (seed 10000), 시뮬레이터 정답 분할로 색칠        -> 표 2·3, 그림 3·4
#   eval_TAG_yolo          같은 20 명령, YOLO11s-seg 분할로 색칠                    -> 표 A1
#   probe_grasp_TAG        잡기 단계 시험 30 장면, 최대 200 스텝                    -> 표 3 아래 두 줄
#   eval_TAG_mixgrid_yolo  격자 20칸 10 명령 (seed 30000), YOLO                     -> 표 A1
#   eval_TAG_grid3x4_yolo  3×4 격자 10 명령 (seed 30000), YOLO                      -> 표 A1
# 판정은 이 저장소의 phase_judge.py (논문 당시 판정, 8 mm 규칙 이전)를 쓴다. README "판정 기준" 참고.
set -euo pipefail
cd "$(dirname "$0")/.."; source reproduce/common.sh
C=${1:?ckpt}; PN=$(paint ${2:?multi|single}); declare -n P=$PN; T=${3:?tag}; mkdir -p runs
E=(scripts/eval_smolvla.py --ckpt $C --phased --n-action-steps 10 --orchestrator oracle --judge oracle)
$PY "${E[@]}" --episodes 20 --seed 10000 --run-dir runs/eval_${T}_oracle --override "${P[@]}" > runs/eval_${T}_oracle.log 2>&1
$PY "${E[@]}" --episodes 20 --seed 10000 --run-dir runs/eval_${T}_yolo --override "${P[@]}" highlight.segmenter=yolo > runs/eval_${T}_yolo.log 2>&1
$PY scripts/probe_language_grounding.py --ckpt $C --scenes 30 --phase grasp --max-steps 200 \
    --out runs/probe_grasp_$T --override "${P[@]}" > runs/probe_grasp_$T.log 2>&1
$PY "${E[@]}" --episodes 10 --seed 30000 --run-dir runs/eval_${T}_mixgrid_yolo --override "${P[@]}" $GRID20 > runs/eval_${T}_mixgrid_yolo.log 2>&1
$PY "${E[@]}" --episodes 10 --seed 30000 --run-dir runs/eval_${T}_grid3x4_yolo --override "${P[@]}" $GRID12 > runs/eval_${T}_grid3x4_yolo.log 2>&1
echo "완료: runs/*_$T*"
