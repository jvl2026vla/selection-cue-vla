# 공통 설정. 다른 스크립트가 source 한다. 저장소 루트에서 실행할 것.
export MUJOCO_GL=${MUJOCO_GL:-egl}
PY=${PY:-python}            # conda activate taska 후의 python
NSHARD=${NSHARD:-16}        # 수집 샤드 수 (논문: 16 × 50 명령 = 800 명령)
PER=${PER:-50}

# 색칠 방식 (논문 용어 ↔ 설정)
#   중복색칠방식 (v5div)  : 명령한 종류의 부품을 모두 칠함
#   단일색칠방식 (v6focus): 지금 집을 부품 하나만 칠하고 나머지는 흑백
MULTI=(highlight.enabled=true)
SINGLE=(highlight.enabled=true highlight.target=one highlight.background=gray)
# 학습 데이터 다변화 (두 방식 공통)
VARIETY=(randomization.lighting=true randomization.robot_init_jitter=true
         "randomization.scene_mix={sparse: 0.3, dense: 0.4, grid: 0.3}" "oracle.diversify={push_prob: 0.25}")
# 격자 시험 (YOLO 분할)
GRID20="scene.box.layout=mixed_grid scene.box.layout_per_type=4 command.min_total=3 command.max_total=5 highlight.segmenter=yolo"
GRID12="scene.box.layout=mixed_grid scene.box.layout_grid.lines=3 scene.box.layout_grid.cells=4 command.min_total=3 command.max_total=5 highlight.segmenter=yolo"

paint() {  # multi|single -> 해당 색칠 설정 배열 이름
  case $1 in multi) echo MULTI ;; single) echo SINGLE ;; *) echo "multi 또는 single" >&2; exit 2 ;; esac
}
