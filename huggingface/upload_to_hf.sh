#!/usr/bin/env bash
# 학습 데이터·체크포인트를 Hugging Face Hub에 올린다.  (끊기면 같은 명령으로 다시 실행하면 이어서 올림)
#   read -s -p "HF 토큰: " HF_TOKEN && export HF_TOKEN   # 쓰기 권한 토큰 (파일로 저장하지 않음)
#   HF_OWNER=<사용자_또는_조직> SRC=~/workspace/task_a_env bash huggingface/upload_to_hf.sh [--private]
# 만드는 저장소
#   dataset  $HF_OWNER/selection-cue-taska-v5div      중복색칠방식 시연 800 명령 (LeRobot v3.0, 약 3.6 GB)
#   dataset  $HF_OWNER/selection-cue-taska-v6focus    단일색칠방식 시연 800 명령 (약 3.3 GB)
#   dataset  $HF_OWNER/selection-cue-taska-early      초기 단계(v1, v2, v3hl, v4ph) 시연 (선택, EARLY=1, 약 5 GB)
#   model    $HF_OWNER/selection-cue-smolvla          SmolVLA 체크포인트 7개 + YOLO11s-seg 가중치 (약 10 GB)
set -euo pipefail
mkdir -p "${STAGE:-$HOME/workspace/selection_cue_hf_stage}"
: "${HF_OWNER:?HF_OWNER=<사용자 또는 조직 이름>}"
SRC=$(readlink -f ${SRC:-$HOME/workspace/task_a_env})
HERE=$(cd "$(dirname "$0")" && pwd)
VIS=public; [ "${1:-}" = --private ] && VIS=private
HF=${HF:-$( [ -x $HOME/miniconda3/envs/taska/bin/hf ] && echo $HOME/miniconda3/envs/taska/bin/hf || echo hf )}
STAGE=${STAGE:-$HOME/workspace/selection_cue_hf_stage}   # 고정 위치, 파일 단위 심볼릭 링크로만 구성 (복사 없음; 폴더 링크는 업로드 도구가 따라가지 않음)
lnk() { [ -e "$2" ] || cp -rs "$1" "$2"; }   # 원본(절대경로) -> 대상, 파일마다 링크
mk() {  # type repo
  $HF repo create "$2" --repo-type "$1" $([ $VIS = private ] && echo --private) --exist-ok
}
up() {  # type repo dir
  $HF upload-large-folder "$2" "$3" --repo-type "$1"
}

# ---- 데이터셋 (LeRobot v3.0 폴더 그대로: data/ meta/ videos/ + taska_*.json)
for n in v5div v6focus; do
  R=$HF_OWNER/selection-cue-taska-$n; d=$STAGE/ds_$n; mkdir -p $d
  for f in data meta videos taska_collect_stats.json taska_episodes.json; do lnk $SRC/data/taska_oracle_$n/$f $d/$f; done
  cp $HERE/dataset_card.md $d/README.md; sed -i "s/{{NAME}}/$n/g" $d/README.md
  mk dataset $R; up dataset $R $d
done
if [ "${EARLY:-0}" = 1 ]; then
  R=$HF_OWNER/selection-cue-taska-early; d=$STAGE/ds_early; mkdir -p $d
  for n in v1 v2 v3hl v4ph; do lnk $SRC/data/taska_oracle_$n $d/taska_oracle_$n; done
  cp $HERE/dataset_card.md $d/README.md; sed -i "s/{{NAME}}/v1, v2, v3hl, v4ph (하위 폴더별)/g" $d/README.md
  mk dataset $R; up dataset $R $d
fi

# ---- 체크포인트 (pretrained_model 폴더만; optimizer 등 training_state 는 제외)
R=$HF_OWNER/selection-cue-smolvla; d=$STAGE/models; mkdir -p $d
O=$SRC/outputs
while read -r tag path; do
  lnk $(readlink -f $O/$path/pretrained_model) $d/$tag
done <<LIST
v1_20k        smolvla_taska_v1/checkpoints/020000
v2_60k        smolvla_taska_v2/checkpoints/060000
v3hl_60k      smolvla_taska_v3hl/checkpoints/060000
v4phvis_20k   smolvla_taska_v4ph_vis/checkpoints/020000
v5div_20k     smolvla_taska_v5div_vis/checkpoints/020000
v5div_40k     smolvla_taska_v5div_vis_from20k/checkpoints/020000
v6focus_20k   smolvla_taska_v6focus_vis/checkpoints/020000
LIST
mkdir -p $d/yolo11s_seg_parts; lnk $O/yolo_parts/train/weights/best.pt $d/yolo11s_seg_parts/best.pt
cp $HERE/model_card.md $d/README.md
mk model $R; up model $R $d
echo "완료. README.md 의 <HF_OWNER> 를 $HF_OWNER 로 바꿀 것."
