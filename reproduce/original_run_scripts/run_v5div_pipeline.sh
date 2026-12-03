#!/usr/bin/env bash
# v5div (2026-10-05): diversified phased demos -> SmolVLA with the B recipe -> the evaluations B had.
#
# Demo variety (configs/default.yaml randomization.* / oracle.diversify, all switched on here):
#   scenes    sparse 0.3 (the v4ph scenes) / dense 0.4 (9-16 parts scattered) / grid 0.3 (3-4 x 4-5 cells, jittered),
#             dense + grid: parts of any type, a look-alike part next to each command part with prob 0.5, random yaw
#   lighting  main light direction / strength / shadow, extra spot light, colour temperature, ambient, metal and
#             table specular, table reflectance
#   robot     start pose and every home pose drawn within 5 cm of home (hand within 3 deg of vertical)
#   motion    per pick: heights, side-offset approach through a waypoint, speeds, finger yaw clear of the neighbours,
#             pause before closing, release height; 25 % of picks: the target is shoved 2-5 cm during the approach
#             and the oracle stops, rises, re-reads it and grasps it (recovery demo)
# 800 commands (env seeds 500000-500799) in 16 shards, rendering on GPU 1 and 3.
# Training: B recipe (expert + vision encoder + connector, vision lr 1e-5, fp32 trainables, --vlm_fp32), 20k steps,
# batch 16, from smolvla_base -> outputs/smolvla_taska_v5div_vis.  GPU: A5000 if >= 20 GB free, else a free 2080 Ti
# (GPU 1, 0) or the TITAN if >= 14 GB free; always --vision_grad_ckpt (as B; the first try without it on the A5000
# ran out of its 24 GB at step 0).
# Then the B comparisons: 20-command phased eval (oracle highlight), grasp-phase highlight probe, mixed-grid and
# 3x4-grid layout tests (YOLO highlight).
cd "$(dirname "$0")/.."
export MUJOCO_GL=egl HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY=$HOME/miniconda3/envs/taska/bin/python
NAME=v5div
DATA=data/taska_oracle_$NAME
SHARDS=${DATA}_shards
MODEL=outputs/smolvla_taska_${NAME}_vis
NSHARD=16
PER=50
VARIETY=(highlight.enabled=true randomization.lighting=true randomization.robot_init_jitter=true
         "randomization.scene_mix={sparse: 0.3, dense: 0.4, grid: 0.3}" "oracle.diversify={push_prob: 0.25}")

used_mb() { nvidia-smi -i "$1" --query-gpu=memory.used --format=csv,noheader,nounits; }
free_mb() { nvidia-smi -i "$1" --query-gpu=memory.free --format=csv,noheader,nounits; }

# ---------------------------------------------------------------- 1. demos
if [ ! -f $DATA/meta/info.json ]; then
  mkdir -p $SHARDS
  echo "$(date) collect $NSHARD x $PER commands"
  pids=()
  for i in $(seq 0 $((NSHARD - 1))); do
    if [ -f $SHARDS/shard$i/taska_collect_stats.json ]; then continue; fi
    rm -rf $SHARDS/shard$i
    gpu=$(( i % 2 == 0 ? 1 : 3 ))
    CUDA_VISIBLE_DEVICES=$gpu $PY scripts/collect_demos.py --phased --episodes $PER --episode-offset $((i * PER)) --seed 5 \
        --out $SHARDS/shard$i --repo-id local/shard$i --override "${VARIETY[@]}" > $SHARDS/shard$i.log 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait $p; done
  echo "$(date) demos done"
  for i in $(seq 0 $((NSHARD - 1))); do
    [ -f $SHARDS/shard$i/taska_collect_stats.json ] || { echo "shard $i failed (see $SHARDS/shard$i.log)"; exit 1; }
  done
  $PY scripts/merge_demo_shards.py --out $DATA --repo-id local/taska_oracle_$NAME \
      $(for i in $(seq 0 $((NSHARD - 1))); do echo $SHARDS/shard$i; done) || { echo "merge failed"; exit 1; }
  echo "$(date) merged -> $DATA"
fi

# ---------------------------------------------------------------- 2. training (B recipe)
if [ ! -f $MODEL/checkpoints/020000/pretrained_model/model.safetensors ]; then
  while true; do
    if [ "$(free_mb 2)" -gt 20000 ]; then GPU=2; CKPT=(--vision_grad_ckpt); break; fi   # without it: OOM at 24 GB
    if [ "$(used_mb 1)" -lt 2000 ]; then GPU=1; CKPT=(--vision_grad_ckpt); break; fi
    if [ "$(free_mb 3)" -gt 14000 ]; then GPU=3; CKPT=(--vision_grad_ckpt); break; fi
    if [ "$(used_mb 0)" -lt 2000 ]; then GPU=0; CKPT=(--vision_grad_ckpt); break; fi
    sleep 120
  done
  echo "$(date) train on GPU $GPU ${CKPT[*]}"
  CUDA_VISIBLE_DEVICES=$GPU REPO_ID=local/taska_oracle_$NAME bash scripts/finetune_smolvla.sh $DATA $MODEL 20000 16 \
      --vlm_fp32 --policy.freeze_vision_encoder=false --vision_lr 1e-5 "${CKPT[@]}" > $MODEL.train.log 2>&1
  echo "$(date) train exit $?"
  [ -f $MODEL/checkpoints/020000/pretrained_model/model.safetensors ] || { echo "no 20k checkpoint"; exit 1; }
fi

# ---------------------------------------------------------------- 3. the B comparisons
C=$MODEL/checkpoints/020000/pretrained_model
GRID20="scene.box.layout=mixed_grid scene.box.layout_per_type=4 command.min_total=3 command.max_total=5 highlight.enabled=true highlight.segmenter=yolo"
GRID12="scene.box.layout=mixed_grid scene.box.layout_grid.lines=3 scene.box.layout_grid.cells=4 command.min_total=3 command.max_total=5 highlight.enabled=true highlight.segmenter=yolo"
eval20() {  # gpu
  echo "$(date) eval_${NAME}_20k_oracle (GPU $1)"
  CUDA_VISIBLE_DEVICES=$1 $PY scripts/eval_smolvla.py --ckpt $C --phased --episodes 20 --seed 10000 --n-action-steps 10 \
      --orchestrator oracle --judge oracle --run-dir runs/eval_${NAME}_20k_oracle --override highlight.enabled=true \
      > runs/eval_${NAME}_20k_oracle.log 2>&1
}
probe() {  # gpu
  echo "$(date) probe_grasp_${NAME}_20k (GPU $1)"
  CUDA_VISIBLE_DEVICES=$1 $PY scripts/probe_language_grounding.py --ckpt $C --scenes 30 --phase grasp --max-steps 200 \
      --out runs/probe_grasp_${NAME}_20k --override highlight.enabled=true > runs/probe_grasp_${NAME}_20k.log 2>&1
}
grid() {  # gpu run overrides
  echo "$(date) $2 (GPU $1)"
  CUDA_VISIBLE_DEVICES=$1 $PY scripts/eval_smolvla.py --ckpt $C --phased --episodes 10 --seed 30000 --n-action-steps 10 \
      --orchestrator oracle --judge oracle --run-dir runs/$2 --override $3 > runs/$2.log 2>&1
}
pick_gpus() {  # two GPUs with >= 6 GB free (the same one twice if only one has room)
  local g out=()
  while [ ${#out[@]} -eq 0 ]; do
    for g in 1 3 0 2; do [ "$(free_mb $g)" -gt 6000 ] && out+=($g); done
    [ ${#out[@]} -eq 0 ] && sleep 120
  done
  echo "${out[0]} ${out[1]:-${out[0]}}"
}
read G1 G2 < <(pick_gpus)
( eval20 $G1; grid $G1 eval_${NAME}_mixgrid_yolo "$GRID20" ) &
( probe $G2; grid $G2 eval_${NAME}_grid3x4_yolo "$GRID12" ) &
wait
echo "$(date) all done"
