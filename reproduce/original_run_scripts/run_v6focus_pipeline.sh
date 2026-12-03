#!/usr/bin/env bash
# v6focus (2026-10-06): v5div with focused highlighting -> SmolVLA with the B recipe -> the evaluations B had.
#
# Same 800 commands (env seeds 500000-500799), shards and data variety as outputs/run_v5div_pipeline.sh; only the
# highlight differs: highlight.target=one (the one part the oracle picks is painted, not every part of its type)
# and highlight.background=gray (everything else in greyscale).  So v6focus vs v5div isolates the highlighting.
# Evaluations use the same highlighting (oracle segmenter in the 20-command eval and the probe, YOLO in the
# layout tests: chosen in the front image, tracked in both cameras).
#
# STOP_AFTER=data: collect and merge only.  TRAIN_GPU: 2 (A5000, waits until >= 20 GB free), 3 (TITAN RTX, waits
# for >= 14 GB free), 1 / 0 (2080 Ti, waits until idle) or auto (the first of those that is free).
cd "$(dirname "$0")/.."
export MUJOCO_GL=egl HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY=$HOME/miniconda3/envs/taska/bin/python
NAME=v6focus
DATA=data/taska_oracle_$NAME
SHARDS=${DATA}_shards
MODEL=outputs/smolvla_taska_${NAME}_vis
NSHARD=16
PER=50
FOCUS=(highlight.enabled=true highlight.target=one highlight.background=gray)
VARIETY=("${FOCUS[@]}" randomization.lighting=true randomization.robot_init_jitter=true
         "randomization.scene_mix={sparse: 0.3, dense: 0.4, grid: 0.3}" "oracle.diversify={push_prob: 0.25}")
TRAIN_GPU=${TRAIN_GPU:-auto}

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
[ "$STOP_AFTER" = data ] && exit 0

# ---------------------------------------------------------------- 2. training (B recipe)
ready() { [ -f $MODEL/checkpoints/$1/training_state/training_step.json ]; }
gpu_free() {  # can the B recipe start on this GPU now?
  case $1 in
    2) [ "$(free_mb 2)" -gt 20000 ] ;;
    3) [ "$(free_mb 3)" -gt 14000 ] ;;
    *) [ "$(used_mb $1)" -lt 2000 ] ;;
  esac
}
if ! ready 020000; then
  while true; do
    if [ "$TRAIN_GPU" = auto ]; then
      GPU=; for g in 2 3 1 0; do gpu_free $g && { GPU=$g; break; }; done
      [ -n "$GPU" ] && break
    elif gpu_free $TRAIN_GPU; then GPU=$TRAIN_GPU; break; fi
    sleep 120
  done
  echo "$(date) train on GPU $GPU"
  CUDA_VISIBLE_DEVICES=$GPU REPO_ID=local/taska_oracle_$NAME bash scripts/finetune_smolvla.sh $DATA $MODEL 20000 16 \
      --vlm_fp32 --policy.freeze_vision_encoder=false --vision_lr 1e-5 --vision_grad_ckpt > $MODEL.train.log 2>&1 &
  TRAIN_PID=$!
fi

# ---------------------------------------------------------------- 3. evaluations (focused highlighting)
GRID20="scene.box.layout=mixed_grid scene.box.layout_per_type=4 command.min_total=3 command.max_total=5 highlight.segmenter=yolo"
GRID12="scene.box.layout=mixed_grid scene.box.layout_grid.lines=3 scene.box.layout_grid.cells=4 command.min_total=3 command.max_total=5 highlight.segmenter=yolo"
eval20() {  # gpu ckpt tag
  echo "$(date) eval_${NAME}_$3_oracle (GPU $1)"
  CUDA_VISIBLE_DEVICES=$1 $PY scripts/eval_smolvla.py --ckpt $2 --phased --episodes 20 --seed 10000 --n-action-steps 10 \
      --orchestrator oracle --judge oracle --run-dir runs/eval_${NAME}_$3_oracle --override "${FOCUS[@]}" \
      > runs/eval_${NAME}_$3_oracle.log 2>&1
}
probe() {  # gpu ckpt tag
  echo "$(date) probe_grasp_${NAME}_$3 (GPU $1)"
  CUDA_VISIBLE_DEVICES=$1 $PY scripts/probe_language_grounding.py --ckpt $2 --scenes 30 --phase grasp --max-steps 200 \
      --out runs/probe_grasp_${NAME}_$3 --override "${FOCUS[@]}" > runs/probe_grasp_${NAME}_$3.log 2>&1
}
grid() {  # gpu ckpt run overrides
  echo "$(date) $3 (GPU $1)"
  CUDA_VISIBLE_DEVICES=$1 $PY scripts/eval_smolvla.py --ckpt $2 --phased --episodes 10 --seed 30000 --n-action-steps 10 \
      --orchestrator oracle --judge oracle --run-dir runs/$3 --override "${FOCUS[@]}" $4 > runs/$3.log 2>&1
}
pick_gpus() {  # two GPUs other than the training one with >= 6 GB free (the same one twice if only one has room)
  local g out=()
  while [ ${#out[@]} -eq 0 ]; do
    for g in 1 0 3 2; do [ "$g" != "$GPU" ] && [ "$(free_mb $g)" -gt 6000 ] && out+=($g); done
    [ ${#out[@]} -eq 0 ] && sleep 120
  done
  echo "${out[0]} ${out[1]:-${out[0]}}"
}
for pair in "010000 10k" "020000 20k"; do
  set -- $pair
  until ready $1; do
    if [ -n "$TRAIN_PID" ] && ! kill -0 $TRAIN_PID 2>/dev/null && ! ready $1; then echo "$(date) training ended without $1"; exit 1; fi
    sleep 120
  done
  C=$MODEL/checkpoints/$1/pretrained_model
  read G1 G2 < <(pick_gpus)
  if [ $2 = 20k ]; then
    ( eval20 $G1 $C $2; grid $G1 $C eval_${NAME}_$2_mixgrid_yolo "$GRID20" ) &
    ( probe $G2 $C $2; grid $G2 $C eval_${NAME}_$2_grid3x4_yolo "$GRID12" ) &
  else
    probe $G2 $C $2 &
  fi
done
wait
echo "$(date) all done"
