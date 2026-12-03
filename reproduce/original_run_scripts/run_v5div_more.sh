#!/usr/bin/env bash
# v5div continued (2026-10-06): smolvla_taska_v5div_vis 20k -> 40k more steps on the same data and recipe.
# A new run initialised from checkpoints/020000 (exact float32 weights via --init_fp32; lerobot alone rounds them to
# bf16 on load), fresh AdamW, warmup 1000 + cosine over the 40k steps (peak lr 1e-4 expert / 1e-5 vision encoder as in
# the first 20k), data order seed 2000 (the first run used 1000).  Resuming lerobot's own state instead would keep the
# first run's schedule, which ended at its minimum lr at 20k.
# Checkpoint numbers count from the restart: 010000 = 30k in total ... 040000 = 60k.
# While training runs on the A5000: grasp probe at 30k / 50k, the full B comparison set (20-command eval, grasp probe,
# mixed-grid and 3x4-grid tests) at 40k and 60k, on other free GPUs.
cd "$(dirname "$0")/.."
export MUJOCO_GL=egl HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY=$HOME/miniconda3/envs/taska/bin/python
NAME=v5div
DATA=data/taska_oracle_$NAME
INIT=outputs/smolvla_taska_${NAME}_vis/checkpoints/020000/pretrained_model
MODEL=outputs/smolvla_taska_${NAME}_vis_from20k
TRAIN_GPU=2

used_mb() { nvidia-smi -i "$1" --query-gpu=memory.used --format=csv,noheader,nounits; }
free_mb() { nvidia-smi -i "$1" --query-gpu=memory.free --format=csv,noheader,nounits; }

# ---------------------------------------------------------------- training (background)
if [ ! -f $MODEL/checkpoints/040000/training_state/training_step.json ]; then
  until [ "$(free_mb $TRAIN_GPU)" -gt 12000 ]; do sleep 120; done
  echo "$(date) train on GPU $TRAIN_GPU from $INIT"
  CUDA_VISIBLE_DEVICES=$TRAIN_GPU POLICY_PATH=$INIT REPO_ID=local/taska_oracle_$NAME bash scripts/finetune_smolvla.sh \
      $DATA $MODEL 40000 16 --vlm_fp32 --policy.freeze_vision_encoder=false --vision_lr 1e-5 --vision_grad_ckpt \
      --init_fp32 $INIT/model.safetensors --policy.scheduler_decay_steps=40000 --seed=2000 \
      > $MODEL.train.log 2>&1 &
  TRAIN_PID=$!
fi

# ---------------------------------------------------------------- evaluations as checkpoints appear
GRID20="scene.box.layout=mixed_grid scene.box.layout_per_type=4 command.min_total=3 command.max_total=5 highlight.enabled=true highlight.segmenter=yolo"
GRID12="scene.box.layout=mixed_grid scene.box.layout_grid.lines=3 scene.box.layout_grid.cells=4 command.min_total=3 command.max_total=5 highlight.enabled=true highlight.segmenter=yolo"
eval20() {  # gpu ckpt tag
  echo "$(date) eval_${NAME}_$3_oracle (GPU $1)"
  CUDA_VISIBLE_DEVICES=$1 $PY scripts/eval_smolvla.py --ckpt $2 --phased --episodes 20 --seed 10000 --n-action-steps 10 \
      --orchestrator oracle --judge oracle --run-dir runs/eval_${NAME}_$3_oracle --override highlight.enabled=true \
      > runs/eval_${NAME}_$3_oracle.log 2>&1
}
probe() {  # gpu ckpt tag
  echo "$(date) probe_grasp_${NAME}_$3 (GPU $1)"
  CUDA_VISIBLE_DEVICES=$1 $PY scripts/probe_language_grounding.py --ckpt $2 --scenes 30 --phase grasp --max-steps 200 \
      --out runs/probe_grasp_${NAME}_$3 --override highlight.enabled=true > runs/probe_grasp_${NAME}_$3.log 2>&1
}
grid() {  # gpu ckpt run overrides
  echo "$(date) $3 (GPU $1)"
  CUDA_VISIBLE_DEVICES=$1 $PY scripts/eval_smolvla.py --ckpt $2 --phased --episodes 10 --seed 30000 --n-action-steps 10 \
      --orchestrator oracle --judge oracle --run-dir runs/$3 --override $4 > runs/$3.log 2>&1
}
pick_gpus() {  # two GPUs other than the training one with >= 6 GB free (the same one twice if only one has room)
  local g out=()
  while [ ${#out[@]} -eq 0 ]; do
    for g in 1 0 3 2; do [ "$g" != "$TRAIN_GPU" ] && [ "$(free_mb $g)" -gt 6000 ] && out+=($g); done
    [ ${#out[@]} -eq 0 ] && sleep 120
  done
  echo "${out[0]} ${out[1]:-${out[0]}}"
}
ready() { [ -f $MODEL/checkpoints/$1/training_state/training_step.json ]; }

for pair in "010000 30k" "020000 40k" "030000 50k" "040000 60k"; do
  set -- $pair
  until ready $1; do
    if [ -n "$TRAIN_PID" ] && ! kill -0 $TRAIN_PID 2>/dev/null && ! ready $1; then echo "$(date) training ended without $1"; exit 1; fi
    sleep 120
  done
  C=$MODEL/checkpoints/$1/pretrained_model
  read G1 G2 < <(pick_gpus)
  if [ $2 = 40k ] || [ $2 = 60k ]; then
    ( eval20 $G1 $C $2; grid $G1 $C eval_${NAME}_$2_mixgrid_yolo "$GRID20" ) &
    ( probe $G2 $C $2; grid $G2 $C eval_${NAME}_$2_grid3x4_yolo "$GRID12" ) &
  else
    probe $G2 $C $2 &
  fi
done
wait
echo "$(date) all done"
