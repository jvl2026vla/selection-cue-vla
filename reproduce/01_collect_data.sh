#!/usr/bin/env bash
# 오라클 시연 수집 + 병합.  bash reproduce/01_collect_data.sh multi|single [NAME]
#   multi  -> data/taska_oracle_v5div   (중복색칠방식)
#   single -> data/taska_oracle_v6focus (단일색칠방식)
# 논문 설정: 16 샤드 × 50 명령, seed 5, 환경 시드 500000–500799. 샤드는 GPU 하나에서 동시에 돌려도 된다.
set -euo pipefail
cd "$(dirname "$0")/.."; source reproduce/common.sh
MODE=${1:?multi|single}; PN=$(paint $MODE); declare -n P=$PN
NAME=${2:-$([ $MODE = multi ] && echo v5div || echo v6focus)}
DATA=data/taska_oracle_$NAME; SHARDS=${DATA}_shards; mkdir -p $SHARDS
for i in $(seq 0 $((NSHARD - 1))); do
  [ -f $SHARDS/shard$i/taska_collect_stats.json ] && continue
  rm -rf $SHARDS/shard$i
  $PY scripts/collect_demos.py --phased --episodes $PER --episode-offset $((i * PER)) --seed 5 \
      --out $SHARDS/shard$i --repo-id local/shard$i --override "${P[@]}" "${VARIETY[@]}" > $SHARDS/shard$i.log 2>&1 &
done
wait
for i in $(seq 0 $((NSHARD - 1))); do
  [ -f $SHARDS/shard$i/taska_collect_stats.json ] || { echo "샤드 $i 실패 ($SHARDS/shard$i.log)"; exit 1; }
done
$PY scripts/merge_demo_shards.py --out $DATA --repo-id local/taska_oracle_$NAME \
    $(for i in $(seq 0 $((NSHARD - 1))); do echo $SHARDS/shard$i; done)
echo "병합 완료 -> $DATA"
