#!/bin/bash
# LightGCL collapsed with lambda=0.2 (validation Recall@20 below 0.01), so it is rerun
# with the smallest value of the shared grid, lambda=0.01.
cd "$(dirname "$0")"
while pgrep -f run_long_budget.sh >/dev/null; do sleep 60; done
for s in 1 2 3; do
  tag=lightgcl_n0_s$s
  [ -f results/ml1m/$tag.json ] && continue
  python3 src/train.py --dataset ml1m --model lightgcl --noise 0.0 --seed $s --tag $tag \
    --set eval_every=2 patience=1000 max_epochs=120 lam=0.01 > results/logs/ml1m_$tag.log 2>&1
  echo "ml1m $tag done"
done
