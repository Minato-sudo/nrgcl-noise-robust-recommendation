#!/bin/bash
# The augmentation-free contrast collapsed with lambda=0.2 (Recall@20 below 0.01),
# so it is rerun with the smallest value of the shared grid, lambda=0.01.
cd "$(dirname "$0")"
while pgrep -f "run_experiments.py all" >/dev/null; do sleep 60; done
run() {
  tag=nrgcl_af_n$(python3 -c "print(int(round($1*100)))")_s$2
  [ -f results/ml1m/$tag.json ] && return
  python3 src/train.py --dataset ml1m --model nrgcl_af --noise $1 --seed $2 --tag $tag \
    --set eval_every=2 patience=1000 max_epochs=120 lam=0.01 > results/logs/ml1m_$tag.log 2>&1
  echo "ml1m $tag done"
}
# two jobs at a time
for s in 1 2 3; do
  run 0.3 $s & run 0.0 $s
  wait
done
