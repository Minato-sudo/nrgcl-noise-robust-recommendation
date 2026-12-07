#!/bin/bash
# LightGCN at 10% and 50% noise, so that the noise curve has all four levels.
cd "$(dirname "$0")"
while pgrep -f run_lightgcl_fix.sh >/dev/null; do sleep 60; done
for n in 0.5 0.1; do
  for s in 1 2 3; do
    tag=lightgcn_n$(python3 -c "print(int(round($n*100)))")_s$s
    [ -f results/ml1m/$tag.json ] && continue
    python3 src/train.py --dataset ml1m --model lightgcn --noise $n --seed $s --tag $tag \
      --set eval_every=5 patience=10 max_epochs=400 > results/logs/ml1m_$tag.log 2>&1
    echo "ml1m $tag done"
  done
done
