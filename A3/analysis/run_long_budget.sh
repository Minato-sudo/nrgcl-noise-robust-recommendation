#!/bin/bash
# Alternative specification: double training budget (240 epochs) for the two main
# models at 30% and 50% noise, seed 1. Checks whether AsGCL catches up with more epochs.
cd "$(dirname "$0")"
for n in 0.5 0.3; do
  for m in asgcl nrgcl; do
    tag=${m}_long_n$(python3 -c "print(int(round($n*100)))")_s1
    [ -f results/ml1m/$tag.json ] && continue
    python3 src/train.py --dataset ml1m --model $m --noise $n --seed 1 --tag $tag \
      --set eval_every=4 patience=1000 max_epochs=240 lam=0.2 > results/logs/ml1m_$tag.log 2>&1
    echo "ml1m $tag done"
  done
done
