#!/bin/zsh
# Bursty regime with predictive auxiliary objectives, seed 0, same length as the baseline full runs.
cd "$(dirname "$0")/.."
for x in obs jepa; do
  uv run python scripts/train.py --regime bursty --aux $x --seed 0 --steps 30000 --out runs/full_bursty_${x}_s0 > runs/full_bursty_${x}_s0.train.log 2>&1 &
done
wait
for x in obs jepa; do
  uv run python scripts/evaluate.py --ckpt runs/full_bursty_${x}_s0 --out runs/full_bursty_${x}_s0/eval.json --a 2 2 --b 20 2 --c 20 2 --ft 30 > runs/full_bursty_${x}_s0.eval.log 2>&1 &
done
wait
echo done > runs/aux_full.done
