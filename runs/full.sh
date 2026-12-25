#!/bin/zsh
# Full stage-1 run, seed 0: train three regimes concurrently, then evaluate each.
cd "$(dirname "$0")/.."
for r in bursty shuffled packed; do
  uv run python scripts/train.py --regime $r --seed 0 --steps 30000 --out runs/full_${r}_s0 > runs/full_${r}_s0.train.log 2>&1 &
done
wait
for r in bursty shuffled packed; do
  uv run python scripts/evaluate.py --ckpt runs/full_${r}_s0 --out runs/full_${r}_s0/eval.json --a 2 2 --b 20 2 --c 20 2 --ft 30 > runs/full_${r}_s0.eval.log 2>&1 &
done
wait
echo done > runs/full_s0.done
