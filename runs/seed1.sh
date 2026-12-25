#!/bin/zsh
# Seed 1 for the two span regimes (the claim and its control).
cd "$(dirname "$0")/.."
for r in bursty shuffled; do
  uv run python scripts/train.py --regime $r --seed 1 --steps 30000 --out runs/full_${r}_s1 > runs/full_${r}_s1.train.log 2>&1 &
done
wait
for r in bursty shuffled; do
  uv run python scripts/evaluate.py --ckpt runs/full_${r}_s1 --out runs/full_${r}_s1/eval.json --a 2 2 --b 20 2 --c 20 2 --ft 30 > runs/full_${r}_s1.eval.log 2>&1 &
done
wait
echo done > runs/full_s1.done
