#!/bin/zsh
cd "$(dirname "$0")/.."
for r in packed bursty shuffled; do
  uv run python scripts/train.py --regime $r --seed 0 --steps 2200 --out runs/pilot_$r > runs/pilot_$r.train.log 2>&1
done
for r in packed bursty shuffled; do
  uv run python scripts/evaluate.py --ckpt runs/pilot_$r --out runs/pilot_$r/eval.json --a 1 2 --b 5 2 --c 2 2 --ft 6 > runs/pilot_$r.eval.log 2>&1
done
echo ALLDONE > runs/pilot.done
