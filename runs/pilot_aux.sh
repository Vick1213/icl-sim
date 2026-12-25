#!/bin/zsh
cd "$(dirname "$0")/.."
for m in obs jepa; do
  uv run python scripts/train.py --regime bursty --seed 0 --steps 2200 --aux $m --out runs/pilot_bursty_$m > runs/pilot_bursty_$m.train.log 2>&1
  uv run python scripts/evaluate.py --ckpt runs/pilot_bursty_$m --out runs/pilot_bursty_$m/eval.json --a 1 2 --b 5 2 --c 2 2 --ft 6 > runs/pilot_bursty_$m.eval.log 2>&1
done
echo ALLDONE > runs/pilot_aux.done
