#!/bin/zsh
cd "$(dirname "$0")/.."
for z in 4 64; do
  uv run python scripts/train.py --regime vector --z_dim $z --seed 0 --steps 2200 --out runs/pilot_vector_z$z > runs/pilot_vector_z$z.train.log 2>&1
done
for z in 4 64; do
  uv run python scripts/evaluate.py --ckpt runs/pilot_vector_z$z --out runs/pilot_vector_z$z/eval.json --a 1 2 --b 5 2 --c 2 2 > runs/pilot_vector_z$z.eval.log 2>&1
done
echo ALLDONE > runs/pilot_vector.done
