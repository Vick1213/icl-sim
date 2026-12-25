#!/bin/zsh
cd "$(dirname "$0")/.."
run() { name=$1; shift
  uv run python scripts/train.py --regime vector --z_dim 64 --seed 0 --steps 2200 "$@" --out runs/$name > runs/$name.train.log 2>&1
  uv run python scripts/evaluate.py --ckpt runs/$name --out runs/$name/eval.json --a 1 2 --b 5 2 --c 2 2 > runs/$name.eval.log 2>&1
  uv run python scripts/probe_vector.py --ckpt runs/$name > runs/$name.probe.log 2>&1
}
run pilot_vector_z64_inj --z_inject all
run pilot_vector_z64_drop --act_drop 0.5
run pilot_vector_z64_inj_drop --z_inject all --act_drop 0.5
echo ALLDONE > runs/pilot_vector_new.done
