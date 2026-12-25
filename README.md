# icl-sim

Small-scale experiments on getting a robot policy to act from a demonstration or a text instruction, without generating a video. Inspired by Generalist AI's description of GEN-1.5 ("physical prompting"); this is an independent toy study, not a reproduction of their model.

Everything runs in simulation: Meta-World (MuJoCo) with state observations (36 numbers, goal position hidden) and 4-number actions. The policy is a 4.9M-parameter causal transformer.

## What was tested

1. **Does in-context imitation emerge from how training data is sampled?** Three regimes: `packed` (same-task episodes explicitly placed together), `bursty` (random contiguous spans of a stream where the same task repeats in bursts), `shuffled` (control).
2. **Can the demonstration be compressed to a small vector?** A demo encoder squeezes one demonstration into `z_dim` numbers; the policy acts from that vector alone (`--regime vector`).
3. **Can text replace the demonstration?** A ~617k-parameter text encoder, trained from scratch, maps an instruction to the same vector; the policy stays frozen.

## Results

Success rate on held-out goals in 15 training environments, 600 closed-loop rollouts per cell. "Wrong demo" is a demonstration of the same task with a different goal.

| Run | No prompt | Correct demo | Wrong demo |
|---|---|---|---|
| packed, full demo in context | 6.5% | 93.2% | 55.8% |
| bursty, seed 0 / seed 1 | 44.7% / 43.5% | 87.0% / 77.0% | 51.7% / 50.8% |
| shuffled, seed 0 / seed 1 | 43.7% / 46.8% | 43.2% / 44.8% | 43.0% / 44.2% |
| vector z64, prefix token only | 35.5% | 70.5% | 54.0% |
| vector z64, `--z_inject all --act_drop 0.5`, seed 0 / seed 1 | 25.0% / 29.0% | 96.8% / 95.3% | 58.8% / 58.8% |
| vector z16, same options | 30.7% | 95.8% | 58.2% |
| vector z4, same options | 22.8% | 96.5% | 59.7% |

Text instruction to vector to frozen policy (same held-out goals):

| Vector | Phrasing | Text | Text, wrong goal | Demo |
|---|---|---|---|---|
| z16 | seen templates | 94.3% | 59.0% | 95.8% |
| z16 | unseen templates | 90.3% | 56.5% | 95.8% |
| z4 | seen templates | 94.0% | 59.7% | 96.5% |
| z4 | unseen templates | 75.8% | 56.7% | 96.5% |

Main observations:

- Demo use emerges under bursty span sampling and not under shuffled sampling.
- A single prefix token is a weak way to condition the policy. Feeding the vector at every step, or hiding the policy's own past actions for half of training sequences, closes the gap to the full demonstration.
- Auxiliary next-observation prediction (raw or JEPA-style latent, `--aux obs|jepa`) gave no detectable benefit on state inputs.

## Limitations

- Held-out **environments** (5 unseen Meta-World tasks) are not solved by any method here (0-22%).
- State inputs, not camera images. Text instructions carry goal coordinates because the observation hides the goal.
- Mostly one training seed per configuration; `finetune10` numbers (n=60) are too noisy to rely on.
- The tasks need very little information (a task identity and one 3D position), which is why 4 numbers suffice.

## Layout

- `src/iclsim/` environment helpers, data streams, model, evaluation harness, text encoder
- `scripts/` data generation, `train.py`, `evaluate.py`, `train_text.py`, `evaluate_text.py`, `probe_vector.py`
- `runs/` launch scripts, training/evaluation logs and `eval.json` for every run reported above (weights not included)
- `tests/` `uv run pytest -q`

## Running

```
uv sync
uv run python scripts/generate_data.py      # expert episodes
uv run python scripts/generate_tasks.py     # train / held-out splits
uv run python scripts/train.py --regime vector --z_dim 16 --z_inject all --act_drop 0.5 --steps 30000 --out runs/my_run
uv run python scripts/evaluate.py --ckpt runs/my_run --out runs/my_run/eval.json --a 2 2 --b 20 2 --c 20 2
```

See `runs/*.sh` for the exact commands used. Device is chosen automatically (CUDA, then MPS, then CPU).
