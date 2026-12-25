"""Run each env's built-in scripted expert for N episodes on different variations.
usage: eval_experts.py [--noise 0.0] [--episodes 20]"""
import argparse, json, time, warnings
import numpy as np
from iclsim import mw

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--noise", type=float, default=0.0, help="std of Gaussian noise added to every action")
ap.add_argument("--episodes", type=int, default=20)
args = ap.parse_args()

out = {}
print(f"action noise std = {args.noise}, {args.episodes} episodes/env (variations 5000..), stop at first success")
print(f"{'env':30}{'succ':>6}{'mean steps':>11}{'sim steps/s':>12}")
for name in mw.ENV_NAMES:
    env = mw.make_env(name)
    t0, steps, firsts = time.time(), 0, []
    for k in range(args.episodes):
        r = mw.rollout(env, name, 5000 + k, seed=k, noise=args.noise, tail=0)
        steps += r["length"]; firsts.append(r["first_success"])
    sps = steps / (time.time() - t0)
    ok = [f + 1 for f in firsts if f >= 0]
    out[name] = dict(success_rate=len(ok) / args.episodes, mean_steps_to_success=float(np.mean(ok)) if ok else None, sim_steps_per_s=sps)
    print(f"{name:30}{out[name]['success_rate']:>6.2f}{(np.mean(ok) if ok else float('nan')):>11.1f}{sps:>12.0f}", flush=True)
rates = np.array([v["success_rate"] for v in out.values()])
print(f"mean success {rates.mean():.3f}; envs >=0.9: {(rates>=0.9).sum()}/50; envs <0.5: {[n for n,v in out.items() if v['success_rate']<0.5]}")
print(f"overall sim steps/s: {np.mean([v['sim_steps_per_s'] for v in out.values()]):.0f}")
json.dump(out, open(f"data/expert_eval_noise{args.noise}.json", "w"), indent=1)
