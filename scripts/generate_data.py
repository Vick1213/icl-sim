"""Save successful scripted-expert episodes: one compressed .npz per environment in data/raw/.
usage: generate_data.py [--n 200] [--noise 0.05] [--tail 10] [--envs a-v3 b-v3] [--out data/raw]

File layout (N = total steps over episodes, E = episodes; episode e is steps start[e]:start[e+1]):
  observation (N,36) f32  learner-visible obs, goal slot NOT included     action (N,4) f32
  reward (N,) f32         success (N,) bool (per-step info['success'])
  start (E+1,) i64        length (E,) i64       first_success (E,) i64 (step index of first success)
  variation_id (E,) i64   seed (E,) i64         ep_success (E,) bool (True: only successful episodes are kept)
  goal (E,3) f32          rand_vec (E,D) f32    env_name () str       noise () f32        tail () i64
Episode e is regenerable with make_env(name); set_variation(env, variation_id[e]) (noise draws use seed[e])."""
import argparse, os, time, warnings
import numpy as np
from iclsim import mw

warnings.filterwarnings("ignore")
VID0 = 100_000  # data variations; eval_experts uses 5000.. so splits never overlap


def generate(name, n, noise, tail, max_attempts=None):
    env = mw.make_env(name)
    eps, attempts = [], 0
    while len(eps) < n and attempts < (max_attempts or 2 * n):
        vid = VID0 + attempts; attempts += 1
        r = mw.rollout(env, name, vid, seed=vid, noise=noise, tail=tail)
        if r["first_success"] >= 0:
            r.update(vid=vid, rand_vec=env._last_rand_vec.copy()); eps.append(r)
    return eps, attempts


def save(path, name, eps, noise, tail):
    L = np.array([e["length"] for e in eps], np.int64)
    np.savez_compressed(
        path,
        observation=np.concatenate([e["observation"] for e in eps]), action=np.concatenate([e["action"] for e in eps]),
        reward=np.concatenate([e["reward"] for e in eps]), success=np.concatenate([e["success"] for e in eps]),
        start=np.concatenate([[0], np.cumsum(L)]), length=L,
        first_success=np.array([e["first_success"] for e in eps], np.int64),
        variation_id=np.array([e["vid"] for e in eps], np.int64), seed=np.array([e["vid"] for e in eps], np.int64),
        ep_success=np.ones(len(eps), bool), goal=np.stack([e["goal"] for e in eps]),
        rand_vec=np.stack([e["rand_vec"] for e in eps]).astype(np.float32),
        env_name=np.array(name), noise=np.float32(noise), tail=np.int64(tail))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200); ap.add_argument("--noise", type=float, default=0.05)
    ap.add_argument("--tail", type=int, default=10); ap.add_argument("--envs", nargs="*", default=mw.ENV_NAMES)
    ap.add_argument("--out", default="data/raw")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    total_bytes = total_eps = total_steps = 0
    print(f"{'env':30}{'episodes':>9}{'attempts':>9}{'steps':>8}{'MB':>7}{'s':>6}")
    for name in a.envs:
        t0 = time.time()
        eps, att = generate(name, a.n, a.noise, a.tail)
        path = os.path.join(a.out, f"{name}.npz"); save(path, name, eps, a.noise, a.tail)
        mb = os.path.getsize(path); steps = sum(e["length"] for e in eps)
        total_bytes += mb; total_eps += len(eps); total_steps += steps
        print(f"{name:30}{len(eps):>9}{att:>9}{steps:>8}{mb/1e6:>7.2f}{time.time()-t0:>6.0f}", flush=True)
    print(f"TOTAL episodes {total_eps}, steps {total_steps}, size {total_bytes/1e6:.1f} MB")
