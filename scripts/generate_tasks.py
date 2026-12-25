"""Generate the task dataset under data/tasks/ (+ manifest.json). usage: generate_tasks.py [--procs 16] [--quick]
Decoupled training envs (15): 100 train goals x 6 object starts, 20 held-out goals x 4 starts.
box-close, hand-insert: 20 goals x 4 starts, split heldout_env. bin-picking/door-lock/door-unlock and the 30 other
training envs reuse data/raw. Held-out goals never coincide with a training goal (checked)."""
import argparse, json, multiprocessing as mp, os, time, warnings
import numpy as np
from iclsim import mw, tasks as T

warnings.filterwarnings("ignore")
_ENVS = {}


def get_env(name, fresh=False):
    if fresh or name not in _ENVS:
        _ENVS[name] = mw.make_env(name)
    return _ENVS[name]


def gen_goal(args):
    """One goal with n successful object starts. Deterministic in (name, split, gi)."""
    name, split, gi, n = args
    odims = T.object_dims(name)
    for j in range(200):
        gvid = T.GOAL_BASE[split] + gi * 1000 + j
        env = get_env(name)
        gv = mw.set_variation(env, gvid).copy()
        eps = T.fresh_object_starts(env, name, gv, n, seed0=T.OBJ_BASE + gvid * 1000, max_tries=4 * n)
        if len(eps) == n:
            goals = {tuple(np.round(e["goal"], 6)) for e in eps}
            assert len(goals) == 1, (name, gvid, goals)  # same goal across starts
            return gi, gvid, eps
        get_env(name, fresh=True)
    raise RuntimeError(f"no feasible goal for {name} {split} {gi}")


def save_env(path, name, eps):
    L = np.array([e["length"] for e in eps], np.int64)
    np.savez_compressed(path, observation=np.concatenate([e["observation"] for e in eps]),
                        action=np.concatenate([e["action"] for e in eps]), start=np.concatenate([[0], np.cumsum(L)]),
                        length=L, goal=np.stack([e["goal"] for e in eps]), rand_vec=np.stack([e["rand_vec"] for e in eps]),
                        first_success=np.array([e["first_success"] for e in eps]), env_name=np.array(name))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=16); ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    out = T.DATA / "tasks"; out.mkdir(exist_ok=True, parents=True)
    plan = []  # (env, split, n_goals, n_starts)
    q = a.quick
    for e in T.DEC_TRAIN:
        plan += [(e, "train", 3 if q else 100, 6), (e, "heldout_goal", 2 if q else 20, 4)]
    for e in T.EVAL_ONLY_DECOUPLED:
        plan.append((e, "heldout_env", 2 if q else 20, 4))
    manifest, counts = [], {}
    t0 = time.time()
    with mp.Pool(a.procs) as pool:
        for name in T.DEC_TRAIN + T.EVAL_ONLY_DECOUPLED:
            eps, meta, keys = [], [], {}
            for (e, split, ng, ns) in [p for p in plan if p[0] == name]:
                for gi, gvid, es in pool.imap(gen_goal, [(e, split, g, ns) for g in range(ng)]):
                    tid = f"{e}:{ {'train': 'tr', 'heldout_goal': 'hg', 'heldout_env': 'he'}[split]}{gi:03d}"
                    for ep in es:
                        keys.setdefault(split, []).append(T.goal_key(ep["rand_vec"], T.object_dims(e)))
                        meta.append(dict(env=e, task=tid, split=split, file=f"data/tasks/{e}.npz", index=len(eps),
                                         goal_vid=int(gvid), rand_vec=ep["rand_vec"].tolist(), goal=ep["goal"].tolist()))
                        eps.append(ep)
            # held-out goals must differ from every training goal
            tr = np.array(keys.get("train", [np.zeros(1)]))
            for k in keys.get("heldout_goal", []):
                assert not (tr.shape[1:] == k.shape and np.isclose(tr, k).all(axis=1).any()), "held-out goal in train"
            save_env(out / f"{name}.npz", name, eps)
            manifest += meta
            print(f"{name:24} {len(eps):5d} episodes  {time.time()-t0:6.0f}s", flush=True)
    # reuse raw episodes
    for name in mw.ML45_TRAIN + T.RAW_EVAL_ENVS:
        d = np.load(T.DATA / "raw" / f"{name}.npz")
        if name in T.DEC_TRAIN:
            continue
        split = "heldout_env" if name in T.RAW_EVAL_ENVS else "train"
        env = mw.make_env(name)
        for i in range(len(d["length"])):
            vec = mw.set_variation(env, int(d["variation_id"][i])).copy()
            assert np.allclose(vec, d["rand_vec"][i], atol=1e-6)
            manifest.append(dict(env=name, task=name, split=split, file=f"data/raw/{name}.npz", index=i,
                                 goal_vid=-1, rand_vec=vec.tolist(), goal=d["goal"][i].tolist()))
    counts = {}
    for m in manifest:
        counts.setdefault(m["split"], {"episodes": 0, "tasks": set(), "envs": set()})
        c = counts[m["split"]]; c["episodes"] += 1; c["tasks"].add(m["task"]); c["envs"].add(m["env"])
    summary = {s: dict(episodes=c["episodes"], tasks=len(c["tasks"]), envs=len(c["envs"])) for s, c in counts.items()}
    (out / "manifest.json").write_text(json.dumps(dict(summary=summary, episodes=manifest)))
    print(json.dumps(summary, indent=1)); print(f"done in {time.time()-t0:.0f}s")
