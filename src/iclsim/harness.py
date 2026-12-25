"""Closed-loop evaluation harness: eval sets, lockstep batched rollouts, model/expert policies, Wilson intervals."""
import math
import numpy as np, torch
from iclsim import mw, tasks as T

MAX_STEPS = 200
TIERS = ("a", "b", "c")
TIER_NAME = {"a": "seen_goals", "b": "heldout_goals", "c": "heldout_envs"}


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h


# ---------------------------------------------------------------- eval sets (deterministic functions of the manifest)
def build_eval_set(manifest, tier, n_goals, n_starts, envs=None):
    """List of specs {tier, env, task, vec, demo (manifest idx), wrong (manifest idx or None)}.
    The start state (env, vec) of a spec does not depend on the condition or on any model/regime."""
    eps = manifest["episodes"]
    by = {}
    for i, m in enumerate(eps):
        by.setdefault((m["split"], m["env"]), {}).setdefault(m["task"], []).append(i)
    if tier == "a":
        split, env_list = "train", T.DEC_TRAIN + T.PLAIN_TRAIN
    elif tier == "b":
        split, env_list = "heldout_goal", T.DEC_TRAIN
    else:
        split, env_list = "heldout_env", T.HELDOUT_ENVS
    out = []
    for env in env_list:
        if envs and env not in envs:
            continue
        tk = by[(split, env)]
        names = sorted(tk)
        pick = names[:n_goals] if len(names) > 1 else names
        if tier == "a" and len(names) > n_goals:  # spread over the training goals
            pick = [names[int(i)] for i in np.linspace(0, len(names) - 1, n_goals)]
        for ti, tname in enumerate(pick):
            ids = tk[tname]
            others = tk[names[(names.index(tname) + 1) % len(names)]] if len(names) > 1 and env in T.DECOUPLED else None
            for k in range(min(n_starts, len(ids))):
                out.append(dict(tier=tier, env=env, task=tname, vec=eps[ids[k]]["rand_vec"], start_idx=ids[k],
                                demo=ids[(k + 1) % len(ids)], wrong=None if others is None else others[k % len(others)]))
    return out


# ---------------------------------------------------------------- rollouts
class EnvCache:
    def __init__(self):
        self.free = {}

    def get(self, name):
        l = self.free.setdefault(name, [])
        return l.pop() if l else mw.make_env(name)

    def put(self, name, env):
        self.free.setdefault(name, []).append(env)


def rollout_batch(specs, act_fn, pool, cache, condition, L=384, max_steps=MAX_STEPS, vector_fn=None):
    """Run specs in lockstep. condition: no_prompt | demo | wrong_demo (picks prompt episode from `pool`, indexed by
    manifest position). act_fn(ctxs) -> (n,4); ctx has raw obs (T,36), act (T,4) (last row dummy), goal, env, i.
    vector_fn (task-vector policies): vector_fn(prompts) -> (n,z_dim) is called once, the prompt is NOT put in the context
    (the live episode starts at position 0) and each ctx carries its vector as ctx["z"]. Prompts that are None get zeros.
    Returns list of dicts(success, steps, obs0)."""
    n = len(specs)
    envs = [cache.get(s["env"]) for s in specs]
    prompts = []
    for s in specs:
        j = None if condition == "no_prompt" else s["demo" if condition == "demo" else "wrong"]
        assert condition == "no_prompt" or j is not None
        prompts.append(None if j is None else pool.episode(j))
    zs = None if vector_fn is None else vector_fn(prompts)
    O, A, goals, P, T_ = [], [], [], [], []
    obs0 = []
    for env, s, pr in zip(envs, specs, prompts):
        mw.set_rand_vec(env, s["vec"])
        o, g = mw.reset(env)
        p = 0 if pr is None or vector_fn is not None else len(pr[0])
        ob = np.zeros((p + max_steps + 1, mw.OBS_DIM), np.float32); ac = np.zeros((p + max_steps + 1, mw.ACT_DIM), np.float32)
        if p:  # (never with vector_fn)
            ob[:p], ac[:p] = pr
        ob[p] = o
        O.append(ob); A.append(ac); goals.append(g); P.append(p); obs0.append(o.copy())
    done = np.zeros(n, bool); succ = np.zeros(n, bool); steps = np.zeros(n, int)
    for t in range(max_steps):
        live = [i for i in range(n) if not done[i]]
        if not live:
            break
        ctxs = []
        for i in live:
            end = P[i] + t + 1
            lo = max(0, end - L)
            ctxs.append(dict(obs=O[i][lo:end], act=A[i][lo:end], goal=goals[i], env=specs[i]["env"], i=i, **({} if zs is None else dict(z=zs[i]))))
        acts = act_fn(ctxs)
        for i, a in zip(live, acts):
            a = np.clip(np.asarray(a, np.float64), -1, 1)
            o, g, _, s_ok, _ = mw.step(envs[i], a)
            A[i][P[i] + t] = a; O[i][P[i] + t + 1] = o; goals[i] = g
            steps[i] = t + 1
            if s_ok:
                succ[i] = done[i] = True
    for env, s in zip(envs, specs):
        cache.put(s["env"], env)
    return [dict(success=bool(succ[i]), steps=int(steps[i]), obs0=obs0[i]) for i in range(n)]


def expert_act_fn():
    pols = {}

    def f(ctxs):
        out = []
        for c in ctxs:
            pol = pols.setdefault(c["env"], mw.expert(c["env"]))
            out.append(pol.get_action(np.concatenate([c["obs"][-1], c["goal"]])))
        return np.array(out)
    return f


def vector_fns(vm, mu, sd, device, chunk=64):
    """(vector_fn, act_fn) for a VectorModel. vector_fn encodes prompt episodes (None -> zero vector)."""
    mu_t, sd_t = torch.as_tensor(mu), torch.as_tensor(sd)

    @torch.no_grad()
    def vector_fn(prompts):
        z = np.zeros((len(prompts), vm.z_dim), np.float32)
        todo = [i for i, p in enumerate(prompts) if p is not None]
        for s in range(0, len(todo), chunk):
            ids = todo[s:s + chunk]
            Tm = max(len(prompts[i][0]) for i in ids)
            o = np.zeros((len(ids), Tm, mw.OBS_DIM), np.float32); a = np.zeros((len(ids), Tm, mw.ACT_DIM), np.float32)
            m = np.zeros((len(ids), Tm), bool)
            for b, i in enumerate(ids):
                n = len(prompts[i][0]); o[b, :n], a[b, :n], m[b, :n] = prompts[i][0], prompts[i][1], True
            ot = (torch.from_numpy(o) - mu_t) / sd_t
            z[ids] = vm.encode(ot.to(device), torch.from_numpy(a).to(device), torch.from_numpy(m).to(device)).cpu().numpy()
        return z

    @torch.no_grad()
    def act_fn(ctxs):
        out = []
        for s in range(0, len(ctxs), chunk):
            cs = ctxs[s:s + chunk]
            Tm = max(len(c["obs"]) for c in cs)
            o = np.zeros((len(cs), Tm, mw.OBS_DIM), np.float32); a = np.zeros((len(cs), Tm, mw.ACT_DIM), np.float32)
            for b, c in enumerate(cs):
                o[b, :len(c["obs"])] = c["obs"]; a[b, :len(c["act"])] = c["act"]
            ot = (torch.from_numpy(o) - mu_t) / sd_t
            z = torch.from_numpy(np.stack([c["z"] for c in cs]).astype(np.float32)).to(device)
            pred = vm.act(ot.to(device), torch.from_numpy(a).to(device), z).cpu().numpy()
            out += [pred[b, len(c["obs"]) - 1] for b, c in enumerate(cs)]
        return np.array(out)
    return vector_fn, act_fn


def model_act_fn(model, mu, sd, device, chunk=64):
    mu_t, sd_t = torch.as_tensor(mu), torch.as_tensor(sd)

    @torch.no_grad()
    def f(ctxs):
        out = []
        for s in range(0, len(ctxs), chunk):
            cs = ctxs[s:s + chunk]
            Tm = max(len(c["obs"]) for c in cs)
            o = np.zeros((len(cs), Tm, mw.OBS_DIM), np.float32); a = np.zeros((len(cs), Tm, mw.ACT_DIM), np.float32)
            for b, c in enumerate(cs):
                o[b, :len(c["obs"])] = c["obs"]; a[b, :len(c["act"])] = c["act"]
            ot = (torch.from_numpy(o) - mu_t) / sd_t
            pred = model(ot.to(device), torch.from_numpy(a).to(device)).cpu().numpy()
            out += [pred[b, len(c["obs"]) - 1] for b, c in enumerate(cs)]
        return np.array(out)
    return f
