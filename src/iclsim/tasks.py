"""Task definitions, goal/object-start composition, and loading of the task dataset (data/tasks + data/raw).

A task is (env, goal) for the decoupled envs and just env for all others. For a decoupled env a reset vector is
split into "object dims" (move only the object; from data/characterisation.json) and everything else (the task's
goal part). An episode of a task = the task's vector with the object dims replaced by a fresh object start.
"""
import json, pathlib, signal
import numpy as np
from iclsim import mw

ROOT = pathlib.Path(__file__).parents[2]
DATA = ROOT / "data"

DECOUPLED = ["basketball-v3", "box-close-v3", "coffee-pull-v3", "coffee-push-v3", "hand-insert-v3", "pick-place-v3",
             "pick-place-wall-v3", "peg-insert-side-v3", "soccer-v3", "stick-push-v3", "push-v3", "push-wall-v3",
             "push-back-v3", "reach-v3", "reach-wall-v3", "shelf-place-v3", "sweep-v3"]
HELDOUT_ENVS = list(mw.ML45_TEST)  # never trained on
EVAL_ONLY_DECOUPLED = ["box-close-v3", "hand-insert-v3"]
DEC_TRAIN = [e for e in DECOUPLED if e not in EVAL_ONLY_DECOUPLED]          # 15
PLAIN_TRAIN = [e for e in mw.ML45_TRAIN if e not in DEC_TRAIN]                # 30 (includes stick-pull)
RAW_EVAL_ENVS = ["bin-picking-v3", "door-lock-v3", "door-unlock-v3"]
assert len(DEC_TRAIN) == 15 and len(PLAIN_TRAIN) == 30
for e in HELDOUT_ENVS:
    assert e not in DEC_TRAIN and e not in PLAIN_TRAIN

# vid ranges: raw data uses 100000+, eval_experts 5000+
GOAL_BASE = {"train": 1_000_000, "heldout_goal": 2_000_000, "heldout_env": 3_000_000}
OBJ_BASE = 10_000_000


class Hang(Exception):
    pass


def _alarm(*_):
    raise Hang


def object_dims(name):
    c = json.loads((DATA / "characterisation.json").read_text())["envs"][name]["decouple"]
    return list(c["obj_only_dims"])


def compose(goal_vec, obj_vec, odims):
    v = np.array(goal_vec, np.float64).copy()
    v[odims] = np.asarray(obj_vec, np.float64)[odims]
    return v


def goal_key(vec, odims):
    """The goal part of a reset vector (everything except the object dims)."""
    keep = [i for i in range(len(vec)) if i not in odims]
    return np.asarray(vec, np.float64)[keep]


def try_reset(env, vec, secs=3):
    """True if a reset with this vector terminates (some object/goal combos make reset loop forever)."""
    signal.signal(signal.SIGALRM, _alarm)
    mw.set_rand_vec(env, vec)
    signal.alarm(secs)
    try:
        mw.reset(env)
        return True
    except Hang:
        return False
    finally:
        signal.alarm(0)


def expert_episode(env, name, vec, seed, noise=0.05, tail=10):
    """Noisy expert episode from an explicit reset vector, or None if unreachable / unsuccessful."""
    if not try_reset(env, vec):
        return None
    r = mw.rollout(env, name, 0, seed, noise=noise, tail=tail, vec=vec)
    if r["first_success"] < 0:
        return None
    r["rand_vec"] = np.asarray(vec, np.float64).copy()
    return r


def fresh_object_starts(env, name, goal_vec, n, seed0, exclude=(), max_tries=60):
    """Yield up to n successful episodes sharing goal_vec's goal, with distinct fresh object starts."""
    odims = object_dims(name)
    out, k = [], 0
    while len(out) < n and k < max_tries:
        vid = seed0 + k; k += 1
        ov = mw.set_variation(env, vid).copy()
        vec = compose(goal_vec, ov, odims)
        if any(np.allclose(vec, x) for x in exclude):
            continue
        ep = expert_episode(env, name, vec, seed=vid)
        if ep is not None:
            out.append(ep)
    return out


# ---------------------------------------------------------------- dataset loading
class Pool:
    """Episodes in memory. obs (N,36) act (N,4); episode e = steps start[e]:start[e+1]."""

    def __init__(self, meta, obs, act, start):
        self.meta, self.obs, self.act, self.start = meta, obs, act, start
        self.length = np.diff(start)
        self.env = [m["env"] for m in meta]
        tasks = sorted({m["task"] for m in meta})
        self.task_names = tasks
        tid = {t: i for i, t in enumerate(tasks)}
        self.task = np.array([tid[m["task"]] for m in meta], np.int64)

    def __len__(self):
        return len(self.meta)

    def episode(self, e):
        s, t = self.start[e], self.start[e + 1]
        return self.obs[s:t], self.act[s:t]


def load_manifest():
    return json.loads((DATA / "tasks" / "manifest.json").read_text())


def load_pool(splits=("train",), manifest=None):
    man = manifest or load_manifest()
    eps = [m for m in man["episodes"] if m["split"] in splits]
    cache, O, A, start = {}, [], [], [0]
    for m in eps:
        f = m["file"]
        if f not in cache:
            z = np.load(ROOT / f)  # NpzFile re-decompresses on every access: read the arrays once
            cache[f] = dict(start=z["start"], observation=z["observation"], action=z["action"])
        d = cache[f]
        s, t = d["start"][m["index"]], d["start"][m["index"] + 1]
        O.append(d["observation"][s:t]); A.append(d["action"][s:t]); start.append(start[-1] + int(t - s))
    return Pool(eps, np.concatenate(O), np.concatenate(A), np.array(start, np.int64))
