"""Thin helpers around Meta-World v3: variations, reproducible reset, expert rollouts.

Observation layout (39 floats, goal-visible form; Meta-World ML benchmarks zero the last 3):
  0:3 hand xyz | 3 gripper opening | 4:7 obj1 xyz | 7:11 obj1 quat | 11:18 obj2 xyz+quat / zeros
  18:36 the same 18 values from the previous step | 36:39 goal xyz (zeros in the ML benchmarks)
We keep the 36 "learner-visible" floats as `obs` and the goal separately, so the goal can never leak by accident.
"""
import numpy as np
from metaworld.env_dict import ALL_V3_ENVIRONMENTS, ML10_V3, ML45_V3
from metaworld.policies import ENV_POLICY_MAP

ENV_NAMES = list(ALL_V3_ENVIRONMENTS)
ML10_TRAIN, ML10_TEST = list(ML10_V3["train"]), list(ML10_V3["test"])
ML45_TRAIN, ML45_TEST = list(ML45_V3["train"]), list(ML45_V3["test"])
OBS_DIM, ACT_DIM = 36, 4


def make_env(name):
    """Bare env with the goal slot visible (obs is 39-d); variation must be set before stepping."""
    env = ALL_V3_ENVIRONMENTS[name](reward_function_version="v2")
    env._partially_observable = False
    env.__dict__.pop("sawyer_observation_space", None)  # cached with goal clipped to 0; force recompute
    env._set_task_called = True
    return env


def set_variation(env, vid):
    """Sample the variation `vid` (any int >= 0) from the env's reset space and freeze it. Returns rand_vec."""
    env._freeze_rand_vec, env.seeded_rand_vec = False, True
    env.seed(int(vid))
    env.reset()
    return set_rand_vec(env, env._last_rand_vec)


def set_rand_vec(env, vec):
    """Freeze an explicit rand_vec (concatenated object/goal reset parameters; layout differs per env)."""
    env._freeze_rand_vec = True
    env._last_rand_vec = np.array(vec, dtype=np.float64)
    return env._last_rand_vec.copy()


def reset(env):
    """Deterministic reset for the frozen variation. Returns (obs36, goal3)."""
    obs, _ = env.reset()
    return obs[:36].copy(), obs[36:].copy()


def step(env, action):
    obs, r, _, trunc, info = env.step(np.clip(action, -1, 1))
    return obs[:36].copy(), obs[36:].copy(), float(r), bool(info["success"]), trunc


def expert(name):
    return ENV_POLICY_MAP[name]()


def rollout(env, name, vid, seed, noise=0.0, tail=10, max_steps=None, vec=None):
    """Run the scripted expert on variation `vid`. Gaussian action noise (std `noise`) uses `seed`.
    The episode is cut `tail` steps after first success. Pass `vec` to use an explicit rand_vec instead of variation `vid`. Returns dict of arrays + metadata."""
    rng = np.random.default_rng(seed)
    pol = expert(name)
    if vec is None:
        set_variation(env, vid)
    else:
        set_rand_vec(env, vec)
    obs, goal = reset(env)
    O, A, R, S = [obs], [], [], []
    first = None
    for t in range(max_steps or env.max_path_length):
        full = np.concatenate([O[-1], goal])
        a = np.asarray(pol.get_action(full), dtype=np.float64)
        a = np.clip(a + noise * rng.standard_normal(4), -1, 1)
        obs, goal, r, succ, trunc = step(env, a)
        A.append(a); R.append(r); S.append(succ); O.append(obs)
        if succ and first is None:
            first = t
        if trunc or (first is not None and t - first >= tail):
            break
    # O has T+1 entries; observation[t] is the obs the action[t] was taken from.
    return dict(observation=np.array(O[:-1], np.float32), action=np.array(A, np.float32),
                reward=np.array(R, np.float32), success=np.array(S, bool), goal=goal.astype(np.float32),
                first_success=-1 if first is None else first, length=len(A))
