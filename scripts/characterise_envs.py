"""Empirically characterise Meta-World v3: obs/action layout, goal visibility, variations, reproducibility.
Writes data/characterisation.json and prints a summary."""
import json, signal, warnings
import numpy as np
import metaworld
from iclsim import mw

warnings.filterwarnings("ignore")


class Hang(Exception):
    pass


def _alarm(*_):
    raise Hang


signal.signal(signal.SIGALRM, _alarm)


def slots(name):
    """Name -> index range of each observation slot, read from the env's own scripted policy parser."""
    d = mw.expert(name)._parse_obs(np.arange(39.0))
    out = {}
    for k, v in d.items():
        v = np.atleast_1d(v).astype(int)
        out[k] = f"{v[0]}:{v[-1]+1}" if len(v) > 1 else str(v[0])
    return out


def obj_goal(env, vec):
    """Reset with a frozen rand_vec; return (object-slot positions, goal). Raises Hang if reset loops forever."""
    mw.set_rand_vec(env, vec)
    signal.alarm(3)
    try:
        o, g = mw.reset(env)
    finally:
        signal.alarm(0)
    return np.concatenate([o[4:7], o[11:14]]), g


def effects(env, vec_a, vec_b, tol=1e-6):
    """Which rand_vec dims move the object / the goal: replace one dim of A by B's value and diff."""
    o0, g0 = obj_goal(env, vec_a)
    eff = []
    for i in range(len(vec_a)):
        v = vec_a.copy(); v[i] = vec_b[i]
        if abs(v[i] - vec_a[i]) < 1e-9:
            eff.append("same"); continue
        try:
            o, g = obj_goal(env, v)
        except Hang:
            eff.append("hang"); continue
        ch_o, ch_g = np.abs(o - o0).max() > tol, np.abs(g - g0).max() > tol
        eff.append("both" if ch_o and ch_g else "obj" if ch_o else "goal" if ch_g else "none")
    return eff


def main():
    ml45 = metaworld.ML45(seed=0)
    ml45b = metaworld.ML45(seed=0)
    mt50 = metaworld.MT50(seed=0)
    res = {"ML45_train": mw.ML45_TRAIN, "ML45_test": mw.ML45_TEST, "ML10_train": mw.ML10_TRAIN,
           "ML10_test": mw.ML10_TEST, "envs": {}}
    hidden_checks = []
    for name in mw.ENV_NAMES:
        env = mw.make_env(name)
        r = {"max_path_length": env.max_path_length, "action_dim": int(env.action_space.shape[0]),
             "obs_dim_goal_visible": 39, "obs_dim_learner": 36, "slots": slots(name),
             "n_objects": len(env._get_pos_objects()) // 3}
        in_ml = "train" if name in ml45.train_classes else "test"
        bench = ml45
        # --- goal hidden in ML? Build the env exactly as the ML benchmark does and look at obs[36:39].
        cls = (bench.train_classes if in_ml == "train" else bench.test_classes)[name]
        tasks = [t for t in (bench.train_tasks if in_ml == "train" else bench.test_tasks) if t.env_name == name]
        e_ml = cls(reward_function_version="v2"); e_ml.set_task(tasks[0]); e_ml.reset()
        obs_ml, *_ = e_ml.step(np.zeros(4))
        mt_cls = mt50.train_classes[name]
        mt_tasks = [t for t in mt50.train_tasks if t.env_name == name]
        e_mt = mt_cls(reward_function_version="v2"); e_mt.set_task(mt_tasks[0]); e_mt.reset()
        obs_mt, *_ = e_mt.step(np.zeros(4))
        r["goal_slot_ML"] = obs_ml[36:].tolist(); r["goal_slot_MT"] = np.round(obs_mt[36:], 3).tolist()
        r["goal_hidden_in_ML"] = bool(np.all(obs_ml[36:] == 0) and np.any(obs_mt[36:] != 0))
        r["n_benchmark_tasks"] = len(tasks)
        r["benchmark_tasks_reproducible_with_seed"] = bool(all(
            a.data == b.data for a, b in zip(tasks, [t for t in (ml45b.train_tasks + ml45b.test_tasks) if t.env_name == name])))
        # --- variations
        space = env._random_reset_space
        r["rand_vec_dim"] = int(space.low.size)
        r["rand_vec_low"] = np.round(space.low, 3).tolist(); r["rand_vec_high"] = np.round(space.high, 3).tolist()
        va, vb = mw.set_variation(env, 0), mw.set_variation(env, 1)
        va, vb = va.copy(), vb.copy()
        eff = effects(env, va, vb)
        # fall back to a third vector for dims that were identical between 0 and 1
        vc = mw.set_variation(env, 2).copy()
        eff = [e if e != "same" else effects(env, va, vc)[i] for i, e in enumerate(eff)] if "same" in eff else eff
        r["dim_effects"] = eff
        # --- do whole variations change obj / goal?
        objs, goals = [], []
        for v in range(10):
            vec = mw.set_variation(env, v); o, g = obj_goal(env, vec); objs.append(o); goals.append(g)
        r["object_varies"] = bool(np.ptp(objs, axis=0).max() > 1e-6); r["goal_varies"] = bool(np.ptp(goals, axis=0).max() > 1e-6)
        r["object_range_xyz"] = np.round(np.ptp(np.array(objs)[:, :3], axis=0), 3).tolist()
        r["goal_range_xyz"] = np.round(np.ptp(goals, axis=0), 3).tolist()
        # --- decoupling: C = A with only the "obj-only" dims taken from B -> same goal, different object start?
        odims = [i for i, e in enumerate(eff) if e == "obj"]
        gdims = [i for i, e in enumerate(eff) if e == "goal"]
        dec = {"obj_only_dims": odims, "goal_only_dims": gdims, "ok": False}
        if odims and r["goal_varies"]:
            trials = []
            for k in range(5):
                A = mw.set_variation(env, 2 * k).copy(); B = mw.set_variation(env, 2 * k + 1).copy()
                C = A.copy(); C[odims] = B[odims]
                try:
                    (oa, ga), (oc, gc) = obj_goal(env, A), obj_goal(env, C)
                except Hang:
                    trials.append({"hang": True}); continue
                ra = mw.rollout(env, name, 0, k, vec=A); rc = mw.rollout(env, name, 0, k, vec=C)
                trials.append({"goal_shift": float(np.abs(ga - gc).max()), "obj_shift": float(np.abs(oa - oc)[:3].max()),
                               "expert_ok_A": ra["first_success"] >= 0, "expert_ok_C": rc["first_success"] >= 0})
            good = [t for t in trials if not t.get("hang") and t["goal_shift"] < 1e-6 and t["obj_shift"] > 1e-3]
            dec["trials"] = trials; dec["n_valid_pairs"] = len(good)
            dec["ok"] = len(good) >= 3 and all(t["expert_ok_C"] for t in good)
        r["decouple"] = dec
        # --- reproducible reset: fresh env, same variation id => identical obs and identical trajectory under same actions
        diffs = []
        for vid in (0, 7):
            trajs = []
            for _ in range(2):
                e2 = mw.make_env(name); mw.set_variation(e2, vid); o, g = mw.reset(e2)
                rng = np.random.default_rng(0); tr = [o]
                for _ in range(20):
                    o, g, *_ = mw.step(e2, rng.uniform(-1, 1, 4)); tr.append(o)
                trajs.append(np.array(tr))
            diffs.append(float(np.abs(trajs[0] - trajs[1]).max()))
        r["repro_max_abs_diff"] = max(diffs)
        # --- does a Meta-World benchmark task equal my set_rand_vec route?  (compare ML reset obs and the env's true goal)
        e3 = mw.make_env(name); mw.set_rand_vec(e3, pickle_vec(tasks[0])); o_mine, g_mine = mw.reset(e3)
        o_ml0 = e_ml.reset()[0]; g_ml0 = np.array(e_ml._get_pos_goal())
        r["benchmark_task_matches_set_rand_vec"] = bool(np.abs(o_mine - o_ml0[:36]).max() < 1e-9 and np.abs(g_mine - g_ml0).max() < 1e-9)
        res["envs"][name] = {"split": f"ML45_{in_ml}", **r}
    json.dump(res, open("data/characterisation.json", "w"), indent=1)
    summarise(res)


def pickle_vec(task):
    import pickle
    return pickle.loads(task.data)["rand_vec"]


def summarise(res):
    print("ML10 train:", res["ML10_train"]); print("ML10 test :", res["ML10_test"])
    print("ML45 train:", res["ML45_train"]); print("ML45 test :", res["ML45_test"])
    E = res["envs"]
    print("\nobs 39 (36 learner-visible + 3 goal), action 4; horizons:", sorted({e['max_path_length'] for e in E.values()}))
    print("goal hidden in ML for all 50:", all(e["goal_hidden_in_ML"] for e in E.values()),
          "| benchmark tasks per env:", sorted({e['n_benchmark_tasks'] for e in E.values()}),
          "| seed-reproducible:", all(e["benchmark_tasks_reproducible_with_seed"] for e in E.values()))
    print("benchmark task == set_rand_vec route, all envs:", all(e["benchmark_task_matches_set_rand_vec"] for e in E.values()))
    print("max repro diff over all envs:", max(e["repro_max_abs_diff"] for e in E.values()))
    print("slots (pick-place-v3):", E["pick-place-v3"]["slots"])
    print(f"\n{'env':28}{'#obj':>5}{'rv':>3} {'obj_var':>7}{'goal_var':>9} {'decouple':>9}  dim_effects")
    for n, e in E.items():
        print(f"{n:28}{e['n_objects']:>5}{e['rand_vec_dim']:>3} {str(e['object_varies']):>7}{str(e['goal_varies']):>9} "
              f"{str(e['decouple']['ok']) if e['goal_varies'] else 'goalfixed':>9}  {','.join(e['dim_effects'])}")


if __name__ == "__main__":
    main()
