"""usage: evaluate.py --ckpt runs/pilot_bursty --out runs/pilot_bursty/eval.json
          [--policy expert] [--a 1 2] [--b 5 2] [--c 2 2] [--ft 6]     (goals, starts per env for each tier)
Conditions: no_prompt, demo, wrong_demo (decoupled envs only), finetune10 (subset, tiers b and c)."""
import argparse, json, sys, time, warnings, pathlib
import numpy as np, torch
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from iclsim import mw, tasks as T, harness as H
from iclsim.model import Policy, VectorModel

warnings.filterwarnings("ignore")
FT_BASE = 20_000_000


def finetune_demos(spec, manifest, pool, k=10):
    """k expert demonstrations of the spec's task, none starting at the eval start."""
    env_name = spec["env"]
    if env_name in T.DECOUPLED:  # only 4-6 stored episodes per goal: make fresh ones with the same goal
        env = mw.make_env(env_name)
        key = sum(map(ord, spec["task"])) * 1000
        eps = T.fresh_object_starts(env, env_name, np.array(spec["vec"]), k, seed0=FT_BASE + key, exclude=[np.array(spec["vec"])])
        assert len(eps) == k, "could not make enough demos"
        return np.concatenate([e["observation"] for e in eps]), np.concatenate([e["action"] for e in eps])
    ids = [i for i, m in enumerate(manifest["episodes"]) if m["task"] == spec["task"] and i != spec["start_idx"]][:k]
    parts = [pool.episode(i) for i in ids]
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


def finetune(base_sd, demos, mu, sd, dev, L, steps=10, batch=8, seed=0):
    import train as TR
    model = Policy(L=L).to(dev); model.load_state_dict(base_sd)
    opt = TR.make_opt(model)  # same AdamW settings as pretraining, constant peak lr, no tuning
    for g in opt.param_groups:
        g["lr"] = TR.OPT["lr"]
    obs = torch.from_numpy((demos[0] - mu) / sd).to(dev); act = torch.from_numpy(demos[1]).to(dev)
    rng = np.random.default_rng(seed)
    Lw = min(L, len(obs))
    for _ in range(steps):
        idx = torch.from_numpy(np.stack([np.arange(o, o + Lw) for o in rng.integers(0, len(obs) - Lw + 1, batch)])).to(dev)
        loss = (model(obs[idx], act[idx]) - act[idx]).abs().mean()
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), TR.OPT["clip"]); opt.step()
    model.eval()
    return model


def run_conditions(specs, conds, act_fn, pool, cache, L, rows, obs0_ref, vector_fn=None):
    for cond in conds:
        sp = [s for s in specs if cond != "wrong_demo" or s["wrong"] is not None]
        res = []
        for c in range(0, len(sp), 64):
            res += H.rollout_batch(sp[c:c + 64], act_fn, pool, cache, cond, L=L, vector_fn=vector_fn)
        for s, r in zip(sp, res):
            key = (s["tier"], s["env"], s["task"], s["start_idx"])
            if key in obs0_ref:
                assert np.array_equal(obs0_ref[key], r["obs0"]), "start state differs across conditions"
            obs0_ref[key] = r["obs0"]
            rows.append(dict(tier=s["tier"], condition=cond, env=s["env"], task=s["task"], start_idx=s["start_idx"],
                             success=r["success"], steps=r["steps"]))


def summarise(rows):
    out = {}
    for tier in H.TIERS:
        for cond in ("no_prompt", "demo", "wrong_demo", "finetune10"):
            r = [x for x in rows if x["tier"] == tier and x["condition"] == cond]
            if not r:
                continue
            k, n = sum(x["success"] for x in r), len(r)
            p, lo, hi = H.wilson(k, n)
            envs = {}
            for e in sorted({x["env"] for x in r}):
                re_ = [x for x in r if x["env"] == e]
                envs[e] = dict(k=sum(x["success"] for x in re_), n=len(re_))
            out[f"{tier}/{cond}"] = dict(k=k, n=n, rate=p, lo=lo, hi=hi, per_env=envs)
    return out


def print_table(summ):
    print(f"\n{'tier':16}{'condition':13}{'succ':>7}{'n':>6}   Wilson 95%")
    for key, v in summ.items():
        tier, cond = key.split("/")
        print(f"{H.TIER_NAME[tier]:16}{cond:13}{v['rate']:>7.3f}{v['n']:>6}   [{v['lo']:.3f}, {v['hi']:.3f}]")
    for tier in H.TIERS:
        conds = [c for c in ("no_prompt", "demo", "wrong_demo", "finetune10") if f"{tier}/{c}" in summ]
        if not conds:
            continue
        envs = sorted({e for c in conds for e in summ[f"{tier}/{c}"]["per_env"]})
        print(f"\nper-environment, tier {tier} ({H.TIER_NAME[tier]}): successes/episodes")
        print(f"{'env':30}" + "".join(f"{c:>12}" for c in conds))
        for e in envs:
            cells = []
            for c in conds:
                d = summ[f"{tier}/{c}"]["per_env"].get(e)
                cells.append(f"{d['k']}/{d['n']}" if d else "-")
            print(f"{e:30}" + "".join(f"{x:>12}" for x in cells))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt"); ap.add_argument("--out", required=True); ap.add_argument("--policy", default="model")
    for t, d in (("a", (1, 2)), ("b", (5, 2)), ("c", (2, 2))):
        ap.add_argument(f"--{t}", type=int, nargs=2, default=d)
    ap.add_argument("--ft", type=int, default=6, help="finetune10 tasks per tier b / c")
    ap.add_argument("--device", default=None, help="cuda / mps / cpu; default: cuda if available, else mps, else cpu")
    a = ap.parse_args()
    t0 = time.time()
    man = T.load_manifest()
    pool = T.load_pool(("train", "heldout_goal", "heldout_env"), man)  # same order as man['episodes']
    L, dev = 384, torch.device("cpu")
    base_sd, vector_fn = None, None
    if a.policy == "model":
        import train as TR
        ck = torch.load(f"{a.ckpt}/ckpt.pt", weights_only=False, map_location="cpu")
        dev = TR.get_device(a.device); L = ck["L"]
        mu, sd = ck["mu"], ck["sd"]
        if ck.get("z_dim") is not None:  # task-vector checkpoint: encode the prompt once, act from the vector
            vm = VectorModel.from_ckpt(ck).to(dev).eval()
            vector_fn, act_fn = H.vector_fns(vm, mu, sd, dev)
            a.ft = 0  # finetune10 skipped for vector checkpoints
        else:
            model = Policy(L=L).to(dev); model.load_state_dict(ck["model"]); model.eval()
            base_sd = {k: v.clone() for k, v in ck["model"].items()}
            act_fn = H.model_act_fn(model, mu, sd, dev)
    else:
        act_fn = H.expert_act_fn()
    cache, rows, ref = H.EnvCache(), [], {}
    sets = {t: H.build_eval_set(man, t, *getattr(a, t)) for t in H.TIERS}
    print({t: len(s) for t, s in sets.items()}, "eval episodes per condition", flush=True)
    for t in H.TIERS:
        run_conditions(sets[t], ("no_prompt", "demo", "wrong_demo"), act_fn, pool, cache, L, rows, ref, vector_fn)
        print(f"tier {t} done {time.time()-t0:.0f}s", flush=True)
    if a.policy == "model" and a.ft:
        for t in ("b", "c"):
            tasks_ = sorted({s["task"] for s in sets[t]}); step = max(1, len(tasks_) // a.ft)
            for tk in tasks_[::step][:a.ft]:
                sp = [s for s in sets[t] if s["task"] == tk]
                m = finetune(base_sd, finetune_demos(sp[0], man, pool), mu, sd, dev, L)
                run_conditions(sp, ("no_prompt",), H.model_act_fn(m, mu, sd, dev), pool, cache, L, rows, {})
                rows[-len(sp):] = [dict(r, condition="finetune10") for r in rows[-len(sp):]]
            print(f"finetune tier {t} done {time.time()-t0:.0f}s", flush=True)
    summ = summarise(rows)
    json.dump(dict(args=vars(a), seconds=time.time() - t0, summary=summ, episodes=rows), open(a.out, "w"), indent=1)
    print_table(summ)
    print(f"\ntotal eval time {time.time()-t0:.0f}s, rollouts {len(rows)}")
