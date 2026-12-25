"""Drive the evaluation harness with the scripted expert instead of a model.
(1) all 50 envs x 20 variations (5000..5019, same as eval_experts.py) vs data/expert_eval_noise0.0.json
(2) the real eval sets (tiers a,b,c) through all three prompt conditions: start states must match and rates agree."""
import json, sys, warnings
import numpy as np
from iclsim import mw, tasks as T, harness as H

warnings.filterwarnings("ignore")
known = json.load(open(T.DATA / "expert_eval_noise0.0.json"))
cache = H.EnvCache()
print(f"{'env':30}{'harness':>8}{'known':>7}")
hr, kr = [], []
for n in mw.ENV_NAMES:
    env = mw.make_env(n)
    specs = [dict(env=n, vec=mw.set_variation(env, 5000 + k).copy()) for k in range(20)]
    res = H.rollout_batch(specs, H.expert_act_fn(), None, cache, "no_prompt")
    r = np.mean([x["success"] for x in res]); hr.append(r); kr.append(known[n]["success_rate"])
    print(f"{n:30}{r:>8.2f}{kr[-1]:>7.2f}", flush=True)
print(f"mean harness {np.mean(hr):.3f} vs known {np.mean(kr):.3f}; max |diff| {np.max(np.abs(np.array(hr)-kr)):.2f}")
man = T.load_manifest()
pool = T.load_pool(("train", "heldout_goal", "heldout_env"), man)
for tier, size in (("a", (1, 2)), ("b", (5, 2)), ("c", (2, 2))):
    specs = H.build_eval_set(man, tier, *size)
    out, o0 = {}, {}
    for cond in ("no_prompt", "demo", "wrong_demo"):
        sp = [s for s in specs if cond != "wrong_demo" or s["wrong"] is not None]
        res = []
        for c in range(0, len(sp), 64):
            res += H.rollout_batch(sp[c:c + 64], H.expert_act_fn(), pool, cache, cond)
        out[cond] = (np.mean([r["success"] for r in res]), len(res)); o0[cond] = np.array([r["obs0"] for r in res])
    same = np.array_equal(o0["no_prompt"][:len(o0["demo"])], o0["demo"])
    print(f"tier {tier}: " + ", ".join(f"{c} {v[0]:.3f} (n={v[1]})" for c, v in out.items()) + f" | start states identical across conditions: {same}", flush=True)
