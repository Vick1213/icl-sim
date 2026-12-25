"""usage: compute_accounting.py --full runs/full_packed_s0 --vector runs/pilot_vector_z64 --out runs/pilot_compute.json [--n 100] [--device mps]
The first n tier-b (held-out goal) eval specs, `demo` condition, run one rollout at a time (batch 1) with each method.
Per control step: context tokens (obs + act tokens the model is given, plus the task token for the vector method) and model
wall-clock (input assembly + host->device copy + forward + copy back, device synchronised). Encoding is timed separately, once per episode."""
import argparse, json, sys, time, pathlib, warnings
import numpy as np, torch
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from iclsim import tasks as T, harness as H
from iclsim.model import Policy, VectorModel
import train as TR
warnings.filterwarnings("ignore")


def sync(dev):
    if dev.type == "cuda": torch.cuda.synchronize()
    elif dev.type == "mps": torch.mps.synchronize()


def run(specs, act_fn, vector_fn, pool, L, dev, extra_tokens):
    cache = H.EnvCache()
    toks, secs, enc_secs, enc_toks, succ = [], [], [], [], 0

    def timed_act(ctxs):
        sync(dev); t = time.perf_counter()
        out = act_fn(ctxs)
        sync(dev); secs.append(time.perf_counter() - t)
        toks.append(2 * len(ctxs[0]["obs"]) + extra_tokens)
        return out

    def timed_vec(prompts):
        sync(dev); t = time.perf_counter()
        z = vector_fn(prompts)
        sync(dev); enc_secs.append(time.perf_counter() - t); enc_toks.append(2 * len(prompts[0][0]))
        return z

    for s in specs:
        r = H.rollout_batch([s], timed_act, pool, cache, "demo", L=L, vector_fn=None if vector_fn is None else timed_vec)
        succ += r[0]["success"]
    return dict(rollouts=len(specs), successes=int(succ), control_steps=len(secs), mean_context_tokens_per_step=float(np.mean(toks)),
                mean_model_ms_per_step=1000 * float(np.mean(secs)),
                mean_encode_ms_per_episode=1000 * float(np.mean(enc_secs)) if enc_secs else None,
                mean_encode_tokens_per_episode=float(np.mean(enc_toks)) if enc_toks else None)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", required=True); ap.add_argument("--vector", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=100); ap.add_argument("--device", default=None)
    a = ap.parse_args()
    dev = TR.get_device(a.device)
    man = T.load_manifest()
    pool = T.load_pool(("train", "heldout_goal", "heldout_env"), man)
    specs = H.build_eval_set(man, "b", 5, 2)[:a.n]
    assert len(specs) == a.n
    res = dict(device=str(dev), n=a.n, specs="first n of build_eval_set(tier b, 5 goals, 2 starts)")
    ck = torch.load(f"{a.full}/ckpt.pt", weights_only=False, map_location="cpu")
    m = Policy(L=ck["L"]).to(dev); m.load_state_dict(ck["model"]); m.eval()
    fn = H.model_act_fn(m, ck["mu"], ck["sd"], dev)
    run(specs[:3], fn, None, pool, ck["L"], dev, 0)  # warm-up
    res["full_demo_in_context"] = run(specs, fn, None, pool, ck["L"], dev, 0)
    ck = torch.load(f"{a.vector}/ckpt.pt", weights_only=False, map_location="cpu")
    vm = VectorModel(ck["z_dim"], L=ck["L"], max_demo_len=ck["max_demo_len"], pool=ck.get("pool", "mean")).to(dev)
    vm.policy.load_state_dict(ck["model"]); vm.encoder.load_state_dict(ck["encoder"]); vm.z_proj.load_state_dict(ck["z_proj"]); vm.eval()
    vf, af = H.vector_fns(vm, ck["mu"], ck["sd"], dev)
    run(specs[:3], af, vf, pool, ck["L"], dev, 1)
    res["vector"] = run(specs, af, vf, pool, ck["L"], dev, 1)
    res["vector"]["z_dim"] = ck["z_dim"]
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))
