"""usage: evaluate_text.py --ckpt runs/full_vector_z16_injdrop_s0 --text runs/text_z16_s0 --out runs/text_z16_s0/eval_train.json
          --b 20 2 [--paraphrase {train,heldout}] [--device cpu]
Tier b only, same build_eval_set / start states / rollout_batch as evaluate.py. Conditions (all through the frozen policy):
  text            z = text_encoder(instruction(true env, true held-out goal))
  text_wrong_goal z = text_encoder(instruction(true env, goal of spec['wrong']'s episode)); spec['wrong'] is exactly the
                  episode evaluate.py's wrong_demo uses as prompt: an episode of the NEXT held-out task of the same env
                  (sorted task names, cyclic; episode k % len of that task), so its goal differs from the true goal.
  demo            z = frozen DemoEncoder on spec['demo'] (same-task demonstration, as in evaluate.py)
No harness change is needed: rollout_batch(condition='demo') only fetches prompt episodes for the vector_fn, and the
vector_fn passed here ignores them and returns the precomputed text z."""
import argparse, json, sys, time, warnings, pathlib
import numpy as np, torch
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from iclsim import tasks as T, harness as H, text as X
from iclsim.model import VectorModel
import train as TR
warnings.filterwarnings("ignore")
CONDS = ("text", "text_wrong_goal", "demo")


def load_text(path, dev):
    c = torch.load(f"{path}/text.pt", weights_only=False, map_location="cpu")
    tok = X.Tokenizer(json.load(open(f"{path}/vocab.json"))["vocab"])
    m = X.TextEncoder(len(tok.vocab), c["z_dim"]); m.load_state_dict(c["model"]); m.to(dev).eval()
    return m, tok, c["z_mu"].astype(np.float32), c["z_sd"].astype(np.float32)


def summarise(rows):
    out = {}
    for cond in CONDS:
        r = [x for x in rows if x["condition"] == cond]
        k, n = sum(x["success"] for x in r), len(r)
        p, lo, hi = H.wilson(k, n)
        envs = {e: dict(k=sum(x["success"] for x in r if x["env"] == e), n=sum(1 for x in r if x["env"] == e)) for e in sorted({x["env"] for x in r})}
        out[f"b/{cond}"] = dict(k=k, n=n, rate=p, lo=lo, hi=hi, per_env=envs)
    return out


def print_table(summ):
    print(f"\n{'tier':16}{'condition':17}{'succ':>7}{'n':>6}   Wilson 95%")
    for key, v in summ.items():
        print(f"{H.TIER_NAME['b']:16}{key.split('/')[1]:17}{v['rate']:>7.3f}{v['n']:>6}   [{v['lo']:.3f}, {v['hi']:.3f}]")
    print(f"\nper-environment, tier b ({H.TIER_NAME['b']}): successes/episodes")
    print(f"{'env':30}" + "".join(f"{c:>17}" for c in CONDS))
    for e in sorted(summ["b/text"]["per_env"]):
        print(f"{e:30}" + "".join(f"{str(summ['b/' + c]['per_env'][e]['k']) + '/' + str(summ['b/' + c]['per_env'][e]['n']):>17}" for c in CONDS))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--text", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--b", type=int, nargs=2, default=(20, 2)); ap.add_argument("--paraphrase", default="train", choices=("train", "heldout"))
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    t0 = time.time()
    man = T.load_manifest(); eps = man["episodes"]
    pool = T.load_pool(("train", "heldout_goal", "heldout_env"), man)  # same order as man['episodes'] (as evaluate.py)
    ck = torch.load(f"{a.ckpt}/ckpt.pt", weights_only=False, map_location="cpu")
    dev = TR.get_device(a.device); L = ck["L"]
    vm = VectorModel.from_ckpt(ck).to(dev).eval()
    demo_vfn, act_fn = H.vector_fns(vm, ck["mu"], ck["sd"], dev)
    tm, tok, zmu, zsd = load_text(a.text, dev)
    assert tm.out.out_features == ck["z_dim"]
    specs = H.build_eval_set(man, "b", *a.b)
    assert all(s["wrong"] is not None and eps[s["wrong"]]["task"] != s["task"] and eps[s["wrong"]]["env"] == s["env"] for s in specs)
    print({"b": len(specs)}, "eval episodes per condition; paraphrase set:", a.paraphrase, flush=True)

    @torch.no_grad()
    def text_z(strings):
        return tm(tok.batch(strings).to(dev)).cpu().numpy() * zsd + zmu

    def goal_of(s, cond):
        return eps[s["wrong"] if cond == "text_wrong_goal" else s["start_idx"]]["goal"]

    cache, rows, examples = H.EnvCache(), [], {}
    for cond in CONDS:
        for c in range(0, len(specs), 64):
            sp = specs[c:c + 64]
            if cond == "demo":
                vfn = demo_vfn
            else:
                strs = [X.instruction(s["env"], goal_of(s, cond), np.random.default_rng(1000 * (c + i) + 7), a.paraphrase) for i, s in enumerate(sp)]
                examples.setdefault(cond, strs[:3])
                zt = text_z(strs)
                vfn = lambda prompts, zt=zt: zt
            res = H.rollout_batch(sp, act_fn, pool, cache, "demo", L=L, vector_fn=vfn)
            for s, r in zip(sp, res):
                rows.append(dict(tier="b", condition=cond, env=s["env"], task=s["task"], start_idx=s["start_idx"], success=r["success"], steps=r["steps"]))
        print(f"{cond} done {time.time()-t0:.0f}s", flush=True)
    summ = summarise(rows)
    json.dump(dict(args=vars(a), seconds=time.time() - t0, examples=examples, summary=summ, episodes=rows), open(a.out, "w"), indent=1)
    print("example instructions:", json.dumps(examples, indent=1))
    print_table(summ)
    print(f"\ntotal eval time {time.time()-t0:.0f}s, rollouts {len(rows)}")
