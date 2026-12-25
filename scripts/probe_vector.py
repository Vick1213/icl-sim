"""usage: probe_vector.py --ckpt runs/full_vector_z4_s0 [--alpha 1.0] [--out file.json]
Analysis only. Encodes every held-out-goal demonstration episode with a vector checkpoint, then fits ridge regression
task vector -> true goal xyz on half of the goals of each environment (alternate goals in sorted order) and reports R^2 on
the other half. Goal labels are never used in training; alpha is fixed (not tuned) on standardised vectors.
Two fits: 'pooled' (one ridge over all environments) and 'per_env' (a separate ridge per environment).
R^2 per environment uses that environment's test-goal variance, so it measures goal information beyond the environment's mean goal."""
import argparse, json, sys, pathlib, warnings
import numpy as np, torch
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from iclsim import tasks as T, mw
from iclsim.model import VectorModel
import train as TR
warnings.filterwarnings("ignore")


def ridge(Xtr, Ytr, alpha):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xs, ym = (Xtr - mu) / sd, Ytr.mean(0)
    W = np.linalg.solve(Xs.T @ Xs + alpha * np.eye(Xs.shape[1]), Xs.T @ (Ytr - ym))
    return lambda X: ((X - mu) / sd) @ W + ym


def r2(y, p):
    return float(1 - ((y - p) ** 2).sum() / max(((y - y.mean(0)) ** 2).sum(), 1e-12))


@torch.no_grad()
def encode_all(ck, pool, dev, chunk=32):
    vm = VectorModel.from_ckpt(ck, load_policy=False).to(dev).eval()  # only the encoder is used
    mu, sd = torch.as_tensor(ck["mu"]), torch.as_tensor(ck["sd"])
    zs = []
    for s in range(0, len(pool), chunk):
        ids = range(s, min(s + chunk, len(pool))); Tm = int(max(pool.length[i] for i in ids))
        o = np.zeros((len(ids), Tm, mw.OBS_DIM), np.float32); a = np.zeros((len(ids), Tm, mw.ACT_DIM), np.float32); m = np.zeros((len(ids), Tm), bool)
        for b, i in enumerate(ids):
            eo, ea = pool.episode(i); o[b, :len(eo)], a[b, :len(ea)], m[b, :len(eo)] = eo, ea, True
        ot = (torch.from_numpy(o) - mu) / sd
        zs.append(vm.encode(ot.to(dev), torch.from_numpy(a).to(dev), torch.from_numpy(m).to(dev)).cpu().numpy())
    return np.concatenate(zs)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--out", default=None); ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    man = T.load_manifest()
    pool = T.load_pool(("heldout_goal",), man)
    ck = torch.load(f"{a.ckpt}/ckpt.pt", weights_only=False, map_location="cpu")
    assert ck.get("z_dim") is not None, "vector checkpoint required"
    Z = encode_all(ck, pool, torch.device(a.device))
    Y = np.array([m["goal"] for m in pool.meta], np.float64)
    envs = np.array(pool.env); tasks = np.array([m["task"] for m in pool.meta])
    test = np.zeros(len(pool), bool)
    for e in sorted(set(envs)):
        names = sorted(set(tasks[envs == e]))
        test |= np.isin(tasks, names[1::2])  # even-indexed goals train, odd-indexed test
    res = {"pooled": {}, "per_env": {}}
    fit = ridge(Z[~test], Y[~test], a.alpha)
    res["pooled"]["overall"] = r2(Y[test], fit(Z[test]))
    res["per_env"]["overall"] = None
    P = np.zeros_like(Y)
    for e in sorted(set(envs)):
        tr, te = (envs == e) & ~test, (envs == e) & test
        res["pooled"][e] = r2(Y[te], fit(Z[te]))
        pe = ridge(Z[tr], Y[tr], a.alpha)(Z[te]); P[te] = pe
        res["per_env"][e] = r2(Y[te], pe)
    res["per_env"]["overall"] = float(np.mean([v for k, v in res["per_env"].items() if k != "overall" and v is not None]))
    res["per_env"]["overall_note"] = "mean of per-env R^2"
    res["n_train"], res["n_test"], res["alpha"], res["z_dim"], res["pool"] = int((~test).sum()), int(test.sum()), a.alpha, ck["z_dim"], ck.get("pool", "mean")
    print(f"{a.ckpt}: z_dim {res['z_dim']} pool {res['pool']}  train {res['n_train']} test {res['n_test']} episodes, alpha {a.alpha}")
    print(f"{'env':24}{'pooled-fit':>12}{'per-env-fit':>13}")
    for e in sorted(set(envs)):
        print(f"{e:24}{res['pooled'][e]:>12.3f}{res['per_env'][e]:>13.3f}")
    print(f"{'OVERALL':24}{res['pooled']['overall']:>12.3f}{res['per_env']['overall']:>13.3f}  (pooled: one R^2 over all test episodes; per-env: mean of env R^2)")
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
