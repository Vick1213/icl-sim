"""usage: train_text.py --ckpt runs/full_vector_z16_injdrop_s0 --out runs/text_z16_s0 --steps 6000 --seed 0 [--device cpu]
Trains a text encoder (instruction string -> z) by MSE regression onto the FROZEN DemoEncoder's z of the demonstration
episodes. Targets: every split=='train' episode is one regression sample (target = that episode's own z; the same
instruction therefore maps to the per-task distribution and MSE learns its mean). z is standardised per dimension with
train-fit statistics (saved; un-standardised at inference). ~10% of train tasks (per env, fixed by --seed) are held out
for validation. Only the 4 training paraphrase templates are used. Only split=='train' episodes are ever loaded."""
import argparse, json, sys, time, pathlib, warnings
import numpy as np, torch
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from iclsim import tasks as T, text as X
import train as TR
from probe_vector import encode_all
warnings.filterwarnings("ignore")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=6000); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=256); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    t0 = time.time()
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dev = TR.get_device(a.device)
    man = T.load_manifest()
    pool = T.load_pool(("train",), man)   # train split ONLY
    assert all(m["split"] == "train" for m in pool.meta)
    ck = torch.load(f"{a.ckpt}/ckpt.pt", weights_only=False, map_location="cpu")
    z_dim = ck["z_dim"]
    Z = encode_all(ck, pool, dev)  # (N, z_dim), frozen demo encoder
    print(f"encoded {len(Z)} train episodes -> z {Z.shape} in {time.time()-t0:.0f}s", flush=True)
    goals = np.array([m["goal"] for m in pool.meta]); envs = np.array(pool.env); tasks = np.array([m["task"] for m in pool.meta])
    # validation tasks: ~10% of the train tasks of each env
    rs = np.random.default_rng(1000 + a.seed)
    val_tasks = set()
    for e in sorted(set(envs)):
        names = sorted(set(tasks[envs == e]))
        k = round(0.1 * len(names))
        val_tasks.update(rs.choice(names, k, replace=False).tolist())
    isval = np.isin(tasks, sorted(val_tasks))
    print(f"train tasks {len(set(tasks[~isval]))} ({(~isval).sum()} eps), val tasks {len(set(tasks[isval]))} ({isval.sum()} eps)")
    zmu, zsd = Z[~isval].mean(0), Z[~isval].std(0) + 1e-6
    Zs = ((Z - zmu) / zsd).astype(np.float32)
    tok = X.Tokenizer()
    torch.manual_seed(a.seed)
    model = X.TextEncoder(len(tok.vocab), z_dim).to(dev)
    npar = X.n_params(model); print("text encoder params", npar)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.01)
    rng = np.random.default_rng(a.seed)
    tr_idx, va_idx = np.where(~isval)[0], np.where(isval)[0]

    def texts(idx, split, r):
        return [X.instruction(envs[i], goals[i], r, split) for i in idx]

    @torch.no_grad()
    def val_loss(split):
        model.eval(); r = np.random.default_rng(999)
        tot = 0.0
        for s in range(0, len(va_idx), 512):
            idx = va_idx[s:s + 512]
            p = model(tok.batch(texts(idx, split, r)).to(dev)).cpu()
            tot += ((p - torch.from_numpy(Zs[idx])) ** 2).mean(1).sum().item()
        model.train(); return tot / len(va_idx)

    log = []
    ema = None
    for step in range(a.steps):
        lr = TR.lr_at(step, a.steps, dict(TR.OPT, lr=a.lr, warmup=200))
        for g in opt.param_groups:
            g["lr"] = lr
        idx = rng.choice(tr_idx, a.batch)
        ids = tok.batch(texts(idx, "train", rng)).to(dev)
        loss = ((model(ids) - torch.from_numpy(Zs[idx]).to(dev)) ** 2).mean()
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        ema = loss.item() if ema is None else 0.98 * ema + 0.02 * loss.item()
        if (step + 1) % 250 == 0 or step == a.steps - 1:
            rec = dict(step=step + 1, train_loss_ema=ema, val_loss=val_loss("train"), val_loss_heldout_paraphrase=val_loss("heldout"))
            log.append(rec); print(json.dumps(rec), f"{time.time()-t0:.0f}s", flush=True)
    torch.save(dict(model=model.state_dict(), z_mu=zmu, z_sd=zsd, z_dim=z_dim), out / "text.pt")
    json.dump(dict(vocab=tok.vocab), open(out / "vocab.json", "w"))
    json.dump(dict(args=vars(a), z_dim=z_dim, n_params=npar, d=128, layers=3, heads=4, target="per-episode z (each train episode one sample), standardised per dim",
                   val_tasks=sorted(val_tasks), n_train_eps=int((~isval).sum()), n_val_eps=int(isval.sum()), log=log,
                   train_templates=X.TRAIN_TEMPLATES, heldout_templates=X.HELDOUT_TEMPLATES, seconds=time.time() - t0),
              open(out / "config.json", "w"), indent=1)
    print("saved", out)
