"""usage: train.py --regime {packed,bursty,shuffled} --seed 0 --steps 2000 --out runs/pilot_bursty
Writes <out>/config.json, <out>/log.jsonl, <out>/ckpt.pt (model + observation normaliser)."""
import argparse, json, math, os, time
import numpy as np, torch
from iclsim import tasks as T
from iclsim.model import Policy, Aux, VectorModel, n_params
from iclsim.streams import Sampler

OPT = dict(lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01, warmup=100, min_lr_frac=0.1, clip=1.0)  # identical for all regimes


def lr_at(step, steps, o=OPT):
    if step < o["warmup"]:
        return o["lr"] * (step + 1) / o["warmup"]
    p = (step - o["warmup"]) / max(1, steps - o["warmup"])
    return o["lr"] * (o["min_lr_frac"] + (1 - o["min_lr_frac"]) * 0.5 * (1 + math.cos(math.pi * p)))


def make_opt(model, aux=None):
    params = list(model.parameters()) + (list(aux.parameters()) if aux is not None else [])
    return torch.optim.AdamW(params, lr=OPT["lr"], betas=OPT["betas"], weight_decay=OPT["weight_decay"])


def norm_stats(pool):
    mu, sd = pool.obs.mean(0), pool.obs.std(0)
    return mu.astype(np.float32), np.where(sd < 1e-6, 1.0, sd).astype(np.float32)


def get_device(override=None):
    """--device override, else CUDA if available, else MPS, else CPU."""
    if override:
        return torch.device(override)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--regime", required=True); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=2000); ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=16); ap.add_argument("--L", type=int, default=384)
    ap.add_argument("--aux", choices=["none", "obs", "jepa"], default="none"); ap.add_argument("--aux_weight", type=float, default=1.0)
    ap.add_argument("--z_dim", type=int, default=None, help="task-vector size (required for --regime vector)")
    ap.add_argument("--pool", choices=["mean", "attn", "last"], default="mean", help="demo-encoder pooling (vector regime only)")
    ap.add_argument("--z_inject", choices=["prefix", "all"], default="prefix", help="vector regime: 'all' also adds a projection of z to every live observation token")
    ap.add_argument("--act_drop", type=float, default=0.0, help="vector regime: per-sequence prob. of replacing all action-token inputs by a learned mask embedding")
    ap.add_argument("--device", default=None, help="cuda / mps / cpu; default: cuda if available, else mps, else cpu")
    a = ap.parse_args()
    if a.regime != "vector" and (a.z_inject != "prefix" or a.act_drop != 0.0):
        raise SystemExit("--z_inject / --act_drop are supported with --regime vector only")
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = get_device(a.device)
    vec = a.regime == "vector"
    assert vec or a.pool == "mean", "--pool goes with --regime vector only"
    assert vec == (a.z_dim is not None) and not (vec and a.aux != "none"), "--z_dim goes with --regime vector only, no aux"
    assert 0.0 <= a.act_drop <= 1.0
    pool = T.load_pool(("train",))
    assert not set(pool.env) & set(T.HELDOUT_ENVS)
    mu, sd = norm_stats(pool)
    sampler = Sampler(pool, a.regime, L=a.L, seed=a.seed)
    vm = VectorModel(a.z_dim, L=a.L, max_demo_len=int(pool.length.max()) + 12, pool=a.pool, z_inject=a.z_inject, act_drop=a.act_drop).to(dev) if vec else None
    model = vm if vec else Policy(L=a.L).to(dev)
    aux = Aux(a.aux, model).to(dev) if a.aux != "none" else None
    opt = make_opt(model, aux)
    clip_params = list(model.parameters()) + (list(aux.parameters()) if aux is not None else [])
    cfg = dict(vars(a), opt=OPT, n_params=n_params(vm.policy if vec else model), n_params_encoder=n_params(vm.encoder) if vec else 0,
               n_params_zproj=n_params(vm.z_proj) if vec else 0, n_params_aux=n_params(aux) if aux is not None else 0, device=str(dev), n_episodes=len(pool), n_tasks=len(pool.task_names))
    json.dump(cfg, open(f"{a.out}/config.json", "w"), indent=1)
    print(cfg, flush=True)
    O = torch.from_numpy((pool.obs - mu) / sd).to(dev); A = torch.from_numpy(pool.act).to(dev)
    log = open(f"{a.out}/log.jsonl", "w")
    t0, run, run_aux, run_std = time.time(), [], [], []
    for step in range(a.steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, a.steps)
        if vec:
            idx, didx, dmask = (torch.from_numpy(x).to(dev) for x in sampler.batch_vector(a.batch))
            mask = torch.ones(idx.shape, dtype=torch.bool, device=dev)
            obs, act = O[idx], A[idx]
            z = vm.encode(O[didx], A[didx], dmask)
            if a.act_drop > 0:
                pred = vm.act_train(obs, act, z, torch.rand(obs.shape[0], device=dev) < a.act_drop)
            else:
                pred = vm.act(obs, act, z)
        else:
            idx, mask = sampler.batch(a.batch)
            idx, mask = torch.from_numpy(idx).to(dev), torch.from_numpy(mask).to(dev)
            obs, act = O[idx], A[idx]
        if vec:
            pass
        elif aux is None:
            pred = model(obs, act)
        else:
            pred, h = model(obs, act, return_act_hidden=True)
        a_loss = ((pred - act).abs().mean(-1) * mask).sum() / mask.sum()
        loss = a_loss
        if aux is not None:
            x_loss, std = aux.loss(h, obs, mask)
            loss = a_loss + a.aux_weight * x_loss
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(clip_params, OPT["clip"])
        opt.step()
        if a.aux == "jepa":
            aux.update_ema(model)
        run.append(a_loss.item())
        if aux is not None:
            run_aux.append(x_loss.item())
            if std is not None:
                run_std.append((std.mean().item(), std.min().item()))
        if (step + 1) % 25 == 0 or step == a.steps - 1:
            rec = dict(step=step + 1, loss=float(np.mean(run)), lr=lr_at(step, a.steps), sec=time.time() - t0,
                       steps_per_sec=(step + 1) / (time.time() - t0))
            if aux is not None:
                rec.update(action_loss=rec["loss"], aux_loss=float(np.mean(run_aux)))
                if run_std:
                    rec.update(target_std_mean=float(np.mean([r[0] for r in run_std])), target_std_min=float(np.mean([r[1] for r in run_std])))
                run_aux, run_std = [], []
            run = []; log.write(json.dumps(rec) + "\n"); log.flush()
            if (step + 1) % 100 == 0 or step == a.steps - 1:
                print(rec, flush=True)
    extra = dict(encoder=vm.encoder.state_dict(), z_proj=vm.z_proj.state_dict(), z_dim=a.z_dim, pool=a.pool, max_demo_len=vm.encoder.pos.num_embeddings // 2, **vm.extra_state()) if vec else {}
    torch.save(dict(**extra, model=(vm.policy if vec else model).state_dict(), aux=aux.state_dict() if aux is not None else None, aux_mode=a.aux, mu=mu, sd=sd, L=a.L, regime=a.regime), f"{a.out}/ckpt.pt")
    json.dump(dict(cfg, train_seconds=time.time() - t0, n_cycled_packed=sampler.n_cycled, n_vec_cycled=sampler.n_vec_cycled, n_vec_demo_in_seq=sampler.n_vec_demo_in_seq), open(f"{a.out}/config.json", "w"), indent=1)
