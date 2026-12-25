import json, pathlib, sys, warnings
import numpy as np, pytest, torch
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "scripts"))
warnings.filterwarnings("ignore")
from iclsim import mw, tasks as T, harness as H
from iclsim.model import Policy
from iclsim.streams import Sampler

pytestmark = pytest.mark.skipif(not (T.DATA / "tasks" / "manifest.json").exists(), reason="run scripts/generate_tasks.py first")


@pytest.fixture(scope="module")
def man():
    return T.load_manifest()


@pytest.fixture(scope="module")
def pool(man):
    return T.load_pool(("train",), man)


def same_task_rate(pool, eps):
    t = pool.task[np.asarray(eps)]
    return float((t[1:] == t[:-1]).mean())


def test_bursty_has_repeats_at_intended_rate(pool):
    s = Sampler(pool, "bursty", seed=1, n_streams=4, eps_per_stream=3000)
    r = np.mean([same_task_rate(pool, st["eps"]) for st in s.streams])
    assert 0.70 < r < 0.80, r  # mean burst 4 -> 3 of every 4 consecutive pairs share the task


def test_shuffled_almost_never_repeats(pool):
    s = Sampler(pool, "shuffled", seed=1, n_streams=4, eps_per_stream=3000)
    r = np.mean([same_task_rate(pool, st["eps"]) for st in s.streams])
    assert r < 0.02, r


def test_bursty_no_repeated_episode_within_short_burst(pool):
    s = Sampler(pool, "bursty", seed=2, n_streams=2, eps_per_stream=2000)
    eps = s.streams[0]["eps"]; t = pool.task[eps]
    runs, start = [], 0
    for i in range(1, len(eps) + 1):
        if i == len(eps) or t[i] != t[start]:
            runs.append(eps[start:i]); start = i
    for r in runs:
        if len(r) <= len(s.task_eps[t[eps == r[0]][0]]):
            assert len(set(r)) == len(r)


@pytest.mark.parametrize("regime", ["bursty", "shuffled"])
def test_windows_are_contiguous_slices_not_boundary_aligned(pool, regime):
    s = Sampler(pool, regime, seed=3, n_streams=3, eps_per_stream=300)
    idx, mask = s.batch(24)
    assert idx.shape == (24, 384) and mask.all()
    aligned = 0
    for w in idx:
        found = False
        for st in s.streams:
            for p in np.flatnonzero(st["idx"] == w[0]):
                if p + len(w) <= len(st["idx"]) and np.array_equal(st["idx"][p:p + len(w)], w):
                    found = True
        assert found
        aligned += w[0] in set(pool.start[:-1])
    assert aligned < 8  # starts are uniform in time, not episode starts


def test_packed_starts_on_boundary_and_masks_first_episode(pool):
    s = Sampler(pool, "packed", seed=4)
    idx, mask = s.batch(64)
    for w, m in zip(idx, mask):
        eps = s.ep_of_step[w]
        assert w[0] == pool.start[eps[0]]  # starts on an episode boundary
        assert len(set(pool.task[eps])) == 1  # one task only
        n0 = pool.length[eps[0]]
        assert not m[:n0].any() and m[n0:].all() and m.any()  # exactly the first episode masked


def test_no_heldout_in_training(pool, man):
    assert {m["split"] for m in pool.meta} == {"train"}
    assert not set(pool.env) & set(T.HELDOUT_ENVS)
    train_tasks = set(pool.task_names)
    ho = [m for m in man["episodes"] if m["split"] != "train"]
    assert not train_tasks & {m["task"] for m in ho}
    for env in T.DEC_TRAIN + T.EVAL_ONLY_DECOUPLED:
        od = T.object_dims(env)
        tr = np.array([T.goal_key(m["rand_vec"], od) for m in man["episodes"] if m["env"] == env and m["split"] == "train"])
        for m in (m for m in man["episodes"] if m["env"] == env and m["split"] == "heldout_goal"):
            assert not np.isclose(tr, T.goal_key(m["rand_vec"], od)).all(axis=1).any()
    for regime in ("packed", "bursty", "shuffled"):
        s = Sampler(pool, regime, seed=5, n_streams=2, eps_per_stream=200)
        idx, _ = s.batch(8)
        assert idx.max() < len(pool.obs)  # pool contains only train episodes, so every index is one


def test_same_goal_within_task_and_decoupled_starts_differ(man):
    by = {}
    for m in man["episodes"]:
        if m["env"] in T.DECOUPLED:
            by.setdefault(m["task"], []).append(m)
    for t, ms in list(by.items())[::40]:
        g = np.array([x["goal"] for x in ms])
        assert np.allclose(g, g[0], atol=1e-6), t
        v = np.array([x["rand_vec"] for x in ms])
        assert len({tuple(r) for r in v}) == len(v)  # different object starts


def test_model_is_causal():
    torch.manual_seed(0)
    m = Policy(L=16, d=32, layers=2, heads=2).eval()
    o, a = torch.randn(2, 16, 36), torch.randn(2, 16, 4)
    base = m(o, a)
    k = 7
    o2, a2 = o.clone(), a.clone()
    o2[:, k + 1:] += 5.0; a2[:, k + 1:] -= 3.0; a2[:, k] += 2.0  # action k is after obs k's token
    out = m(o2, a2)
    assert torch.allclose(base[:, :k + 1], out[:, :k + 1], atol=1e-5)  # pred[t] depends on obs<=t, act<t only
    assert not torch.allclose(base[:, k + 1:], out[:, k + 1:], atol=1e-3)


def test_param_count_about_5m():
    n = sum(p.numel() for p in Policy().parameters())
    assert 4e6 < n < 6.5e6, n


def test_eval_start_states_match_across_conditions(man, pool):
    allpool = T.load_pool(("train", "heldout_goal", "heldout_env"), man)
    specs = [s for s in H.build_eval_set(man, "b", 2, 2) if s["env"] in ("reach-v3", "push-v3")]
    assert len(specs) == 8
    assert specs == [s for s in H.build_eval_set(man, "b", 2, 2) if s["env"] in ("reach-v3", "push-v3")]
    cache, obs0 = H.EnvCache(), {}
    for cond in ("no_prompt", "demo", "wrong_demo"):
        res = H.rollout_batch(specs, H.expert_act_fn(), allpool, cache, cond, max_steps=3)
        obs0[cond] = np.array([r["obs0"] for r in res])
    assert np.array_equal(obs0["no_prompt"], obs0["demo"]) and np.array_equal(obs0["no_prompt"], obs0["wrong_demo"])
    for s in specs:  # demo: same goal, different start; wrong demo: different goal
        d, w, me = (man["episodes"][s[k]] for k in ("demo", "wrong", "start_idx"))
        assert d["task"] == me["task"] and d["rand_vec"] != me["rand_vec"] and w["task"] != me["task"]
        assert me["split"] == "heldout_goal"


def test_harness_with_scripted_expert_matches_known_rates():
    known = json.loads((T.DATA / "expert_eval_noise0.0.json").read_text())
    names = ["reach-v3", "push-v3", "door-open-v3", "drawer-close-v3", "button-press-v3"]
    specs = []
    for n in names:
        env = mw.make_env(n)
        for k in range(20):
            specs.append(dict(env=n, vec=mw.set_variation(env, 5000 + k).copy(), tier="x", demo=None, wrong=None))
    res = H.rollout_batch(specs, H.expert_act_fn(), None, H.EnvCache(), "no_prompt")
    for i, n in enumerate(names):
        rate = np.mean([r["success"] for r in res[20 * i:20 * i + 20]])
        assert abs(rate - known[n]["success_rate"]) <= 0.1, (n, rate, known[n])


# ---- auxiliary objectives ----
def _small():
    torch.manual_seed(0)
    return Policy(L=16, d=32, layers=2, heads=2).eval()


def test_aux_none_matches_pre_change_reference():
    ref = torch.load(pathlib.Path(__file__).parent / "ref" / "policy_none_ref.pt")
    m = _small()
    with torch.no_grad():
        assert torch.allclose(m(ref["obs"], ref["act"]), ref["pred"], atol=1e-5)  # matches the code before the aux change (exact equality fails across platforms at ~1e-7)
        out, h = m(ref["obs"], ref["act"], return_act_hidden=True)
    assert torch.allclose(out, ref["pred"], atol=1e-5) and h.shape == (2, 16, 32)


@pytest.mark.parametrize("mode", ["obs", "jepa"])
def test_aux_heads_are_causal(mode):
    from iclsim.model import Aux
    m = _small(); aux = Aux(mode, m).eval()
    o, a = torch.randn(2, 16, 36), torch.randn(2, 16, 4)
    k = 7
    o2, a2 = o.clone(), a.clone()
    o2[:, k + 1:] += 5.0; a2[:, k + 1:] -= 3.0
    with torch.no_grad():
        h1 = m(o, a, return_act_hidden=True)[1]; h2 = m(o2, a2, return_act_hidden=True)[1]
        assert torch.allclose(h1[:, :k + 1], h2[:, :k + 1], atol=1e-5)  # act-token output at t sees only obs<=t, act<=t
        p1, p2 = aux.pred(h1)[:, :k + 1], aux.pred(h2)[:, :k + 1]
    assert torch.allclose(p1, p2, atol=1e-5)
    # the action path is untouched by the aux head, and the loss ignores the last position's (nonexistent) target
    mask = torch.ones(2, 16, dtype=torch.bool)
    l1, _ = aux.loss(h1, o, mask)
    o3 = o.clone(); a3 = a.clone(); a3[:, -1] += 9.0  # last action only affects last h, which is dropped
    l3, _ = aux.loss(m(o3, a3, return_act_hidden=True)[1], o, mask)
    assert torch.allclose(l1, l3, atol=1e-6)


def test_jepa_target_no_grad_and_ema_updates():
    from iclsim.model import Aux
    m = _small(); aux = Aux("jepa", m)
    o = torch.randn(2, 16, 36)
    assert not aux.target(o).requires_grad
    assert all(not p.requires_grad for p in aux.ema_obs_in.parameters())
    _, h = m(o, torch.randn(2, 16, 4), return_act_hidden=True)
    loss, std = aux.loss(h, o, torch.ones(2, 16, dtype=torch.bool)); loss.backward()
    assert all(p.grad is None for p in aux.ema_obs_in.parameters())
    assert m.obs_in.weight.grad is not None  # online embedding is trained through the input path only
    assert std.shape == (32,)
    before = aux.ema_obs_in.weight.clone()
    with torch.no_grad():
        m.obs_in.weight.add_(1.0)
    aux.update_ema(m)
    assert torch.allclose(aux.ema_obs_in.weight, 0.996 * before + 0.004 * m.obs_in.weight, atol=1e-6)


def test_packed_aux_uses_action_mask():
    from iclsim.model import Aux
    m = _small(); aux = Aux("obs", m)
    o = torch.randn(1, 16, 36); mask = torch.arange(16)[None] >= 8
    _, h = m(o, torch.randn(1, 16, 4), return_act_hidden=True)
    l, _ = aux.loss(h, o, mask)
    expect = (aux.pred(h[:, :-1]) - o[:, 1:]).abs().mean(-1)[:, 8:].mean()  # positions 8..14 = mask[:, :-1]
    assert torch.allclose(l, expect, atol=1e-6)


@pytest.mark.parametrize("mode", ["obs", "jepa"])
def test_aux_checkpoint_loads_and_evaluates(tmp_path, mode):
    """Train 3 steps with the real script path (tiny model), then load as evaluate.py does and act through the harness fn."""
    from iclsim.model import Aux
    import train as TR
    m = Policy(L=16, d=32, layers=2, heads=2); aux = Aux(mode, m)
    opt = TR.make_opt(m, aux)
    for _ in range(3):
        o, a = torch.randn(2, 16, 36), torch.randn(2, 16, 4)
        p, h = m(o, a, return_act_hidden=True)
        x, _ = aux.loss(h, o, torch.ones(2, 16, dtype=torch.bool))
        (p.sub(a).abs().mean() + x).backward(); opt.step(); opt.zero_grad()
        if mode == "jepa": aux.update_ema(m)
    torch.save(dict(model=m.state_dict(), aux=aux.state_dict(), aux_mode=mode, mu=np.zeros(36, np.float32), sd=np.ones(36, np.float32), L=16, regime="bursty"), tmp_path / "ckpt.pt")
    ck = torch.load(tmp_path / "ckpt.pt", weights_only=False)
    m2 = Policy(L=16, d=32, layers=2, heads=2); m2.load_state_dict(ck["model"]); m2.eval()  # exactly evaluate.py's load
    o, a = torch.randn(1, 16, 36), torch.randn(1, 16, 4)
    with torch.no_grad():
        assert torch.equal(m2(o, a), m.eval()(o, a))


# ---- task-vector variant ----
def _vm(z_dim=4):
    from iclsim.model import VectorModel
    import iclsim.model as M
    torch.manual_seed(0)
    vm = VectorModel(z_dim, L=16, max_demo_len=20)
    return vm.eval()


def test_vector_policy_depends_on_demo_only_through_vector():
    vm = _vm()
    o, a = torch.randn(2, 16, 36), torch.randn(2, 16, 4)
    z = torch.randn(2, 4)
    with torch.no_grad():
        out1 = vm.act(o, a, z)  # act() takes no demonstration argument at all
        d1 = (torch.randn(2, 10, 36), torch.randn(2, 10, 4), torch.ones(2, 10, dtype=torch.bool))
        d2 = (torch.randn(2, 10, 36), torch.randn(2, 10, 4), torch.ones(2, 10, dtype=torch.bool))
        # two different demos that happen to give the same vector -> same output; different vectors -> different output
        out2 = vm.act(o, a, z)
        assert torch.equal(out1, out2)
        assert not torch.allclose(vm.encode(*d1), vm.encode(*d2))
        assert not torch.allclose(vm.act(o, a, vm.encode(*d1)), vm.act(o, a, vm.encode(*d2)), atol=1e-4)
    import inspect
    assert list(inspect.signature(vm.act).parameters) == ["obs", "act", "z"]


@pytest.mark.parametrize("z_dim", [1, 4, 64])
def test_vector_has_exactly_z_dim_numbers(z_dim):
    vm = _vm(z_dim)
    d = (torch.randn(3, 10, 36), torch.randn(3, 10, 4), torch.ones(3, 10, dtype=torch.bool))
    assert vm.encode(*d).shape == (3, z_dim)
    assert vm.encoder.out.out_features == z_dim


def test_encoder_padding_does_not_change_vector():
    vm = _vm()
    o, a = torch.randn(2, 10, 36), torch.randn(2, 10, 4)
    m = torch.ones(2, 10, dtype=torch.bool)
    op, ap_ = torch.cat([o, torch.randn(2, 6, 36) * 9], 1), torch.cat([a, torch.randn(2, 6, 4) * 9], 1)
    mp = torch.cat([m, torch.zeros(2, 6, dtype=torch.bool)], 1)
    with torch.no_grad():
        assert torch.allclose(vm.encode(o, a, m), vm.encode(op, ap_, mp), atol=1e-5)
        # a shorter episode batched with a longer one gives the same vector as alone
        mp2 = mp.clone(); mp2[1, 4:] = False
        assert torch.allclose(vm.encode(op, ap_, mp2)[1], vm.encode(op[1:, :4], ap_[1:, :4], mp2[1:, :4])[0], atol=1e-5)


def test_vector_sampler_excludes_demo_and_heldout(pool, man):
    s = Sampler(pool, "vector", seed=6)
    idx, didx, dmask = s.batch_vector(48)
    assert idx.shape == (48, 384) and idx.max() < len(pool.obs) and didx.max() < len(pool.obs)
    for w, d, dm in zip(idx, didx, dmask):
        de = s.ep_of_step[d[dm]]
        assert len(set(de)) == 1 and dm.sum() == pool.length[de[0]]
        pe = s.ep_of_step[w]
        assert de[0] not in set(pe)  # demo episode never in the policy sequence (every task has 6 episodes)
        assert len(set(pool.task[pe])) == 1 and pool.task[pe[0]] == pool.task[de[0]]
        assert w[0] == pool.start[pe[0]]
    assert s.n_vec_demo_in_seq == 0
    assert {m["split"] for m in pool.meta} == {"train"} and not set(pool.env) & set(T.HELDOUT_ENVS)  # pool is train-only
    ho_tasks = {m["task"] for m in man["episodes"] if m["split"] != "train"}
    assert not ho_tasks & {pool.task_names[t] for t in pool.task[s.ep_of_step[idx]].ravel()}


def test_default_regimes_unaffected_by_vector_code():
    # the policy without z_tok equals the policy path used before; z_tok only adds a leading token whose output is dropped
    m = _small()
    o, a = torch.randn(2, 16, 36), torch.randn(2, 16, 4)
    with torch.no_grad():
        assert m(o, a, z_tok=torch.randn(2, 32)).shape == (2, 16, 4)
        assert torch.equal(m(o, a), m(o, a, z_tok=None))


# ---------------------------------------------------------------- demo-encoder pooling
from iclsim.model import DemoEncoder, VectorModel
REF = pathlib.Path(__file__).parent / "ref"


def _enc_inputs(B=3, T_=20, seed=5):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(B, T_, 36, generator=g), torch.randn(B, T_, 4, generator=g)


def _mask(lens, T_):
    m = torch.zeros(len(lens), T_, dtype=torch.bool)
    for i, n in enumerate(lens):
        m[i, :n] = True
    return m


def test_pool_mean_identical_to_previous_encoder():
    r = torch.load(REF / "mean_encoder_ref.pt")  # saved from the encoder before pooling modes existed
    torch.manual_seed(123)
    enc = DemoEncoder(8, max_len=64).eval()
    with torch.no_grad():
        z = enc(r["obs"], r["act"], r["mask"])
    assert torch.allclose(z, r["z"], atol=1e-5)
    assert not hasattr(enc, "query")


def test_existing_vector_checkpoint_loads_and_matches():
    p = pathlib.Path(__file__).parents[1] / "runs" / "full_vector_z4_s0" / "ckpt.pt"
    if not p.exists():
        pytest.skip("no checkpoint")
    ck = torch.load(p, weights_only=False, map_location="cpu")
    assert "pool" not in ck
    r = torch.load(REF / "mean_encoder_ref.pt")
    vm = VectorModel(ck["z_dim"], L=ck["L"], max_demo_len=ck["max_demo_len"], pool=ck.get("pool", "mean"))
    vm.encoder.load_state_dict(ck["encoder"]); vm.policy.load_state_dict(ck["model"]); vm.z_proj.load_state_dict(ck["z_proj"]); vm.eval()
    with torch.no_grad():
        z = vm.encode(r["obs"], r["act"], r["mask"])
    assert torch.equal(z, torch.load(REF / "z4_ckpt_ref.pt")["z"])


@pytest.mark.parametrize("pool_", ["mean", "attn", "last"])
def test_padding_does_not_change_vector(pool_):
    torch.manual_seed(0)
    enc = DemoEncoder(6, max_len=64, pool=pool_).eval()
    obs, act = _enc_inputs(2, 30)
    lens = [30, 17]
    m = _mask(lens, 30)
    with torch.no_grad():
        z = enc(obs, act, m)
        for i, n in enumerate(lens):  # same episode alone, unpadded, and with garbage in the padding
            alone = enc(obs[i:i + 1, :n], act[i:i + 1, :n], torch.ones(1, n, dtype=torch.bool))
            assert torch.allclose(z[i:i + 1], alone, atol=1e-5), pool_
        o2, a2 = obs.clone(), act.clone()
        o2[1, 17:], a2[1, 17:] = 100.0, -50.0
        assert torch.allclose(enc(o2, a2, m), z, atol=1e-5)


def test_last_pool_uses_only_final_8_timesteps():
    torch.manual_seed(0)
    enc = DemoEncoder(6, max_len=64, pool="last").eval()
    obs, act = _enc_inputs(1, 25)
    m = torch.ones(1, 25, dtype=torch.bool)
    enc.blocks = enc.blocks[:0]  # no mixing: pooled value depends only on selected tokens (checked below with the full trunk too)
    with torch.no_grad():
        z = enc(obs, act, m)
        o2 = obs.clone(); o2[:, :17] += 5.0  # change everything before the final 8 timesteps
        assert torch.allclose(enc(o2, act, m), z, atol=1e-5)
        o3 = obs.clone(); o3[:, 17:] += 5.0
        assert not torch.allclose(enc(o3, act, m), z, atol=1e-3)
    # reference: mean of the final 16 tokens' trunk output (positions/trunk identical)
    h = enc.ln(torch.stack([enc.obs_in(obs), enc.act_in(act)], 2).reshape(1, 50, -1) + enc.pos(torch.arange(50)))
    assert torch.allclose(enc.out(h[:, -16:].mean(1)), z, atol=1e-5)


def test_last_pool_short_episode_uses_all():
    torch.manual_seed(0)
    enc_l, enc_m = DemoEncoder(6, max_len=64, pool="last").eval(), DemoEncoder(6, max_len=64, pool="mean").eval()
    enc_m.load_state_dict(enc_l.state_dict())
    obs, act = _enc_inputs(1, 5)
    m = torch.ones(1, 5, dtype=torch.bool)
    with torch.no_grad():
        assert torch.allclose(enc_l(obs, act, m), enc_m(obs, act, m), atol=1e-6)


@pytest.mark.parametrize("pool_", ["mean", "attn", "last"])
def test_checkpoint_roundtrips_pool_mode(pool_, tmp_path):
    torch.manual_seed(0)
    vm = VectorModel(4, L=16, max_demo_len=32, pool=pool_).eval()
    torch.save(dict(encoder=vm.encoder.state_dict(), z_proj=vm.z_proj.state_dict(), z_dim=4, pool=pool_, max_demo_len=32, model=vm.policy.state_dict()), tmp_path / "c.pt")
    ck = torch.load(tmp_path / "c.pt", weights_only=False)
    vm2 = VectorModel(ck["z_dim"], L=16, max_demo_len=ck["max_demo_len"], pool=ck.get("pool", "mean")).eval()
    vm2.encoder.load_state_dict(ck["encoder"])
    assert vm2.encoder.pool == pool_ == ck["pool"]
    obs, act = _enc_inputs(2, 12)
    m = _mask([12, 9], 12)
    with torch.no_grad():
        assert torch.equal(vm.encode(obs, act, m), vm2.encode(obs, act, m))


def test_last_pool_equals_mean_of_final_16_trunk_tokens_full_trunk():
    torch.manual_seed(0)
    enc = DemoEncoder(6, max_len=64, pool="last").eval()
    obs, act = _enc_inputs(1, 25)
    m = torch.ones(1, 25, dtype=torch.bool)
    with torch.no_grad():
        x = torch.stack([enc.obs_in(obs), enc.act_in(act)], 2).reshape(1, 50, -1) + enc.pos(torch.arange(50))
        for blk in enc.blocks:
            x = blk(x, causal=False, key_mask=torch.ones(1, 50, dtype=torch.bool))
        assert torch.allclose(enc.out(enc.ln(x)[:, -16:].mean(1)), enc(obs, act, m), atol=1e-5)


# ---- z_inject / act_drop ----
def _vm2(**kw):
    torch.manual_seed(0)
    return VectorModel(4, L=16, max_demo_len=20, **kw)


def test_z_inject_all_changes_output_and_gets_gradient():
    vm = _vm2(z_inject="all")
    o, a = torch.randn(2, 16, 36), torch.randn(2, 16, 4)
    z1, z2 = torch.randn(2, 4), torch.randn(2, 4)
    vm.eval()
    with torch.no_grad():
        d_all = (vm.act(o, a, z1) - vm.act(o, a, z2)).abs().max()
        vm.z_inj.weight.zero_(); vm.z_inj.bias.zero_()  # same z-change through the prefix token only
        d_pre = (vm.act(o, a, z1) - vm.act(o, a, z2)).abs().max()
    assert d_all > 0 and d_pre > 0
    vm2 = _vm2(z_inject="all").eval()
    vm2.act(o, a, z1).sum().backward()
    assert vm2.z_inj.weight.grad is not None and vm2.z_inj.weight.grad.abs().sum() > 0
    assert hasattr(_vm2(), "z_inj") is False


def test_z_inject_default_has_same_params_and_output_as_before():
    base = _vm2(); same = _vm2(z_inject="prefix", act_drop=0.0)
    o, a, z = torch.randn(2, 16, 36), torch.randn(2, 16, 4), torch.randn(2, 4)
    assert [k for k, _ in base.state_dict().items()] == [k for k, _ in same.state_dict().items()]
    with torch.no_grad():
        assert torch.equal(base.eval().act(o, a, z), same.eval().act(o, a, z))


def test_act_drop_one_ignores_actions_and_zero_is_identity():
    vm = _vm2(act_drop=1.0).eval()
    o, z = torch.randn(3, 16, 36), torch.randn(3, 4)
    a1, a2 = torch.randn(3, 16, 4), torch.randn(3, 16, 4)
    drop = torch.rand(3) < 1.0
    assert drop.all()
    with torch.no_grad():
        assert torch.equal(vm.act_train(o, a1, z, drop), vm.act_train(o, a2, z, drop))
        assert not torch.allclose(vm.act(o, a1, z), vm.act(o, a2, z), atol=1e-5)  # eval path still uses real actions
        # drop=False for all sequences == the plain path
        assert torch.equal(vm.act_train(o, a1, z, torch.zeros(3, dtype=torch.bool)), vm.act(o, a1, z))
        # mixed: only dropped sequences are action-independent
        mix = torch.tensor([True, False, True])
        p1, p2 = vm.act_train(o, a1, z, mix), vm.act_train(o, a2, z, mix)
        assert torch.equal(p1[mix], p2[mix]) and not torch.allclose(p1[1], p2[1], atol=1e-5)
    vm0 = _vm2(act_drop=0.0)
    assert not hasattr(vm0, "act_mask_emb")


def test_train_rejects_options_for_non_vector_regime():
    import subprocess
    r = subprocess.run([sys.executable, str(pathlib.Path(__file__).parents[1] / "scripts" / "train.py"), "--regime", "packed", "--act_drop", "0.5", "--out", "/nonexistent_dir_x/o"],
                       capture_output=True, text=True)
    assert r.returncode != 0 and "--regime vector only" in (r.stderr + r.stdout)


@pytest.mark.parametrize("kw", [dict(z_inject="all"), dict(act_drop=0.5), dict(z_inject="all", act_drop=0.5), dict()])
def test_checkpoint_roundtrips_new_options(kw, tmp_path):
    from iclsim import harness as Hh
    vm = _vm2(**kw)
    for p in vm.parameters():  # make every parameter distinguishable from a fresh init
        p.data.add_(0.01 * torch.randn_like(p))
    ck = dict(encoder=vm.encoder.state_dict(), z_proj=vm.z_proj.state_dict(), z_dim=4, pool="mean", max_demo_len=20, L=16,
              model=vm.policy.state_dict(), **vm.extra_state())
    if not kw:  # old-style checkpoint: no option keys at all
        for k in ("z_inject", "act_drop"):
            ck.pop(k)
    torch.save(ck, tmp_path / "c.pt")
    ck2 = torch.load(tmp_path / "c.pt", weights_only=False)
    vm2 = VectorModel.from_ckpt(ck2).eval()  # the loader used by evaluate.py
    assert vm2.z_inject == kw.get("z_inject", "prefix") and vm2.act_drop == kw.get("act_drop", 0.0)
    o, a = torch.randn(2, 16, 36), torch.randn(2, 16, 4)
    mu, sd = np.zeros(36, np.float32), np.ones(36, np.float32)
    vector_fn, act_fn = Hh.vector_fns(vm2, mu, sd, torch.device("cpu"))  # harness path
    vm.eval()
    with torch.no_grad():
        z = vm.encode(o[:, :10], a[:, :10], torch.ones(2, 10, dtype=torch.bool))
        ref = vm.act(o, a, z)
    z_h = vector_fn([(o[0, :10].numpy(), a[0, :10].numpy()), (o[1, :10].numpy(), a[1, :10].numpy())])
    assert np.allclose(z_h, z.numpy(), atol=1e-5)
    ctxs = [dict(obs=o[i].numpy(), act=a[i].numpy(), z=z_h[i]) for i in range(2)]
    assert np.allclose(act_fn(ctxs), ref[:, -1].numpy(), atol=1e-5)
    if kw.get("act_drop"):
        assert torch.equal(vm2.act_mask_emb, vm.act_mask_emb)
    # probe_vector.py loads the encoder only:
    assert torch.equal(VectorModel.from_ckpt(ck2, load_policy=False).encoder.out.weight, vm.encoder.out.weight)
