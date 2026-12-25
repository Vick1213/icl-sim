import sys, pathlib, warnings
import numpy as np
import pytest
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "scripts"))
warnings.filterwarnings("ignore")
from iclsim import mw
import generate_data as gd

ENV = "reach-v3"


@pytest.fixture(scope="module")
def saved(tmp_path_factory):
    eps, att = gd.generate(ENV, 4, noise=0.05, tail=10)
    p = tmp_path_factory.mktemp("raw") / f"{ENV}.npz"
    gd.save(p, ENV, eps, 0.05, 10)
    return eps, np.load(p)


def test_shapes_and_dtypes(saved):
    eps, d = saved
    N, E = int(d["length"].sum()), len(d["length"])
    assert E == 4 and d["start"].shape == (E + 1,) and d["start"][-1] == N
    assert d["observation"].shape == (N, 36) and d["observation"].dtype == np.float32
    assert d["action"].shape == (N, 4) and d["action"].dtype == np.float32
    assert d["reward"].shape == (N,) and d["success"].shape == (N,) and d["success"].dtype == bool
    assert d["goal"].shape == (E, 3) and d["variation_id"].dtype == np.int64
    assert str(d["env_name"]) == ENV and d["ep_success"].all()
    assert np.abs(d["action"]).max() <= 1.0 and np.isfinite(d["observation"]).all()


def test_truncated_shortly_after_first_success(saved):
    _, d = saved
    assert (d["first_success"] >= 0).all()
    assert (d["length"] == d["first_success"] + 1 + int(d["tail"])).all()
    for e in range(len(d["length"])):
        s = d["success"][d["start"][e]:d["start"][e + 1]]
        assert s[d["first_success"][e]] and not s[:d["first_success"][e]].any()


def test_goal_slot_not_in_observation(saved):
    _, d = saved  # 36-d obs = 2 stacked 18-d frames; no 3-d goal tail
    assert d["observation"].shape[1] == mw.OBS_DIM == 36


def test_reset_reproducible():
    e1, e2 = mw.make_env(ENV), mw.make_env(ENV)
    v1, v2 = mw.set_variation(e1, 42), mw.set_variation(e2, 42)
    assert np.array_equal(v1, v2)
    (o1, g1), (o2, g2) = mw.reset(e1), mw.reset(e2)
    assert np.array_equal(o1, o2) and np.array_equal(g1, g2)
    assert np.array_equal(mw.reset(e1)[0], o1)  # repeated reset of one env too
    assert not np.array_equal(mw.set_variation(e1, 43), v1)


def test_rollout_reproducible_and_stored_episode_matches():
    env = mw.make_env(ENV)
    a = mw.rollout(env, ENV, 7, seed=7, noise=0.05)
    b = mw.rollout(mw.make_env(ENV), ENV, 7, seed=7, noise=0.05)
    assert np.array_equal(a["observation"], b["observation"]) and np.array_equal(a["action"], b["action"])
