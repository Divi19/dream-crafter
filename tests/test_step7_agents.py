"""CPU tests for Step 7 (copier vs. practicer) with a tiny randomly initialised dream.

Needs DIAMOND's blocks (DIAMOND_SRC, or third_party/diamond/src next to the repo) and craftax.
Run: DIAMOND_SRC=... python -m pytest tests/test_step7_agents.py -q
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
if "DIAMOND_SRC" not in os.environ:
    os.environ["DIAMOND_SRC"] = str(REPO / "third_party" / "diamond" / "src")
if not (Path(os.environ["DIAMOND_SRC"]) / "models" / "blocks.py").exists():
    pytest.skip("DIAMOND checkout not found (set DIAMOND_SRC)", allow_module_level=True)

from dreamcrafter.agents.copier import BCConfig, bc_batch, train_copier  # noqa: E402
from dreamcrafter.agents.dream_env import DreamEnv, DreamEnvConfig, StartPool, TorchHud  # noqa: E402
from dreamcrafter.agents.policy import PixelPolicy, PolicyConfig, load_policy  # noqa: E402
from dreamcrafter.agents.practicer import PPOConfig, gae, train_practicer  # noqa: E402
from dreamcrafter.world_model.hud import N_SLOTS  # noqa: E402
from dreamcrafter.world_model.model import DreamConfig, DreamDenoiser  # noqa: E402
from dreamcrafter.world_model.scoreboard import Scoreboard  # noqa: E402

K = 4


def tiny_dream(seed=0):
    torch.manual_seed(seed)
    dcfg = DreamConfig(context=K, cond_channels=32, depths=[1, 1], channels=[8, 8], attn_depths=[0, 0], residual=True,
                       sigma_offset_noise=0.0)
    return DreamDenoiser(dcfg).eval(), Scoreboard(K, 20, width=8, hidden=32).eval()


def random_hud(seed=0):
    rng = np.random.default_rng(seed)
    positions = [(i // 9, i % 9) for i in range(N_SLOTS)]
    return TorchHud(rng.integers(0, 256, (14, 63, 3), np.uint8), rng.integers(0, 256, (16, 10, 7, 7, 3), np.uint8),
                    positions, "cpu")


def fake_cache(tmp: Path, episodes=(30, 12, 50), seed=0) -> Path:
    """A frame cache in dreamcrafter.data.cache's on-disk format, with random content."""
    rng = np.random.default_rng(seed)
    N = sum(L + 1 for L in episodes)
    starts, c = [], 0
    for L in episodes:
        starts.append(c)
        c += L + 1
    act = rng.integers(0, 20, N).astype(np.int8)
    for s, L in zip(starts, episodes):
        act[s + L] = -1
    np.save(tmp / "frames.npy", rng.integers(0, 256, (N, 63, 63, 3), np.uint8))
    np.save(tmp / "state.npy", rng.integers(0, 10, (N, 16)).astype(np.int8))
    np.save(tmp / "light.npy", np.ones(N, np.float16))
    np.save(tmp / "action.npy", act)
    np.save(tmp / "reward.npy", np.zeros(N, np.float16))
    np.save(tmp / "done.npy", np.zeros(N, bool))
    (tmp / "meta.json").write_text(json.dumps({"n_frames": N, "episodes": len(episodes), "starts": starts,
                                               "lengths": list(episodes), "episode_index": list(range(len(episodes))),
                                               "seed": seed}))
    return tmp


def make_env(cache, n=6, seed=0, frame_stack=1, horizon=5):
    den, sb = tiny_dream()
    pool = StartPool.from_cache(cache, size=16, context=K, seed=0, device="cpu")
    cfg = DreamEnvConfig(num_envs=n, frame_stack=frame_stack, horizon=horizon, seed=seed, end_threshold=0.5)
    return DreamEnv(den, sb, pool, cfg, hud=random_hud(), device="cpu")


# ---------------------------------------------------------------------------------------------------
def test_policy_shapes_and_roundtrip(tmp_path):
    for F in (1, 2):
        p = PixelPolicy(PolicyConfig(frame_stack=F))
        obs = torch.randint(0, 256, (5, F, 63, 63, 3), dtype=torch.uint8)
        logits, v = p(obs)
        assert logits.shape == (5, 17) and v.shape == (5,)
        a, _ = p.act(obs)
        assert a.shape == (5,) and int(a.max()) < 17
    from dreamcrafter.agents.policy import save_policy
    save_policy(p, tmp_path / "p.pt")
    q = load_policy(tmp_path / "p.pt")
    assert torch.equal(q(obs)[0], p.eval()(obs)[0])


def test_start_pool_layout(tmp_path):
    cache = fake_cache(tmp_path)
    for mode in ("anywhere", "episode_start"):
        pool = StartPool.from_cache(cache, size=20, context=K, mode=mode, seed=1, device="cpu")
        assert pool.frames.shape == (20, K, 63, 63, 3) and pool.frames.dtype == torch.uint8
        assert pool.state.shape == (20, 16) and pool.actions.shape == (20, K - 1)
        assert int(pool.actions.min()) >= 0           # a window never runs past an episode's last frame
    # windows are consecutive frames of the cache, with the state of the last frame
    a = {k: np.load(cache / f"{k}.npy") for k in ["frames", "state", "action"]}
    pool = StartPool.from_cache(cache, size=5, context=K, mode="episode_start", seed=2, device="cpu")
    meta = json.loads((cache / "meta.json").read_text())
    for i in range(5):
        s = next(s for s in meta["starts"] if np.array_equal(a["frames"][s], pool.frames[i, 0].numpy()))
        assert np.array_equal(a["frames"][s:s + K], pool.frames[i].numpy())
        assert np.array_equal(a["state"][s + K - 1], pool.state[i].numpy())
        assert np.array_equal(a["action"][s:s + K - 1], pool.actions[i].numpy())


def test_torch_hud_matches_numpy_compose():
    """TorchHud with the real atlas draws exactly what world_model.hud.compose_hud draws."""
    pytest.importorskip("craftax")
    from dreamcrafter.agents.dream_env import model_to_u8
    from dreamcrafter.world_model.hud import compose_hud
    hud = TorchHud.from_game("cpu")
    vals = np.random.default_rng(0).integers(0, 10, (7, 16))
    got = model_to_u8(hud(torch.as_tensor(vals))).numpy()
    assert np.array_equal(got, compose_hud(vals))


def test_dream_env_shapes_and_resets(tmp_path):
    env = make_env(fake_cache(tmp_path), n=6, frame_stack=2, horizon=3)
    obs = env.reset()
    assert obs.shape == (6, 2, 63, 63, 3) and obs.dtype == torch.uint8
    for t in range(1, 8):
        obs, r, done, trunc, info = env.step(torch.randint(0, 17, (6,)))
        assert obs.shape == (6, 2, 63, 63, 3) and r.shape == (6,) and done.dtype == torch.bool
        assert info["final_obs"].shape == obs.shape
        assert not bool((done & trunc).any())
        assert int(env.t.max()) < 3                     # horizon cap resets every env by step 3
        assert torch.allclose(r, torch.round(r / 0.1) * 0.1)
    # HUD rows of the newest frame are drawn from the scoreboard numbers
    from dreamcrafter.agents.dream_env import model_to_u8
    hud = model_to_u8(env.hud(env.state))
    alive = env.t > 0
    assert torch.equal(obs[alive, -1, 49:], hud[alive])


def test_dream_env_deterministic_given_seed(tmp_path):
    cache = fake_cache(tmp_path)
    runs = []
    for _ in range(2):
        env = make_env(cache, n=4, seed=7)
        g = torch.Generator().manual_seed(3)
        out = [env.reset()]
        for _ in range(6):
            o, r, d, tr, _ = env.step(torch.randint(0, 17, (4,), generator=g))
            out += [o, r, d, tr]
        runs.append(out)
    for x, y in zip(*runs):
        assert torch.equal(x, y)
    env = make_env(cache, n=4, seed=8)
    assert not torch.equal(env.reset(), runs[0][0]) or not torch.equal(env.step(torch.zeros(4, dtype=torch.long))[0], runs[0][1])


def test_gae_matches_reference():
    rng = np.random.default_rng(0)
    T, N, g, lam = 5, 3, 0.9, 0.8
    r, v, d, lv = rng.normal(size=(T, N)), rng.normal(size=(T, N)), rng.random((T, N)) < 0.3, rng.normal(size=N)
    adv, ret = gae(*(torch.tensor(x) for x in (r, v, d, lv)), g, lam)
    ref = np.zeros((T, N))
    last = np.zeros(N)
    for t in reversed(range(T)):
        nv = lv if t == T - 1 else v[t + 1]
        delta = r[t] + g * nv * (1 - d[t]) - v[t]
        last = delta + g * lam * (1 - d[t]) * last
        ref[t] = last
    assert np.allclose(adv.numpy(), ref) and np.allclose(ret.numpy(), ref + v)


def test_practicer_runs_and_is_deterministic(tmp_path):
    (tmp_path / "c").mkdir()
    cache = fake_cache(tmp_path / "c")
    cfg = PPOConfig(total_frames=3 * 4 * 6, num_steps=4, num_minibatches=2, update_epochs=2, eval_every=2, seed=0)
    evals = []
    p1 = train_practicer(cfg, make_env(cache), tmp_path / "r1", device="cpu",
                         eval_fn=lambda pol, u, f: evals.append((u, f)) or {"update": u}, log=lambda m: None)
    p2 = train_practicer(cfg, make_env(cache), tmp_path / "r2", device="cpu", log=lambda m: None)
    lines = [json.loads(x) for x in (tmp_path / "r1" / "metrics.jsonl").read_text().splitlines()]
    assert [x["update"] for x in lines] == [1, 2, 3]
    assert all(np.isfinite(x["pg"]) and np.isfinite(x["vf"]) for x in lines)
    assert evals == [(2, 48), (3, 72)]
    assert (tmp_path / "r1" / "eval_3.json").exists() and (tmp_path / "r1" / "policy.pt").exists()
    for a, b in zip(p1.state_dict().values(), p2.state_dict().values()):
        assert torch.equal(a, b)
    torch.manual_seed(0)
    fresh = PixelPolicy(cfg.policy)                        # the same initial weights: training changed them
    assert any(not torch.equal(a, b) for a, b in zip(p1.state_dict().values(), fresh.state_dict().values()))
    # resume: a finished run does nothing more
    p3 = train_practicer(cfg, make_env(cache), tmp_path / "r1", device="cpu", log=lambda m: None)
    assert torch.equal(next(iter(p3.state_dict().values())), next(iter(p1.state_dict().values())))


def test_copier_trains_on_cache(tmp_path):
    (tmp_path / "c").mkdir()
    cache = fake_cache(tmp_path / "c")
    from dreamcrafter.data.cache import ClipSampler
    b = ClipSampler(cache, length=3, batch=8, seed=0).next()
    obs, tgt, valid = bc_batch(b, 2, "cpu")
    assert obs.shape == (8, 2, 63, 63, 3) and tgt.shape == (8,)
    assert torch.equal(valid, torch.as_tensor(b["action"][:, 1] < 17))
    cfg = BCConfig(steps=6, batch=8, log_every=3, eval_every=6, warmup=1)
    seen = []
    p = train_copier(cfg, cache, tmp_path / "bc", device="cpu", eval_fn=lambda pol, s: seen.append(s) or {"s": s},
                     log=lambda m: None)
    assert seen == [6] and (tmp_path / "bc" / "policy.pt").exists()
    lines = [json.loads(x) for x in (tmp_path / "bc" / "metrics.jsonl").read_text().splitlines()]
    assert [x["step"] for x in lines] == [3, 6] and all(np.isfinite(x["loss_bc"]) for x in lines)
    # the copier can overfit a fixed batch (the loss goes down)
    torch.manual_seed(0)
    q = PixelPolicy(PolicyConfig(frame_stack=2))
    opt = torch.optim.Adam(q.parameters(), 1e-3)
    from dreamcrafter.agents.copier import bc_loss
    l0 = None
    for _ in range(30):
        loss, _ = bc_loss(q, obs, tgt, valid)
        l0 = l0 if l0 is not None else float(loss.detach())
        opt.zero_grad(); loss.backward(); opt.step()
    assert float(loss.detach()) < 0.5 * l0
    assert isinstance(p, PixelPolicy)


def test_real_game_eval_runs():
    pytest.importorskip("craftax")
    from dreamcrafter.agents.real_eval import evaluate_policy
    torch.manual_seed(0)
    p = PixelPolicy(PolicyConfig(frame_stack=2))
    r = evaluate_policy(p, num_episodes=3, max_steps=20, device="cpu")
    assert len(r["success_rates"]) == 22 and r["steps_run"] == 20
    assert 0 <= r["score"] <= 100 and r["length_mean"] <= 20
    r2 = evaluate_policy(p, num_episodes=3, max_steps=20, device="cpu")
    assert r2["return_mean"] == r["return_mean"] and r2["success_rates"] == r["success_rates"]
    rnd = evaluate_policy(None, num_episodes=3, max_steps=20, device="cpu")
    assert rnd["agent"] == "random"
