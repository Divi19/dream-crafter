"""Step 7b recurrent PPO (Dedieu et al.'s best model-free agent): runs end to end on CPU with a tiny config;
GAE and GRU resets behave."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("jax")


def test_gae_matches_hand_computation():
    from dreamcrafter.agents.ppo_rnn import gae

    r = torch.tensor([[1.0], [0.0]]); v = torch.tensor([[0.5], [0.2]]); d = torch.tensor([[False], [True]])
    adv, ret = gae(r, v, d, torch.tensor([9.0]), gamma=0.5, lam=1.0)
    # step 1 ends the episode: no bootstrap from v_last; step 0 bootstraps through step 1
    assert torch.allclose(adv[1], torch.tensor([0.0 - 0.2]))
    assert torch.allclose(adv[0], torch.tensor([1.0 + 0.5 * 0.2 - 0.5 + 0.5 * (-0.2)]))


def test_unroll_matches_step_with_resets():
    from dreamcrafter.agents.ppo_rnn import ImpalaGRU, PPOConfig

    cfg = PPOConfig(hidden=8, head=16, channels=(8, 8, 8))
    net = ImpalaGRU(cfg).eval()
    x = torch.rand(3, 2, 3, 63, 63); resets = torch.tensor([[True, True], [False, True], [False, False]])
    h0 = torch.randn(2, 8)
    lu, vu = net.unroll(x, h0, resets)
    h = h0
    for t in range(3):
        l, v, h = net.step(x[t], h, resets[t])
        assert torch.allclose(l, lu[t], atol=1e-5) and torch.allclose(v, vu[t], atol=1e-5)


def test_train_and_evaluate_tiny():
    from dreamcrafter.agents.ppo_rnn import PPOConfig, evaluate_recurrent, train

    cfg = PPOConfig(total_steps=16, n_env=2, t_env=4, minibatches=2, epochs=1, hidden=8, head=16, channels=(8, 8, 8))
    calls = []
    out = train(cfg, seed=0, device="cpu", log=lambda m: None, imagine=lambda net, learner, t: calls.append(t) or {"imagined_frames": 0})
    assert calls == [8, 16] and len(out["history"]) >= 1
    r = evaluate_recurrent(out["net"], n_episodes=2, max_steps=5, device="cpu")
    assert r["episodes"] == 2 and "score" in r


def test_dyna_end_to_end_tiny():
    """Real PPO + online dream training + imagined PPO updates, on CPU with tiny settings."""
    import os
    import pathlib

    root = pathlib.Path(__file__).resolve().parents[1]
    os.environ.setdefault("DIAMOND_SRC", str(root / "third_party" / "diamond" / "src"))
    if not (pathlib.Path(os.environ["DIAMOND_SRC"]) / "models" / "blocks.py").exists():
        pytest.skip("DIAMOND checkout not found")
    from dreamcrafter.agents.dyna import Dyna, DynaConfig
    from dreamcrafter.agents.ppo_rnn import PPOConfig, train

    cfg = PPOConfig(total_steps=64, n_env=2, t_env=8, minibatches=2, epochs=1, hidden=8, head=16, channels=(8, 8, 8))
    dyna = Dyna(DynaConfig(capacity=200, warmup=32, horizon=2, ac_updates=1, wm_updates=1, wm_batch=2, wm_ar=1, wm_prefix=1,
                           sampler_steps=1, min_wm_steps=1), n_env=2, total_steps=64, device="cpu")
    logs = []
    out = train(cfg, seed=0, device="cpu", log=logs.append, imagine=dyna, on_step=dyna.on_step)
    assert dyna.replay.size() == 32 and dyna.wm_steps >= 3 and dyna.imagined > 0
    b = dyna.replay.sample(3, 4)
    assert b["frames"].shape == (3, 4, 63, 63, 3) and b["action"].shape == (3, 3)
    # the stored HUD numbers belong to the stored frame: health is shown in the first HUD slot
    assert (dyna.replay.state[:, :dyna.replay.size(), 0] > 0).all()


def test_ppo_ratio_is_one_before_the_update():
    """The log-probabilities stored while acting must equal the ones the update recomputes (ratio 1 on the first
    minibatch). BatchNorm broke this (eval vs train mode) and collapsed the policy in the first real run."""
    from dreamcrafter.agents.ppo_rnn import CraftaxVec, ImpalaGRU, PPOConfig, PPOLearner, collect

    cfg = PPOConfig(n_env=2, t_env=5, hidden=8, head=16, channels=(8, 8, 8))
    net = ImpalaGRU(cfg)
    learner = PPOLearner(net, cfg, "cpu")
    env = CraftaxVec(2, seed=0, device="cpu")
    batch, *_ = collect(env, net, net.initial(2, "cpu"), learner, 5, torch.ones(2, dtype=torch.bool))
    net.train()
    with torch.no_grad():
        logits, _ = net.unroll(batch["obs"], batch["h0"], batch["resets"])
    logp = torch.log_softmax(logits.float(), -1).gather(-1, batch["actions"][..., None]).squeeze(-1)
    assert torch.allclose(logp, batch["logp"], atol=1e-5)


def test_policy_starts_near_uniform():
    """Default config: the policy's first output is close to uniform (small actor init), so the first PPO update
    cannot make it deterministic (default init gave KL ~15 on the first update and collapsed the policy)."""
    from dreamcrafter.agents.ppo_rnn import ImpalaGRU, PPOConfig

    cfg = PPOConfig(hidden=32, head=256, channels=(16, 16, 32))
    net = ImpalaGRU(cfg)
    logits, _, _ = net.step(torch.rand(4, 3, 63, 63), net.initial(4, "cpu"))
    ent = -(torch.softmax(logits, -1) * torch.log_softmax(logits, -1)).sum(-1)
    assert float(ent.min()) > 0.99 * float(np.log(17))
