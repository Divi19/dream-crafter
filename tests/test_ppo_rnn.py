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
