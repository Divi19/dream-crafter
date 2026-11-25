"""Step 7 dream environment: the GPU HUD equals compose_hud, and the batched dream runs (with the map memory) on a
tiny fake frame cache. Needs DIAMOND's blocks (DIAMOND_SRC)."""
import json
import os
import pathlib

import numpy as np
import pytest

torch = pytest.importorskip("torch")
ROOT = pathlib.Path(__file__).resolve().parents[1]
os.environ.setdefault("DIAMOND_SRC", str(ROOT / "third_party" / "diamond" / "src"))
if not (pathlib.Path(os.environ["DIAMOND_SRC"]) / "models" / "blocks.py").exists():
    pytest.skip("DIAMOND checkout not found (set DIAMOND_SRC)", allow_module_level=True)


def test_gpu_hud_matches_compose_hud():
    from dreamcrafter.agents.dreamenv import GpuHud
    from dreamcrafter.world_model.hud import compose_hud

    v = np.random.default_rng(0).integers(0, 10, (8, 16))
    got = GpuHud("cpu")(torch.as_tensor(v))
    ref = torch.as_tensor(compose_hud(v)).permute(0, 3, 1, 2).float() / 127.5 - 1
    assert torch.allclose(got, ref)


def _fake_cache(d: pathlib.Path, eps=3, L=20):
    g = np.random.default_rng(0)
    N = eps * (L + 1)
    np.save(d / "frames.npy", g.integers(0, 256, (N, 63, 63, 3), dtype=np.uint8))
    np.save(d / "state.npy", g.integers(0, 10, (N, 16)).astype(np.int8))
    np.save(d / "action.npy", g.integers(0, 17, N).astype(np.int8))
    np.save(d / "pos.npy", np.clip(32 + g.integers(-3, 4, (N, 2)), 0, 63).astype(np.int16))
    (d / "meta.json").write_text(json.dumps({"n_frames": N, "starts": [i * (L + 1) for i in range(eps)],
                                             "lengths": [L] * eps, "episode_index": list(range(eps))}))


@pytest.mark.parametrize("memory", [False, True])
def test_dream_env_steps(tmp_path, memory):
    from dreamcrafter.agents.dreamenv import DreamEnv, StartSampler
    from dreamcrafter.export.dream_onnx import random_dream

    _fake_cache(tmp_path)
    den, sb = random_dream(0, memory=memory)
    env = DreamEnv(den, sb, StartSampler(tmp_path, den.cfg.context), batch=5, device="cpu")
    obs = env.reset()
    assert obs.shape == (5, 6, 63, 63)
    for _ in range(3):
        obs, r, p_end = env.step(torch.randint(0, 17, (5,)))
    assert obs.shape == (5, 6, 63, 63) and r.shape == (5,) and ((p_end >= 0) & (p_end <= 1)).all()
    assert obs.abs().max() <= 1


def test_copier_trains_on_expert_steps(tmp_path):
    from dreamcrafter.agents.copier import BCSampler, train_copier

    _fake_cache(tmp_path, eps=6)
    policy = np.array([0, 1, 0, 2, 0, 0])                 # episodes 0, 2, 4, 5 are expert
    s = BCSampler(tmp_path, policy, batch=4)
    b = s.next()
    assert b["frames"].shape == (4, 2, 63, 63, 3) and b["action"].max() < 17
    pol, info = train_copier(tmp_path, policy, steps=3, batch=4, device="cpu", val_every=3, log=lambda m: None)
    assert len(info["history"]) == 1 and np.isfinite(info["history"][0]["val_loss"])


def test_lambda_returns_simple():
    from dreamcrafter.agents.practicer import lambda_returns

    r = torch.tensor([[1.0], [0.0]]); c = torch.ones(2, 1); v = torch.tensor([[0.0], [0.0], [10.0]])
    G = lambda_returns(r, c, v, gamma=0.5, lam=1.0)        # lam=1: plain discounted return bootstrapped from V(s_H)
    assert torch.allclose(G[:, 0], torch.tensor([1 + 0.5 * 0.5 * 10, 0.5 * 10]))


def test_practicer_update_runs(tmp_path):
    from dreamcrafter.agents.dreamenv import DreamEnv, StartSampler
    from dreamcrafter.agents.practicer import Practicer
    from dreamcrafter.export.dream_onnx import random_dream

    _fake_cache(tmp_path)
    den, sb = random_dream(0, memory=True)
    env = DreamEnv(den, sb, StartSampler(tmp_path, den.cfg.context), batch=3, device="cpu")
    p = Practicer(env, horizon=3, device="cpu")
    before = [q.detach().clone() for q in p.pol.parameters()]
    out = p.step()
    assert out["update"] == 1 and np.isfinite(out["loss_v"]) and sum(out["actions"]) == 9
    assert any((q - b).abs().max() > 0 for q, b in zip(p.pol.parameters(), before))
    p2 = Practicer(env, horizon=3, device="cpu"); p2.load_state_dict(p.state_dict()); assert p2.update == 1


def test_copier_block_reads_match_single_reads(tmp_path):
    from dreamcrafter.agents.copier import BCSampler

    _fake_cache(tmp_path, eps=6)
    s = BCSampler(tmp_path, np.zeros(6, int), batch=40)
    s.BLOCK = 8
    s.rng = np.random.default_rng(3)
    b = s.next()
    s.rng = np.random.default_rng(3)
    anchors = s.rng.integers(len(s.idx) - 8, size=5)
    j = (anchors[:, None] + np.arange(8)[None]).ravel()
    assert np.array_equal(b["frames"][:, 1], np.asarray(s.frames[s.idx[j]]))
    assert np.array_equal(b["frames"][:, 0], np.asarray(s.frames[s.prev[j]]))
    assert np.array_equal(b["action"], s.action[j])


def test_auroc():
    from dreamcrafter.agents.dream_checks import auroc

    assert auroc(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert auroc(np.array([0, 1]), np.array([0.5, 0.5])) == 0.5


def test_scoreboard_accuracy_runs(tmp_path):
    from dreamcrafter.agents.dream_checks import scoreboard_accuracy
    from dreamcrafter.world_model.scoreboard import Scoreboard

    _fake_cache(tmp_path, eps=4)
    np.save(tmp_path / "reward.npy", np.tile(np.array([0, 1, 0.1, 0], np.float16), 21))
    done = np.zeros(84, bool); done[[19, 40]] = True
    np.save(tmp_path / "done.npy", done)
    out = scoreboard_accuracy(Scoreboard(4, 20), tmp_path, device="cpu", batch=16)
    assert out["transitions"] == 4 * (20 - 3) and out["achievement_events"] > 0 and out["deaths"] == 2
    assert 0 <= out["death_auroc"] <= 1


def test_start_window_starts_at_episode_beginnings(tmp_path):
    from dreamcrafter.agents.dreamenv import StartSampler

    _fake_cache(tmp_path, eps=3, L=20)
    s = StartSampler(tmp_path, 4, start_window=1)
    frames = np.load(tmp_path / "frames.npy")
    starts = {0, 21, 42}
    for _ in range(5):
        b = s.next(6)
        for f in b["frames"][:, 0]:
            hit = [i for i in starts if np.array_equal(frames[i], f)]
            assert hit, "context does not start at an episode's first frame"


def test_practicer_from_copier_with_kl(tmp_path):
    from dreamcrafter.agents.dreamenv import DreamEnv, StartSampler
    from dreamcrafter.agents.policy import Policy
    from dreamcrafter.agents.practicer import Practicer
    from dreamcrafter.export.dream_onnx import random_dream

    _fake_cache(tmp_path)
    den, sb = random_dream(0, memory=True)
    env = DreamEnv(den, sb, StartSampler(tmp_path, den.cfg.context), batch=3, device="cpu", steps=1)
    start = Policy().state_dict()
    for k in start:                                     # a non-uniform starting policy
        if k.endswith("pi.bias"):
            start[k] = torch.linspace(-1, 1, 17)
    p = Practicer(env, horizon=2, device="cpu", init_policy=start, kl_coef=0.1)
    out = p.step()
    assert np.isfinite(out["kl_to_start"]) and out["kl_to_start"] >= 0


def test_practicer_local_paths_have_no_subfolders():
    from dreamcrafter.agents.practicer import local_path

    assert local_path("07b/sweep_h15", "_ck.pt") == "/content/07b_sweep_h15_ck.pt"
