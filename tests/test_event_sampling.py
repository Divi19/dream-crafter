"""Event-weighted clip sampling (data/cache.py) and starting a fine-tune from saved weights (world_model/train.py)."""

import json

import numpy as np

from dreamcrafter.data.cache import ClipSampler, event_clip_starts

L, K = 8, 4


def make_cache(d, lengths=(60, 40)):
    N = sum(n + 1 for n in lengths)
    starts = np.cumsum([0] + [n + 1 for n in lengths])[:-1]
    state = np.zeros((N, 16), np.int8)
    action = np.zeros(N, np.int8)
    for s, n in zip(starts, lengths):
        action[s + n] = -1                                   # last frame of the episode
    e0 = starts[0]
    state[e0 + 20:e0 + 61, 4] = 1; action[e0 + 19] = 5      # chop: frame 20 has 1 wood
    state[e0 + 30:e0 + 61, 4] = 0; action[e0 + 29] = 8      # place table: wood back to 0 at frame 30
    action[e0 + 39] = 8                                      # a failed press (no change): not an event
    state[starts[1]:, 4] = 3                                 # episode 2 starts with 3 wood: no event at the boundary
    np.save(d / "state.npy", state); np.save(d / "action.npy", action)
    np.save(d / "frames.npy", np.zeros((N, 63, 63, 3), np.uint8)); np.save(d / "light.npy", np.ones(N, np.float16))
    np.save(d / "reward.npy", np.zeros(N, np.float16)); np.save(d / "done.npy", np.zeros(N, bool))
    (d / "meta.json").write_text(json.dumps({"starts": starts.tolist(), "lengths": list(lengths), "n_frames": N}))
    return state, action, starts, np.array(lengths)


def test_event_clips_put_each_event_among_the_predicted_frames(tmp_path):
    state, action, starts, lengths = make_cache(tmp_path)
    s, a = event_clip_starts(state, action, starts, lengths, L, K)
    assert sorted(set(a.tolist())) == [5, 8]
    for ev, act in [(20, 5), (30, 8)]:
        got = sorted(s[a == act].tolist())
        assert got == [ev - K - j for j in range(L - K)][::-1], got   # event at clip frames K .. L-1


def test_sampler_draws_the_event_share_split_evenly_by_action(tmp_path):
    make_cache(tmp_path)
    smp = ClipSampler(tmp_path, length=L, batch=40, seed=0, event_frac=0.5, context=K)
    assert smp.event_counts == {5: 4, 8: 4}
    starts = [smp.next() for _ in range(5)]
    assert all(b["frames"].shape == (40, L, 63, 63, 3) for b in starts)
    plain = ClipSampler(tmp_path, length=L, batch=40, seed=0)
    assert not hasattr(plain, "event_types")


def test_fine_tune_starts_from_saved_weights(tmp_path):
    import torch

    from dreamcrafter.world_model.model import DreamConfig, DreamDenoiser
    from dreamcrafter.world_model.scoreboard import Scoreboard
    from dreamcrafter.world_model.train import TrainConfig, train_dream
    cache = tmp_path / "cache"; cache.mkdir(); make_cache(cache)
    d = DreamConfig(residual=True, sigma_offset_noise=0.0)
    torch.manual_seed(1)
    den, sb = DreamDenoiser(d), Scoreboard(d.context, d.num_actions)
    w = tmp_path / "w.pt"
    torch.save({"den": den.state_dict(), "sb": sb.state_dict(), "step": 7}, w)
    logs = []
    tc = TrainConfig(run="ft", steps=2, batch=2, ar_steps=4, lr=0.0, sb_lr=0.0, warmup=1, amp="off", log_every=1,
                     ckpt_every_s=1e9, eval_every=100, event_frac=0.5, init_weights=str(w))
    den2, sb2 = train_dream(tc, cache, tmp_path / "run", dcfg=d, device="cpu", log=logs.append)
    assert any("starting from weights" in m for m in logs) and any("event clips by action" in m for m in logs)
    # lr 0 (weight decay scales with lr): the weights are exactly the saved ones
    assert all(torch.equal(p, q) for p, q in zip(den2.parameters(), den.parameters()))
