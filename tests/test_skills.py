"""Skill check (evals/skills.py): events are found in the real game's labels, and the scoring passes the real
frames (Oracle) and fails a frozen frame (CopyLast). Frames encode (episode, t) in a pixel so a fake referee
can read the labels back without the network."""

import numpy as np

import dreamcrafter.evals.skills as sk
from dreamcrafter.evals.models import CopyLast, Oracle

B, T1 = 3, 400


def fake_episodes():
    rng = np.random.default_rng(0)
    ep = {"inventory": np.zeros((B, T1, 12), np.int8), "vitals": np.full((B, T1, 4), 9, np.int8),
          "local_map": np.full((B, T1, 7, 9), 2, np.int8), "local_mobs": np.zeros((B, T1, 7, 9), np.int8),
          "light": np.ones((B, T1), np.float32), "position": np.zeros((B, T1, 2), np.int16),
          "direction": np.ones((B, T1), np.int8), "sleeping": np.zeros((B, T1), bool),
          "valid": np.ones((B, T1), bool), "actions": np.zeros((B, T1 - 1), np.int32)}
    ep["frame"] = np.zeros((B, T1, 63, 63, 3), np.uint8)
    for b in range(B):
        ep["frame"][b, :, 0, 0, 0] = b
        ep["frame"][b, :, 0, 1, 0] = np.arange(T1) // 256
        ep["frame"][b, :, 0, 2, 0] = np.arange(T1) % 256
        ep["inventory"][b, 50 + b:, sk.WOOD] = 1                         # chop at t = 50 + b
        ep["inventory"][b, 120:, sk.WOOD_PICKAXE] = 1                     # pickaxe at 120
        ep["actions"][b, 89] = sk.PLACE_TABLE                             # table at 90, next to the player
        ep["local_map"][b, 90:, 3, 5] = sk.TABLE
        ep["light"][b, 250:] = 0.2                                        # dusk at 250
        ep["actions"][b, 150:158] = rng.choice(sk.MOVES, 8)               # a walk ending at frame 158
        ep["position"][b, 151:, 0] = np.minimum(np.arange(1, T1 - 150), 8)
        ep["local_map"][b, 160:, 0, 0] = 4                                # terrain changes after the walk
    return ep


class FakeReferee:
    def __init__(self, ep):
        self.ep = ep

    def read(self, frames):
        f = frames.cpu().numpy()
        b, t = f[:, 0, 0, 0].astype(int), f[:, 0, 1, 0].astype(int) * 256 + f[:, 0, 2, 0].astype(int)
        import torch
        e = self.ep
        return {"block": torch.as_tensor(e["local_map"][b, t]), "block_conf": torch.ones(len(b), 7, 9),
                "inventory": torch.as_tensor(e["inventory"][b, t]), "vitals": torch.as_tensor(e["vitals"][b, t]),
                "direction": torch.as_tensor(e["direction"][b, t]), "light": torch.as_tensor(e["light"][b, t])}


def test_finds_each_event_once_per_episode():
    ev = sk.find_events(fake_episodes())
    assert ev["chop"] == [(b, 50 + b) for b in range(B)]
    assert ev["wood_pickaxe"] == [(b, 120) for b in range(B)]
    assert ev["place_table"] == [(b, 90) for b in range(B)]
    assert ev["night"] == [(b, 250) for b in range(B)]
    assert ev["walk"] and all(t == 158 for _, t in ev["walk"])


def test_real_frames_pass_and_a_frozen_frame_fails():
    ep = fake_episodes()
    ev = sk.find_events(ep)
    ref = FakeReferee(ep)
    for k in sk.EVENTS:
        lead, after = sk.WINDOWS[k]
        case = sk.make_case(ep, ev[k], lead, after)
        assert case["actions"].shape[1] == case["context"] - 1 + lead + after
        oracle = sk.score_event(k, Oracle(), ref, case, "cpu")
        frozen = sk.score_event(k, CopyLast(), ref, case, "cpu")
        assert oracle["pass"] == 1.0, (k, oracle)
        if k != "walk":                       # a frozen frame keeps the pre-walk terrain; covered below
            assert frozen["pass"] == 0.0, (k, frozen)
    walk = sk.make_case(ep, [(b, 162) for b in range(B)], 8, 0)   # terrain changed at 160: frozen must miss it
    assert sk.score_event("walk", CopyLast(), ref, walk, "cpu")["static_tile_acc"] < 1.0


class ShapeReferee:
    """Reads any frame: every label is a constant, so only shapes and plumbing are tested."""

    def read(self, frames):
        import torch
        n = len(frames)
        return {"block": torch.full((n, 7, 9), 2), "block_conf": torch.ones(n, 7, 9),
                "inventory": torch.zeros(n, 12, dtype=torch.long), "vitals": torch.zeros(n, 4, dtype=torch.long),
                "direction": torch.ones(n, dtype=torch.long), "light": torch.ones(n)}


def test_diagnosis_runs_one_step_from_real_frames():
    import torch

    from dreamcrafter.world_model.model import DreamConfig, DreamDenoiser
    from dreamcrafter.world_model.scoreboard import Scoreboard
    torch.manual_seed(0)
    d = DreamConfig(residual=True, sigma_offset_noise=0.0)
    den, sb = DreamDenoiser(d), Scoreboard(d.context, d.num_actions)
    ep = fake_episodes()
    ev = sk.find_events(ep)
    cases = {k: sk.make_case(ep, ev[k], *sk.WINDOWS[k]) for k in ("chop", "place_table", "wood_pickaxe", "walk")}
    res = sk.diagnose(den, sb, ShapeReferee(), cases, device="cpu", log=lambda m: None)
    assert set(res) == {"chop", "place_table", "wood_pickaxe", "walk"}
    assert 0 <= res["chop"]["scoreboard_item_right"] <= 1 and "drawing_table_shown" in res["place_table"]
    assert res["walk"]["n"] == B and res["walk"]["pixels_real_change"] >= 0
