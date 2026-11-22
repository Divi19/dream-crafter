"""Skill check for Step 4's "done when": can you walk, chop trees, place a table, make a wooden pickaxe and
see night fall in the dream, with the inventory right?

Events are found in REAL recorded evaluation-world episodes (held-out worlds), not scripted: the first
`window` steps of each episode are rendered once with full labels, and every step where an event happens
in the real game becomes a case. The model gets K real context frames that end `lead` steps before the
event, plus the real actions, and must dream the event itself. The referee reads the dream frames.

    events                    the real game shows, at frame t ...
      chop                    wood count goes up
      place_table             a crafting table appears next to the player (action PLACE_TABLE)
      wood_pickaxe            wooden pickaxe count goes up
      walk                    (window of >= 6 moves that changed the position) terrain after the walk
      night                   light falls below 0.5 (dusk); checked over a long dream across dusk

    scores per event (share of cases, with the frame offset allowed in `slack`):
      chop / wood_pickaxe     dream's count of that item reaches the real new count within `slack` frames
                              of the event and stays right `after` frames later
      place_table             a table tile within 1 tile of the player within `slack` frames, still there later
      walk                    static-terrain accuracy right after the walk
      night                   referee light at the deepest real-night frame is below 0.5

CopyLast (a frozen frame) should fail every event; Oracle (the real frames) must pass all of them, which
checks the scoring itself.
"""

from __future__ import annotations

import numpy as np

from dreamcrafter.evals.cases import render_cases
from dreamcrafter.evals.suite import CENTER, read_frames, static_mask

WOOD, WOOD_PICKAXE = 0, 6
TABLE = 11
PLACE_TABLE = 8
MOVES = (1, 2, 3, 4)
EVENTS = ("chop", "place_table", "wood_pickaxe", "walk", "night")


def render_episode_starts(shard: dict, n_episodes: int, window: int = 1023, chunk: int = 16, seed: int = 0) -> dict:
    """Frames + labels of the first `window` steps of `n_episodes` evaluation episodes (longest-first pool)."""
    rng = np.random.default_rng(seed)
    L = shard["length"].astype(np.int64)
    pool = np.nonzero(L >= 300)[0]
    idx = np.sort(rng.choice(pool, size=min(n_episodes, len(pool)), replace=False))
    parts = []
    for c in range(0, len(idx), chunk):
        ii = idx[c:c + chunk]
        acts = np.zeros((len(ii), window), np.int32)
        for j, i in enumerate(ii):
            a = shard["actions_flat"][shard["offsets"][i]:shard["offsets"][i + 1]][:window]
            acts[j, :len(a)] = a
        r = render_cases(shard["world_keys"][ii], shard["episode_keys"][ii], shard["scenario"][ii], acts,
                         np.zeros(len(ii), np.int64), window)
        r["valid"] = np.arange(window + 1)[None] <= L[ii][:, None]
        parts.append(r)
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    out["episode_index"] = idx
    return out


def find_events(ep: dict, context: int = 4, lead: int = 8, after: int = 10, night_lead: int = 40,
                night_after: int = 80) -> dict[str, list[tuple[int, int]]]:
    """(episode row, frame t of the event) for every event with room for its window."""
    inv, mp, light, acts, pos, valid = (ep[k] for k in ["inventory", "local_map", "light", "actions", "position", "valid"])
    B, T1 = inv.shape[:2]
    near = mp[:, :, CENTER[0] - 1:CENTER[0] + 2, CENTER[1] - 1:CENTER[1] + 2]
    has_table = (near == TABLE).any((2, 3))
    ev = {k: [] for k in EVENTS}
    for b in range(B):
        for t in range(context + lead, T1 - after):
            if not valid[b, t + after]:
                break
            if inv[b, t, WOOD] > inv[b, t - 1, WOOD]:
                ev["chop"].append((b, t))
            if acts[b, t - 1] == PLACE_TABLE and has_table[b, t] and not has_table[b, t - 1]:
                ev["place_table"].append((b, t))
            if inv[b, t, WOOD_PICKAXE] > inv[b, t - 1, WOOD_PICKAXE]:
                ev["wood_pickaxe"].append((b, t))
        # walk: the window [s, s + 8) of actions is all moves and changed the position >= 6 times
        is_move, s = np.isin(acts[b], MOVES), context
        while s < T1 - 9:                       # non-overlapping walks, at least 25 steps apart
            if valid[b, s + 8] and is_move[s:s + 8].all() and \
                    (np.abs(np.diff(pos[b, s:s + 9].astype(int), axis=0)).sum(-1) > 0).sum() >= 6:
                ev["walk"].append((b, s + 8))
                s += 25
            else:
                s += 1
        for t in range(context + night_lead, T1 - night_after):
            if not valid[b, t + night_after]:
                break
            if light[b, t - 1] >= 0.5 > light[b, t]:
                ev["night"].append((b, t))
    return ev


def make_case(ep: dict, picks: list[tuple[int, int]], lead: int, after: int, context: int = 4) -> dict:
    """Window per pick: context frames end `lead` frames before the event; the dream runs to event + after.
    In the case, the event is at dream index lead - 1 (frame index context + lead - 1)."""
    rows = np.array([b for b, _ in picks])
    s = np.array([t - lead - context + 1 for _, t in picks])
    T = lead + after                                   # dreamed frames
    span = np.arange(context + T)
    real = {k: np.stack([v[b, si + span] for b, si in zip(rows, s)]) for k, v in ep.items()
            if isinstance(v, np.ndarray) and v.ndim >= 2 and v.shape[1] == ep["inventory"].shape[1]}
    acts = np.stack([ep["actions"][b, si:si + context - 1 + T] for b, si in zip(rows, s)])
    return {"context": context, "actions": acts, "real": real, "event_index": context + lead - 1}


def _first_true_within(ok: np.ndarray, start: int, slack: int) -> np.ndarray:
    return ok[:, start:start + slack + 1].any(1)


def score_event(kind: str, model, referee, case: dict, device: str, slack: int = 2) -> dict:
    K = case["context"]
    dream = model.rollout(case["real"]["frame"][:, :K], case["actions"], case)      # dream frame j = case frame K + j
    r = read_frames(referee, dream, device)
    real = case["real"]
    e = case["event_index"] - K                                                      # event, in dream indices
    last = dream.shape[1] - 1
    if kind in ("chop", "wood_pickaxe"):
        slot = WOOD if kind == "chop" else WOOD_PICKAXE
        target = real["inventory"][:, K + e, slot].clip(0, 9)
        ok = r["inventory"][..., slot] >= target[:, None]
        shown = _first_true_within(ok, e, slack)
        kept = r["inventory"][:, last, slot] == real["inventory"][:, K + last, slot].clip(0, 9)
        before = (r["inventory"][:, max(e - 2, 0), slot] < target)            # not there too early
        return {"n": len(shown), "shown": float(shown.mean()), "kept_at_end": float(kept.mean()),
                "not_early": float(before.mean()), "pass": float((shown & kept).mean())}
    if kind == "place_table":
        near = r["block"][:, :, CENTER[0] - 1:CENTER[0] + 2, CENTER[1] - 1:CENTER[1] + 2]
        ok = (near == TABLE).any((2, 3))
        shown = _first_true_within(ok, e, slack)
        real_kept = (real["local_map"][:, K + last] == TABLE).any((1, 2))
        kept = (r["block"][:, last] == TABLE).any((1, 2)) | ~real_kept
        return {"n": len(shown), "shown": float(shown.mean()), "kept_at_end": float(kept.mean()),
                "not_early": float((~ok[:, :max(e - 1, 1)].any(1)).mean()), "pass": float((shown & kept).mean())}
    if kind == "walk":
        m = static_mask(real["local_mobs"][:, K + e], real["light"][:, K + e])
        acc = ((r["block"][:, e] == real["local_map"][:, K + e]) & m).sum((1, 2)) / np.maximum(m.sum((1, 2)), 1)
        return {"n": len(acc), "static_tile_acc": float(acc.mean()), "pass": float((acc >= 0.9).mean())}
    if kind == "night":
        deep = np.argmin(real["light"][:, K:], axis=1)                        # darkest real frame in the dream span
        b = np.arange(len(deep))
        dl, rl = r["light"][b, deep], real["light"][b, K + deep]
        return {"n": len(b), "real_light_at_darkest": float(rl.mean()), "dream_light_at_darkest": float(dl.mean()),
                "dream_light_at_start": float(r["light"][:, 0].mean()), "pass": float((dl < 0.5).mean())}
    raise ValueError(kind)


WINDOWS = {"chop": (8, 10), "place_table": (8, 10), "wood_pickaxe": (8, 10), "walk": (8, 0), "night": (40, 80)}


def build_skill_cases(shard: dict, n_episodes: int = 96, per_event: int = 48, window: int = 1023, seed: int = 0,
                      log=print) -> dict:
    ep = render_episode_starts(shard, n_episodes, window=window, seed=seed)
    ev = find_events(ep)
    rng = np.random.default_rng(seed)
    cases = {}
    for k, picks in ev.items():
        log(f"{k}: {len(picks)} events in {len(ep['episode_index'])} episodes")
        if not picks:
            continue
        # at most 2 per episode so a few episodes can't dominate, then up to per_event in total
        by_ep = {}
        for p in rng.permutation(len(picks)):
            by_ep.setdefault(picks[p][0], []).append(picks[p])
        chosen = [p for ps in by_ep.values() for p in ps[:2]]
        chosen = [chosen[i] for i in rng.permutation(len(chosen))[:per_event]]
        lead, after = WINDOWS[k]
        cases[k] = make_case(ep, chosen, max(lead, 1), after)
    return cases


def run_skill_check(models: dict, referee, cases: dict, device: str = "cuda", log=print) -> dict:
    res = {}
    for name, m in models.items():
        res[name] = {}
        for k, c in cases.items():
            res[name][k] = score_event(k, m, referee, c, device)
            log(f"{name:10s} {k:13s} " + " | ".join(f"{a} {b:.3f}" if isinstance(b, float) else f"{a} {b}"
                                                     for a, b in res[name][k].items()))
    return res
