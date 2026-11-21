"""Play Craftax-Classic and record your game for the Dream Crafter dataset.

The game runs on a fixed tick (like the browser dream): every tick the last key you pressed
is the action, or NOOP if you pressed nothing. Each game is saved as a small .npz with the
world key, episode key and your actions, so it can be replayed exactly later.

    uv run --python 3.12 --with-editable . scripts/play_and_record.py --player yourname

Keys (same as Craftax-Classic's play script, plus dream controls):
    w a s d move | space interact/attack | tab sleep | q noop
    t table | r stone | f furnace | p plant
    1 2 3 wood/stone/iron pickaxe | 4 5 6 wood/stone/iron sword
    n make night | z spawn zombie | m drop diamond       (dream controls)
    esc  end this game and save        | close window: save and quit
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from dreamcrafter.data.record import fold_fingerprint, state_fingerprint  # noqa: E402
from dreamcrafter.data.replay import get_env, get_renderer, prepare, reset, step_key  # noqa: E402
from dreamcrafter.env.dream_controls import DROP_DIAMOND, MAKE_NIGHT, SPAWN_ZOMBIE, step_with_controls  # noqa: E402
from dreamcrafter.env.seeds import dataset_world_keys  # noqa: E402

HUMAN_SHARD_BASE = 1_000_000  # world keys for human games: dataset family, shards >= this


def key_mapping(pygame):
    from craftax.craftax_classic.constants import Action

    m = {
        pygame.K_q: Action.NOOP.value, pygame.K_w: Action.UP.value, pygame.K_d: Action.RIGHT.value,
        pygame.K_s: Action.DOWN.value, pygame.K_a: Action.LEFT.value, pygame.K_SPACE: Action.DO.value,
        pygame.K_t: Action.PLACE_TABLE.value, pygame.K_TAB: Action.SLEEP.value, pygame.K_r: Action.PLACE_STONE.value,
        pygame.K_f: Action.PLACE_FURNACE.value, pygame.K_p: Action.PLACE_PLANT.value,
        pygame.K_1: Action.MAKE_WOOD_PICKAXE.value, pygame.K_2: Action.MAKE_STONE_PICKAXE.value,
        pygame.K_3: Action.MAKE_IRON_PICKAXE.value, pygame.K_4: Action.MAKE_WOOD_SWORD.value,
        pygame.K_5: Action.MAKE_STONE_SWORD.value, pygame.K_6: Action.MAKE_IRON_SWORD.value,
        pygame.K_n: MAKE_NIGHT, pygame.K_z: SPAWN_ZOMBIE, pygame.K_m: DROP_DIAMOND,
    }
    return m


def new_game(rng: np.random.Generator):
    shard = HUMAN_SHARD_BASE + int(rng.integers(0, 2**30))
    world_key = dataset_world_keys(1, shard)[0]
    episode_key = jax.random.PRNGKey(int(rng.integers(0, 2**31)))
    return shard, world_key, episode_key


def save_game(out_dir: Path, player: str, tick_hz: float, shard, world_key, episode_key, actions, summary) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now(datetime.UTC).strftime("%Y%m%d-%H%M%S")
    path = out_dir / f"human_{player}_{stamp}.npz"
    np.savez_compressed(
        path, world_keys=np.asarray(world_key, np.uint32)[None], episode_keys=np.asarray(episode_key, np.uint32)[None],
        scenario=np.zeros(1, np.int8), actions=np.asarray(actions, np.int8),
        length=np.array([len(actions)], np.int32), terminated=np.array([summary["terminated"]]),
        return_=np.array([summary["return"]], np.float32), achievements=np.asarray(summary["achievements"], bool)[None],
        final_position=np.asarray(summary["position"], np.int16)[None],
        fingerprint=np.array([summary["fingerprint"]], np.uint32),
    )
    path.with_suffix(".json").write_text(json.dumps(dict(
        player=player, tick_hz=tick_hz, world_shard=shard, recorded_on=str(jax.devices()[0]),
        jax=jax.__version__, steps=len(actions), terminated=bool(summary["terminated"])), indent=1))
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--player", required=True, help="short name, saved with each game (no personal info needed)")
    ap.add_argument("--tick-hz", type=float, default=6.0, help="game ticks per second (browser dream target: 5-10)")
    ap.add_argument("--scale", type=int, default=10, help="window size = 63 x scale pixels")
    ap.add_argument("--out", default=str(Path.home() / "dream-crafter-human"))
    ap.add_argument("--max-steps", type=int, default=0, help="stop after this many steps (0 = play until you quit)")
    args = ap.parse_args()

    import pygame

    prepare()
    env, params = get_env()
    render = jax.jit(get_renderer())
    step = jax.jit(lambda k, s, a: step_with_controls(env, k, s, a, params))
    fp_fn = jax.jit(lambda h, s: fold_fingerprint(h, state_fingerprint(s)))
    reset_fn = jax.jit(reset)

    pygame.init()
    size = 63 * args.scale
    screen = pygame.display.set_mode((size, size))
    pygame.display.set_caption("Dream Crafter recorder - esc: new game, close: quit")
    keys = key_mapping(pygame)
    clock = pygame.time.Clock()
    rng = np.random.default_rng()
    out_dir = Path(args.out)

    def start():
        shard, wk, ek = new_game(rng)
        return dict(shard=shard, wk=wk, ek=ek, state=reset_fn(wk, ek, 0), actions=[], fp=jnp.uint32(0), ret=0.0, done=False)

    def finish(g):
        if not g["actions"]:
            return
        s = g["state"]
        p = save_game(out_dir, args.player, args.tick_hz, g["shard"], g["wk"], g["ek"], g["actions"],
                      dict(terminated=g["done"], **{"return": g["ret"]}, achievements=np.asarray(s.achievements),
                           position=np.asarray(s.player_position), fingerprint=int(g["fp"])))
        print(f"saved {len(g['actions'])} steps -> {p}", flush=True)

    g = start()
    pending, running, steps_total = None, True, 0
    while running:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_ESCAPE:
                    finish(g); g = start()
                elif ev.key in keys:
                    pending = keys[ev.key]
        if not running:
            break
        a = pending if pending is not None else 0
        pending = None
        _, s, r, done, _ = step(step_key(g["ek"], len(g["actions"])), g["state"], jnp.int32(a))
        g["actions"].append(a); g["state"] = s; g["ret"] += float(r); g["fp"] = fp_fn(g["fp"], s)
        steps_total += 1
        frame = np.asarray(render(s))
        surf = pygame.surfarray.make_surface(frame.repeat(args.scale, 0).repeat(args.scale, 1).transpose(1, 0, 2))
        screen.blit(surf, (0, 0)); pygame.display.flip()
        if bool(done):
            g["done"] = True
            finish(g); print("you died - new game", flush=True); g = start()
        if args.max_steps and steps_total >= args.max_steps:
            running = False
        clock.tick(args.tick_hz)
    finish(g)
    pygame.quit()


if __name__ == "__main__":
    main()
