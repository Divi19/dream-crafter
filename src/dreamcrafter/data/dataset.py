"""Dataset mix, shard files and loading.

A shard is one .npz with N episodes:
    world_keys [N, 2] uint32, episode_keys [N, 2] uint32, scenario/policy [N] int8,
    eps/stick/idle/p_control [N] float32, length [N] int32, terminated [N] bool,
    return_ [N] float32, achievements [N, 22] bool, final_position [N, 2] int16, fingerprint [N] uint32,
    actions_flat [sum(length)] int8, offsets [N + 1] int64   (episode i = actions_flat[offsets[i]:offsets[i+1]])
plus a JSON sidecar with provenance (expert policy file, git commit, mix, craftax version).
Frames/labels are regenerated with dreamcrafter.data.replay (render on the GPU for training).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from dreamcrafter.data.record import EpisodeSpec
from dreamcrafter.env.policies import EXPERT, HUMANLIKE, RANDOM
from dreamcrafter.env.scenarios import NUM_SCENARIOS
from dreamcrafter.env.seeds import DATA_BASE_SEED, EVAL_BASE_SEED, dataset_world_keys, eval_world_keys


@dataclass
class Mix:
    """Fractions of *episodes*. Step shares differ because policies live different lengths: in the
    dry run (100M expert) random/human-like episodes lasted ~130 steps vs ~350 for the expert, and
    0.55/0.10/0.15/0.20 gave 86% of steps to the expert. These defaults aim at roughly 45% expert,
    30% random + human-like, 25% scenario steps; check stats.json after recording and adjust."""
    expert: float = 0.20             # normal start, expert with eps noise
    random: float = 0.25
    humanlike: float = 0.35
    scenario: float = 0.20           # scenarios 1..7, expert (eps) or humanlike policy
    expert_eps: tuple = (0.0, 0.05, 0.1, 0.25)
    humanlike_stick: tuple = (0.5, 0.8)
    humanlike_idle: tuple = (0.2, 0.5)
    p_control: float = 0.005         # dream-control prob per step for most episodes
    p_control_heavy: float = 0.03    # ...and for this fraction of episodes
    heavy_control_frac: float = 0.10
    extra: dict = field(default_factory=dict)


def make_specs(n: int, shard: int, mix: Mix, worlds: str = "dataset") -> EpisodeSpec:
    """Deterministic per-episode settings for shard `shard`.
    worlds="dataset": training worlds (the dataset key family).
    worlds="eval": held-out evaluation worlds (eval_world_keys; shard i uses keys i*n .. (i+1)*n - 1).
    Never record training data with worlds="eval"."""
    base = {"dataset": DATA_BASE_SEED, "eval": EVAL_BASE_SEED}[worlds]
    rng = np.random.default_rng([base, shard])
    frac = np.array([mix.expert, mix.random, mix.humanlike, mix.scenario], dtype=np.float64)
    kind = rng.choice(4, size=n, p=frac / frac.sum())
    policy = np.select([kind == 0, kind == 1, kind == 2], [EXPERT, RANDOM, HUMANLIKE],
                       np.where(rng.random(n) < 0.7, EXPERT, HUMANLIKE))
    scenario = np.where(kind == 3, rng.integers(1, NUM_SCENARIOS, size=n), 0)
    eps = rng.choice(mix.expert_eps, size=n)
    stick = rng.uniform(*mix.humanlike_stick, size=n)
    idle = rng.uniform(*mix.humanlike_idle, size=n)
    p_control = np.where(rng.random(n) < mix.heavy_control_frac, mix.p_control_heavy, mix.p_control)
    ekeys = jax.random.split(jax.random.fold_in(jax.random.PRNGKey(base + 1), shard), n)
    wkeys = dataset_world_keys(n, shard) if worlds == "dataset" else eval_world_keys((shard + 1) * n)[shard * n:]
    return EpisodeSpec(
        world_keys=wkeys, episode_keys=ekeys,
        scenario=jnp.asarray(scenario, jnp.int32), policy=jnp.asarray(policy, jnp.int32),
        eps=jnp.asarray(eps, jnp.float32), stick=jnp.asarray(stick, jnp.float32),
        idle=jnp.asarray(idle, jnp.float32), p_control=jnp.asarray(p_control, jnp.float32),
    )


def to_shard(spec: EpisodeSpec, out: dict) -> dict:
    out = jax.device_get(out)
    length = np.asarray(out["length"], np.int32)
    offsets = np.concatenate([[0], np.cumsum(length)]).astype(np.int64)
    acts = np.concatenate([np.asarray(out["actions"][i, :length[i]], np.int8) for i in range(len(length))])
    return dict(
        world_keys=np.asarray(spec.world_keys, np.uint32), episode_keys=np.asarray(spec.episode_keys, np.uint32),
        scenario=np.asarray(spec.scenario, np.int8), policy=np.asarray(spec.policy, np.int8),
        eps=np.asarray(spec.eps, np.float32), stick=np.asarray(spec.stick, np.float32),
        idle=np.asarray(spec.idle, np.float32), p_control=np.asarray(spec.p_control, np.float32),
        length=length, terminated=np.asarray(out["terminated"], bool),
        return_=np.asarray(out["return_"], np.float32), achievements=np.asarray(out["achievements"], bool),
        final_position=np.asarray(out["final_position"], np.int16),
        fingerprint=np.asarray(out["fingerprint"], np.uint32),
        actions_flat=acts, offsets=offsets,
    )


def save_shard(path: str | Path, shard: dict, meta: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **shard)
    path.with_suffix(".json").write_text(json.dumps(meta, indent=1, default=str))
    return path


def load_shard(path: str | Path) -> dict:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def episode(shard: dict, i: int) -> dict:
    a, b = shard["offsets"][i], shard["offsets"][i + 1]
    return {k: shard[k][i] for k in shard if k not in ("actions_flat", "offsets")} | {"actions": shard["actions_flat"][a:b]}


def mix_dict(mix: Mix) -> dict:
    return asdict(mix)
