"""Resumable PPO for Craftax-Classic (symbolic observations).

The PPO update is adapted from Craftax_Baselines (ppo.py, PureJaxRL-style), MIT License,
Copyright (c) 2024 Michael Matthews. https://github.com/MichaelTMatthews/Craftax_Baselines

What we add on top of the baseline:
  - training runs in jitted *chunks* of updates, with Python in between for logging,
    checkpointing (full runner state: params, optimizer, env states, RNG) and evaluation;
  - automatic resume from the newest checkpoint in the run folder;
  - per-chunk metrics (episode return/length, achievement rates of finished episodes).
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, NamedTuple, Optional

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import serialization
from flax.training.train_state import TrainState

from dreamcrafter.expert.networks import ActorCritic
from dreamcrafter.expert.wrappers import LogWrapper, OptimisticResetVecEnvWrapper

ENV_NAME = "Craftax-Classic-Symbolic-v1"


@dataclass
class PPOConfig:
    total_timesteps: int = 1_000_000_000
    num_envs: int = 1024
    num_steps: int = 64
    lr: float = 2e-4
    anneal_lr: bool = True
    update_epochs: int = 4
    num_minibatches: int = 8
    gamma: float = 0.99
    gae_lambda: float = 0.8
    clip_eps: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 1.0
    layer_size: int = 512
    activation: str = "tanh"
    optimistic_reset_ratio: int = 16
    seed: int = 0
    updates_per_chunk: int = 50  # 50 updates = 3.3M steps with the defaults

    @property
    def steps_per_update(self) -> int:
        return self.num_envs * self.num_steps

    @property
    def num_updates(self) -> int:
        # whole chunks only, so the last chunk never overshoots the LR schedule
        per = self.steps_per_update * self.updates_per_chunk
        return max(1, self.total_timesteps // per) * self.updates_per_chunk

    @property
    def minibatch_size(self) -> int:
        return self.steps_per_update // self.num_minibatches


class Transition(NamedTuple):
    done: jnp.ndarray
    action: jnp.ndarray
    value: jnp.ndarray
    reward: jnp.ndarray
    log_prob: jnp.ndarray
    obs: jnp.ndarray
    info: dict


def make_env(num_envs: int, reset_ratio: int):
    from craftax.craftax_env import make_craftax_env_from_name

    base = make_craftax_env_from_name(ENV_NAME, auto_reset=False)
    params = base.default_params
    env = OptimisticResetVecEnvWrapper(LogWrapper(base), num_envs=num_envs,
                                       reset_ratio=min(reset_ratio, num_envs))
    return env, params, base


def make_network(cfg: PPOConfig, num_actions: int) -> ActorCritic:
    return ActorCritic(num_actions, cfg.layer_size, cfg.activation)


def make_fns(cfg: PPOConfig):
    """Returns (init_fn, chunk_fn, network, env, env_params).

    init_fn(rng) -> runner_state
    chunk_fn(runner_state) -> (runner_state, per-update metrics), jitted, cfg.updates_per_chunk updates.
    runner_state = (train_state, env_state, last_obs, rng, update_step)
    """
    env, env_params, base = make_env(cfg.num_envs, cfg.optimistic_reset_ratio)
    network = make_network(cfg, base.num_actions)

    def lr_schedule(count):
        frac = 1.0 - (count // (cfg.num_minibatches * cfg.update_epochs)) / cfg.num_updates
        return cfg.lr * frac

    def init_fn(rng):
        rng, k_net, k_env = jax.random.split(rng, 3)
        obs_shape = base.observation_space(env_params).shape
        params = network.init(k_net, jnp.zeros((1, *obs_shape)))
        lr = lr_schedule if cfg.anneal_lr else cfg.lr
        tx = optax.chain(optax.clip_by_global_norm(cfg.max_grad_norm), optax.adam(lr, eps=1e-5))
        train_state = TrainState.create(apply_fn=network.apply, params=params, tx=tx)
        obs, env_state = env.reset(k_env, env_params)
        return (train_state, env_state, obs, rng, jnp.int32(0))

    def update_step(runner_state, _):
        def env_step(carry, _):
            train_state, env_state, last_obs, rng, step = carry
            rng, k_act, k_env = jax.random.split(rng, 3)
            pi, value = network.apply(train_state.params, last_obs)
            action = pi.sample(seed=k_act)
            log_prob = pi.log_prob(action)
            obs, env_state, reward, done, info = env.step(k_env, env_state, action, env_params)
            return (train_state, env_state, obs, rng, step), Transition(done, action, value, reward, log_prob, last_obs, info)

        runner_state, traj = jax.lax.scan(env_step, runner_state, None, cfg.num_steps)
        train_state, env_state, last_obs, rng, step = runner_state
        _, last_val = network.apply(train_state.params, last_obs)

        def gae_step(carry, t):
            gae, next_value = carry
            delta = t.reward + cfg.gamma * next_value * (1 - t.done) - t.value
            gae = delta + cfg.gamma * cfg.gae_lambda * (1 - t.done) * gae
            return (gae, t.value), gae

        _, advantages = jax.lax.scan(gae_step, (jnp.zeros_like(last_val), last_val), traj, reverse=True, unroll=16)
        targets = advantages + traj.value

        def update_epoch(state, _):
            train_state, rng = state

            def update_minibatch(train_state, mb):
                t, gae, tgt = mb

                def loss_fn(params):
                    pi, value = network.apply(params, t.obs)
                    log_prob = pi.log_prob(t.action)
                    v_clipped = t.value + (value - t.value).clip(-cfg.clip_eps, cfg.clip_eps)
                    v_loss = 0.5 * jnp.maximum(jnp.square(value - tgt), jnp.square(v_clipped - tgt)).mean()
                    ratio = jnp.exp(log_prob - t.log_prob)
                    g = (gae - gae.mean()) / (gae.std() + 1e-8)
                    a_loss = -jnp.minimum(ratio * g, jnp.clip(ratio, 1 - cfg.clip_eps, 1 + cfg.clip_eps) * g).mean()
                    entropy = pi.entropy().mean()
                    return a_loss + cfg.vf_coef * v_loss - cfg.ent_coef * entropy, (v_loss, a_loss, entropy)

                (loss, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(train_state.params)
                return train_state.apply_gradients(grads=grads), (loss, *aux)

            rng, k = jax.random.split(rng)
            n = cfg.steps_per_update
            batch = jax.tree.map(lambda x: x.reshape((n,) + x.shape[2:]), (traj, advantages, targets))
            perm = jax.random.permutation(k, n)
            mbs = jax.tree.map(lambda x: jnp.take(x, perm, axis=0).reshape((cfg.num_minibatches, -1) + x.shape[1:]), batch)
            train_state, losses = jax.lax.scan(update_minibatch, train_state, mbs)
            return (train_state, rng), losses

        (train_state, rng), losses = jax.lax.scan(update_epoch, (train_state, rng), None, cfg.update_epochs)

        done_mask = traj.info["returned_episode"]
        n_done = done_mask.sum()
        metric = {k: (v * done_mask).sum() / jnp.maximum(n_done, 1)
                  for k, v in traj.info.items() if k.startswith("Achievements/") or k.startswith("returned_episode_")}
        metric["score"] = (traj.info["score"] * done_mask).sum() / jnp.maximum(n_done, 1)
        metric["episodes_finished"] = n_done
        metric["loss_total"], metric["loss_value"], metric["loss_actor"], metric["entropy"] = (x.mean() for x in losses)
        return (train_state, env_state, last_obs, rng, step + 1), metric

    @jax.jit
    def chunk_fn(runner_state):
        return jax.lax.scan(update_step, runner_state, None, cfg.updates_per_chunk)

    return init_fn, chunk_fn, network, env, env_params


def summarize_chunk(metrics: dict) -> dict:
    """Average per-update metrics over a chunk, weighting by finished episodes."""
    m = jax.device_get(metrics)
    w = np.asarray(m["episodes_finished"], dtype=np.float64)
    out = {"episodes_finished": int(w.sum())}
    for k, v in m.items():
        if k == "episodes_finished":
            continue
        v = np.asarray(v, dtype=np.float64)
        if k.startswith("loss_") or k == "entropy":
            out[k] = float(v.mean())
        else:
            out[k] = float((v * w).sum() / w.sum()) if w.sum() > 0 else None
    return out


# ---------------------------------------------------------------- checkpoints

def save_checkpoint(path: Path, runner_state) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(serialization.to_bytes(jax.device_get(runner_state)))
    tmp.rename(path)


def load_checkpoint(path: Path, template):
    return serialization.from_bytes(template, path.read_bytes())


def save_policy(path: Path, params, cfg: PPOConfig, extra: Optional[dict] = None) -> None:
    """Policy-only file for downstream use (data recording): params + the config to rebuild the net."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(serialization.to_bytes(jax.device_get(params)))
    path.with_suffix(".json").write_text(json.dumps({"config": asdict(cfg), **(extra or {})}, indent=1))


def latest_checkpoint(ckpt_dir: Path) -> Optional[Path]:
    ckpts = sorted(ckpt_dir.glob("ckpt_*.msgpack"), key=lambda p: int(p.stem.split("_")[1]))
    return ckpts[-1] if ckpts else None


# ---------------------------------------------------------------- training loop

def train(
    cfg: PPOConfig,
    run_dir: str | Path,
    ckpt_every_s: float = 600.0,
    eval_every_steps: int = 100_000_000,
    eval_fn: Optional[Callable] = None,
    on_save: Optional[Callable[[list[Path]], None]] = None,
    on_progress: Optional[Callable[[list[Path]], None]] = None,
    progress_every_s: float = 180.0,
    log: Callable[[str], None] = print,
) -> dict:
    """Train (or resume) PPO. Everything is written under run_dir:
    config.json, metrics.jsonl, checkpoints/ckpt_<update>.msgpack, policy/policy_<update>.msgpack(+.json),
    evals/eval_<update>.json. on_save(paths) is called after each save (e.g. to upload to the HF Hub);
    on_progress(paths) every ~progress_every_s with the small log files, so a dead run leaves a trail."""
    run_dir = Path(run_dir)
    ckpt_dir, policy_dir, eval_dir = run_dir / "checkpoints", run_dir / "policy", run_dir / "evals"
    for d in (ckpt_dir, policy_dir, eval_dir):
        d.mkdir(parents=True, exist_ok=True)

    cfg_path = run_dir / "config.json"
    if cfg_path.exists():
        saved = json.loads(cfg_path.read_text())
        if saved != asdict(cfg):
            raise ValueError(f"run_dir has a different config:\n{saved}\nvs\n{asdict(cfg)}")
    else:
        cfg_path.write_text(json.dumps(asdict(cfg), indent=1))

    init_fn, chunk_fn, network, _, _ = make_fns(cfg)
    runner_state = init_fn(jax.random.PRNGKey(cfg.seed))
    last = latest_checkpoint(ckpt_dir)
    if last is not None:
        runner_state = load_checkpoint(last, runner_state)
        log(f"resumed from {last.name}")
    start_update = int(runner_state[-1])
    total_updates = cfg.num_updates
    log(f"updates {start_update}/{total_updates} ({cfg.steps_per_update:,} steps each, {cfg.total_timesteps:,} total)")

    def do_save(update: int, final: bool = False):
        ck = ckpt_dir / f"ckpt_{update}.msgpack"
        save_checkpoint(ck, runner_state)
        pol = policy_dir / f"policy_{update}.msgpack"
        save_policy(pol, runner_state[0].params, cfg, {"update": update, "timesteps": update * cfg.steps_per_update})
        # keep only the 2 newest full checkpoints locally (policies are small and all kept)
        for old in sorted(ckpt_dir.glob("ckpt_*.msgpack"), key=lambda p: int(p.stem.split("_")[1]))[:-2]:
            old.unlink()
        paths = [ck, pol, pol.with_suffix(".json"), run_dir / "metrics.jsonl", cfg_path]
        if on_save:
            on_save(paths)
        log(f"saved {'final ' if final else ''}checkpoint at update {update}")

    def do_eval(update: int):
        if eval_fn is None:
            return
        res = eval_fn(network, runner_state[0].params)
        res.update(update=update, timesteps=update * cfg.steps_per_update)
        p = eval_dir / f"eval_{update}.json"
        p.write_text(json.dumps(res, indent=1))
        if on_save:
            on_save([p])
        log(f"eval @ {res['timesteps']/1e6:.0f}M: score {res['score']:.2f}% | " +
            " ".join(f"{k}={v:.0f}%" for k, v in res["success_rates"].items()
                     if k in ("make_wood_pickaxe", "make_stone_pickaxe", "collect_iron", "make_iron_pickaxe", "collect_diamond")))

    last_save, last_progress, last_eval_update = time.time(), time.time(), start_update
    update = start_update
    while update < total_updates:
        t0 = time.time()
        runner_state, metrics = chunk_fn(runner_state)
        jax.block_until_ready(runner_state)
        dt = time.time() - t0
        update = int(runner_state[-1])
        s = summarize_chunk(metrics)
        s.update(update=update, timesteps=update * cfg.steps_per_update, sps=cfg.updates_per_chunk * cfg.steps_per_update / dt,
                 wall=time.time())
        with open(run_dir / "metrics.jsonl", "a") as f:
            f.write(json.dumps(s) + "\n")
        log(f"{s['timesteps']/1e6:7.1f}M steps | {s['sps']:,.0f} sps | return {s['returned_episode_returns'] or 0:.2f} | "
            f"score {s['score'] or 0:.2f}% | episodes {s['episodes_finished']}")
        if on_progress and time.time() - last_progress > progress_every_s:
            on_progress([run_dir / "metrics.jsonl", run_dir / "train.log"])
            last_progress = time.time()
        if update >= total_updates or time.time() - last_save > ckpt_every_s:
            do_save(update, final=update >= total_updates)
            last_save = time.time()
        if (update - last_eval_update) * cfg.steps_per_update >= eval_every_steps or update >= total_updates:
            do_eval(update)
            last_eval_update = update
    return {"update": update, "run_dir": str(run_dir)}
