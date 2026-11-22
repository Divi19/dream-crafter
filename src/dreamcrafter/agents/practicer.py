"""The practicer: PPO (PyTorch) trained only inside the dream, with the copier's network.

It never learns from the real game. The real game is only used for evaluation, every `eval_every`
updates, through eval_fn (plan section 3.4: agents exploit dream glitches, and no in-dream number
tracks that, so the real-game score is the one to watch).

PPO settings mirror the JAX expert (dreamcrafter.expert.ppo: gamma 0.99, GAE 0.8, clip 0.2,
entropy 0.01, 4 epochs x 8 minibatches, lr 2e-4 annealed). Truncated dream episodes (horizon cap)
are bootstrapped with the value of their final frame; ended ones are not.

    from dreamcrafter.agents.practicer import PPOConfig, train_practicer
    policy = train_practicer(PPOConfig(run="practicer_s0"), env, run_dir, eval_fn=...)
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional

import torch
import torch.nn.functional as F

from dreamcrafter.agents.dream_env import DreamEnv, env_config_dict
from dreamcrafter.agents.policy import PixelPolicy, PolicyConfig, load_policy, save_policy


@dataclass
class PPOConfig:
    run: str = "practicer"
    total_frames: int = 2_000_000      # dream frames (env steps summed over envs)
    num_steps: int = 32                # rollout length per env per update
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
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    init_from: Optional[str] = None    # optional policy.pt to start from (e.g. the copier); default: scratch
    log_every: int = 1
    ckpt_every_s: float = 900.0
    eval_every: int = 20               # updates between real-game evaluations
    seed: int = 0


def gae(rewards, values, dones, last_value, gamma: float, lam: float):
    """rewards/values/dones [T, N]; dones[t] = episode finished after step t. -> advantages, returns."""
    T = rewards.shape[0]
    adv = torch.zeros_like(rewards)
    last = torch.zeros_like(last_value)
    for t in reversed(range(T)):
        nxt_v = last_value if t == T - 1 else values[t + 1]
        nonterm = 1.0 - dones[t].float()
        delta = rewards[t] + gamma * nxt_v * nonterm - values[t]
        last = delta + gamma * lam * nonterm * last
        adv[t] = last
    return adv, adv + values


def train_practicer(cfg: PPOConfig, env: DreamEnv, run_dir: str | Path, device: str = "cuda",
                    eval_fn: Optional[Callable] = None, on_save: Optional[Callable[[list], None]] = None,
                    log: Callable[[str], None] = print) -> PixelPolicy:
    """eval_fn(policy, update, frames) -> dict, run every cfg.eval_every updates and at the end."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    assert env.cfg.frame_stack == cfg.policy.frame_stack, "env and policy must see the same frames"
    conf = {"ppo": asdict(cfg), "env": env_config_dict(env.cfg)}
    cfg_path = run_dir / "config.json"
    cosmetic = ("log_every", "ckpt_every_s", "eval_every")
    strip = lambda c: {**c, "ppo": {k: v for k, v in c["ppo"].items() if k not in cosmetic}}  # noqa: E731
    if cfg_path.exists() and strip(json.loads(cfg_path.read_text())) != strip(conf):
        raise ValueError("run_dir has a different config")
    cfg_path.write_text(json.dumps(conf, indent=1))

    torch.manual_seed(cfg.seed)
    gen = torch.Generator(device=device)
    gen.manual_seed(cfg.seed + 1)
    N, T = env.N, cfg.num_steps
    batch = N * T
    mb = batch // cfg.num_minibatches
    num_updates = max(1, cfg.total_frames // batch)

    policy = PixelPolicy(cfg.policy).to(device)
    if cfg.init_from:
        policy.load_state_dict(load_policy(cfg.init_from, device).state_dict())
    opt = torch.optim.Adam(policy.parameters(), lr=cfg.lr, eps=1e-5)
    update, frames_done, ck = 0, 0, run_dir / "checkpoint.pt"
    if ck.exists():
        st = torch.load(ck, map_location=device)
        policy.load_state_dict(st["policy"]); opt.load_state_dict(st["opt"])
        update, frames_done = st["update"], st["frames"]
        gen.manual_seed(cfg.seed + 1 + update)
        log(f"resumed at update {update}")
    log(f"practicer: {sum(p.numel() for p in policy.parameters()) / 1e6:.2f}M params | {N} dream envs x {T} steps "
        f"= {batch} frames/update | {num_updates} updates | horizon {env.cfg.horizon}")

    def save():
        tmp = run_dir / "checkpoint.tmp"
        torch.save({"policy": policy.state_dict(), "opt": opt.state_dict(), "update": update, "frames": frames_done}, tmp)
        tmp.rename(ck)
        save_policy(policy, run_dir / "policy.pt", update=update, frames=frames_done, agent="practicer")
        if on_save:
            on_save([ck, run_dir / "policy.pt", cfg_path, run_dir / "metrics.jsonl"])
        log(f"saved checkpoint at update {update}")

    F_ = cfg.policy.frame_stack
    buf_obs = torch.zeros((T, N, F_, 63, 63, 3), dtype=torch.uint8, device=device)
    buf_act = torch.zeros((T, N), dtype=torch.long, device=device)
    buf_logp, buf_val, buf_rew = (torch.zeros((T, N), device=device) for _ in range(3))
    buf_done = torch.zeros((T, N), dtype=torch.bool, device=device)

    obs = env.reset()
    last_save = time.time()
    while update < num_updates:
        t0 = time.time()
        if cfg.anneal_lr:
            for g in opt.param_groups:
                g["lr"] = cfg.lr * (1.0 - update / num_updates)
        # ---- rollout in the dream (all on the device) ----
        policy.eval()
        ep_ret_sum = torch.zeros((), device=device); ep_len_sum = torch.zeros((), device=device)
        n_eps = torch.zeros((), device=device); n_ended = torch.zeros((), device=device)
        rew_sum = torch.zeros((), device=device)
        for t in range(T):
            with torch.no_grad():
                logits, value = policy(obs)
                probs = torch.softmax(logits.float(), -1)
                a = torch.multinomial(probs, 1, generator=gen).squeeze(-1)
                logp = torch.log(probs.gather(1, a[:, None]).squeeze(1) + 1e-12)
            nxt, r, done, trunc, info = env.step(a)
            # bootstrap cut-off episodes with the value of their last frame (always computed: an
            # `if trunc.any()` would force a host sync every step)
            with torch.no_grad():
                _, v_fin = policy(info["final_obs"])
            fin = done | trunc
            rew_sum += r.sum()
            r = r + cfg.gamma * v_fin * trunc.float()
            buf_obs[t], buf_act[t], buf_logp[t], buf_val[t], buf_rew[t], buf_done[t] = obs, a, logp, value, r, fin
            ep_ret_sum += (info["ep_return"] * fin).sum(); ep_len_sum += (info["ep_length"] * fin).sum()
            n_eps += fin.sum(); n_ended += done.sum()
            obs = nxt
        with torch.no_grad():
            _, last_v = policy(obs)
        adv, ret = gae(buf_rew, buf_val, buf_done, last_v, cfg.gamma, cfg.gae_lambda)
        t_roll = time.time() - t0

        # ---- PPO update ----
        policy.train()
        b_obs, b_act, b_logp = buf_obs.reshape(batch, F_, 63, 63, 3), buf_act.reshape(batch), buf_logp.reshape(batch)
        b_adv, b_ret, b_val = adv.reshape(batch), ret.reshape(batch), buf_val.reshape(batch)
        stats = {"pg": [], "vf": [], "ent": [], "kl": [], "clipfrac": []}
        for _ in range(cfg.update_epochs):
            perm = torch.randperm(batch, device=device, generator=gen)
            for k in range(cfg.num_minibatches):
                i = perm[k * mb:(k + 1) * mb]
                logits, v = policy(b_obs[i])
                logp_all = F.log_softmax(logits.float(), -1)
                new_logp = logp_all.gather(1, b_act[i][:, None]).squeeze(1)
                ratio = (new_logp - b_logp[i]).exp()
                a_ = b_adv[i]
                a_ = (a_ - a_.mean()) / (a_.std() + 1e-8)
                pg = torch.max(-a_ * ratio, -a_ * ratio.clamp(1 - cfg.clip_eps, 1 + cfg.clip_eps)).mean()
                v_clip = b_val[i] + (v - b_val[i]).clamp(-cfg.clip_eps, cfg.clip_eps)
                vf = 0.5 * torch.max((v - b_ret[i]) ** 2, (v_clip - b_ret[i]) ** 2).mean()
                ent = -(logp_all.exp() * logp_all).sum(-1).mean()
                loss = pg + cfg.vf_coef * vf - cfg.ent_coef * ent
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.max_grad_norm)
                opt.step()
                with torch.no_grad():
                    stats["pg"].append(pg.detach()); stats["vf"].append(vf.detach()); stats["ent"].append(ent.detach())
                    stats["kl"].append(((ratio - 1) - (new_logp - b_logp[i])).mean().detach())
                    stats["clipfrac"].append(((ratio - 1).abs() > cfg.clip_eps).float().mean().detach())
        update += 1
        frames_done += batch

        if update % cfg.log_every == 0 or update == num_updates:
            # one host sync per logged update, outside the rollout
            s = {k: float(torch.stack(v).mean()) for k, v in stats.items()}
            ne = float(n_eps)
            rec = {"update": update, "frames": frames_done, **s,
                   "dream_reward_per_step": float(rew_sum) / batch,
                   "dream_ep_return": float(ep_ret_sum) / ne if ne else None,
                   "dream_ep_length": float(ep_len_sum) / ne if ne else None,
                   "dream_episodes": ne, "dream_ended_frac": float(n_ended) / ne if ne else None,
                   "rollout_s": t_roll, "update_s": time.time() - t0 - t_roll,
                   "frames_per_s": batch / max(time.time() - t0, 1e-6), "wall": time.time()}
            with open(run_dir / "metrics.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
            ret_s = f"{rec['dream_ep_return']:.2f}" if ne else "-"
            log(f"update {update}/{num_updates} | frames {frames_done:,} | dream return {ret_s} "
                f"| reward/step {rec['dream_reward_per_step']:.4f} | ent {s['ent']:.3f} | kl {s['kl']:.4f} "
                f"| {rec['frames_per_s']:.0f} frames/s (rollout {t_roll:.1f}s)")
        if time.time() - last_save > cfg.ckpt_every_s or update == num_updates:
            save(); last_save = time.time()
        if eval_fn and (update % cfg.eval_every == 0 or update == num_updates):
            policy.eval()
            res = eval_fn(policy, update, frames_done)
            (run_dir / f"eval_{update}.json").write_text(json.dumps(res, indent=1, default=float))
            if on_save:
                on_save([run_dir / f"eval_{update}.json"])
    return policy.eval()
