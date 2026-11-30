"""Step 7b: Dyna with our diffusion dream, online (Dedieu et al. 2025, Sec. 3.4 / Algorithm 1, with our world model).

Every iteration of the real-environment PPO (ppo_rnn.train):
  1. real data: 48 games x 96 steps go into a replay buffer (frames, actions, rewards, ends, HUD numbers, positions);
  2. PPO update on that real data (ppo_rnn);
  3. world model: `wm_updates` training steps of the dream (denoiser + scoreboard) on clips sampled from the buffer;
  4. after `warmup` environment steps: `ac_updates` PPO updates, each on 48 imagined rollouts of `horizon` steps that
     start from real contexts in the buffer (the GRU is burned in on the real context frames first).
The dream starts from nothing (no expert data, no pretrained weights): the same rules as the published 1M-step tables.
"""

from __future__ import annotations

import io
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from dreamcrafter.agents.ppo_rnn import ImpalaGRU, PPOLearner, gae
from dreamcrafter.world_model.hud import state_vector


@dataclass
class DynaConfig:
    capacity: int = 128_000          # real frames kept (the paper keeps the last 128k observations)
    warmup: int = 200_000            # T_BP: imagined data only after this many environment steps
    horizon: int = 20                # T_WM: imagined rollout length
    ac_updates: int = 150            # N_AC: PPO updates on imagined data per iteration (annealed 0 -> 2x over training)
    anneal_ac: bool = True
    wm_updates: int = 100            # N_WM: dream training steps per iteration
    wm_batch: int = 32
    wm_ar: int = 2                   # dream steps predicted per training clip (2: ~2x the updates of 4 per second)
    wm_prefix: int = 4               # frames before the context that only feed the map memory
    min_wm_steps: int = 10_000       # imagine only once the dream has had this many training steps
    imag_lr_scale: float = 0.3       # imagined PPO updates use this fraction of the learning rate
    imag_ent_coef: float | None = None  # entropy bonus on imagined updates (Dedieu et al.: 0.05); None = PPO's
    sampler_steps: int = 3           # denoising steps when imagining
    lr: float = 1e-4
    sb_lr: float = 3e-4
    event_weight: float = 1.0        # scoreboard loss weight on rewards / game-overs. 10 made it invent rewards 6x as
                                     # often (job 15), and the first pilot's policy chased them and collapsed
    target_kl: float = 0.02          # stop this iteration's imagined updates once one moves the policy further
                                     # (measured AFTER the update on the same batch)
    wm_seconds: float = 0.0          # if > 0: cap on dream-training time per iteration (stops early)
    imag_seconds: float = 0.0        # if > 0: cap on imagination time per iteration (stops early)


class Replay:
    """Per-game ring buffers. A clip never crosses an episode boundary."""

    def __init__(self, n_env: int, capacity: int):
        self.n, self.cap = n_env, capacity // n_env
        self.frames = np.zeros((n_env, self.cap, 63, 63, 3), np.uint8)
        self.state = np.zeros((n_env, self.cap, 16), np.int8)
        self.pos = np.zeros((n_env, self.cap, 2), np.int16)
        self.action = np.zeros((n_env, self.cap), np.int8)
        self.reward = np.zeros((n_env, self.cap), np.float32)
        self.done = np.zeros((n_env, self.cap), bool)
        self.episode = np.full((n_env, self.cap), -1, np.int64)
        self.t, self.ep, self.rng = 0, np.arange(n_env), np.random.default_rng(0)
        self.next_ep = n_env

    def add(self, frame_u8: torch.Tensor, info: dict, a: torch.Tensor, r: torch.Tensor, d: torch.Tensor):
        i = self.t % self.cap
        self.frames[:, i] = frame_u8.cpu().numpy()
        self.state[:, i] = state_vector(info["vitals"].astype(int), info["inventory"].astype(int))
        self.pos[:, i] = info["position"]
        self.action[:, i], self.reward[:, i] = a.cpu().numpy(), r.cpu().numpy()
        dn = d.cpu().numpy()
        self.done[:, i], self.episode[:, i] = dn, self.ep
        new = np.flatnonzero(dn)
        self.ep[new] = self.next_ep + np.arange(len(new)); self.next_ep += len(new)
        self.t += 1

    def size(self):
        return min(self.t, self.cap)

    KEYS = ("frames", "state", "pos", "action", "reward", "done", "episode")

    def snapshot(self, keep: int = 16_000) -> dict:
        """The newest `keep` frames (all envs), oldest first, compressed; for resuming after a lost runtime."""
        k = min(self.size(), max(keep // self.n, 1))
        idx = (self.t - k + np.arange(k)) % self.cap
        buf = io.BytesIO()
        np.savez_compressed(buf, **{key: getattr(self, key)[:, idx] for key in self.KEYS})
        return {"npz": buf.getvalue(), "ep": self.ep.copy(), "next_ep": self.next_ep}

    def restore(self, snap: dict):
        z = np.load(io.BytesIO(snap["npz"]))
        k = z["frames"].shape[1]
        for key in self.KEYS:
            getattr(self, key)[:, :k] = z[key]
        self.t, self.ep, self.next_ep = k, snap["ep"].copy(), snap["next_ep"]

    def sample(self, B: int, L: int) -> dict:
        """B clips of L consecutive frames from one episode each (frame j's action leads to frame j+1)."""
        filled = self.size()
        out = {k: [] for k in ("frames", "state", "pos", "action", "reward", "done")}
        got = 0
        while got < B:
            e = self.rng.integers(self.n, size=4 * B)
            off = self.rng.integers(0, filled - L, size=4 * B)          # offset into the logical (oldest-first) order
            base = self.t - filled
            for ei, o in zip(e, off):
                idx = (base + o + np.arange(L)) % self.cap
                ep = self.episode[ei, idx]
                if ep[0] < 0 or (ep != ep[0]).any():
                    continue
                out["frames"].append(self.frames[ei, idx]); out["state"].append(self.state[ei, idx])
                out["pos"].append(self.pos[ei, idx]); out["action"].append(self.action[ei, idx])
                out["reward"].append(self.reward[ei, idx]); out["done"].append(self.done[ei, idx])
                got += 1
                if got == B:
                    break
        b = {k: np.stack(v) for k, v in out.items()}
        b["action"], b["reward"], b["done"] = b["action"][:, :-1].astype(np.int64), b["reward"][:, :-1], b["done"][:, :-1]
        return b

    def next(self, B: int) -> dict:
        """Start contexts for DreamEnv (same keys as dreamenv.StartSampler.next): K = self.K frames."""
        b = self.sample(B, self.K)
        return {"frames": b["frames"], "state": b["state"][:, -1].astype(np.int64), "actions": b["action"],
                "pos": b["pos"].astype(np.int64)}


class Dyna:
    def __init__(self, cfg: DynaConfig, n_env: int, total_steps: int, dcfg=None, device="cuda", log=print):
        from dreamcrafter.agents.dreamenv import DreamEnv
        from dreamcrafter.world_model.model import DreamConfig, DreamDenoiser
        from dreamcrafter.world_model.scoreboard import Scoreboard

        self.cfg, self.dev, self.log, self.total = cfg, device, log, total_steps
        dcfg = dcfg or DreamConfig(residual=True, sigma_offset_noise=0.0, memory=True, mem_mode="keep")
        self.den = DreamDenoiser(dcfg).to(device)
        self.sb = Scoreboard(min(dcfg.context, 4), dcfg.num_actions).to(device)
        self.sb.event_weight = cfg.event_weight         # rewards and game-overs are rare: weight them up (job 10)
        self.opt = torch.optim.AdamW(self.den.parameters(), lr=cfg.lr, weight_decay=1e-2)
        self.opt_sb = torch.optim.AdamW(self.sb.parameters(), lr=cfg.sb_lr, weight_decay=1e-4)
        self.amp = torch.float16 if str(device).startswith("cuda") else None
        self.scaler = torch.amp.GradScaler(enabled=self.amp is not None)
        self.replay = Replay(n_env, cfg.capacity)
        self.replay.K = dcfg.context
        self.n_env = n_env
        self.env = DreamEnv(self.den, self.sb, self.replay, n_env, device=device, steps=cfg.sampler_steps)
        self.wm_steps, self.imagined = 0, 0

    def state_dict(self) -> dict:
        return {"den": self.den.state_dict(), "sb": self.sb.state_dict(), "opt": self.opt.state_dict(),
                "opt_sb": self.opt_sb.state_dict(), "scaler": self.scaler.state_dict(), "wm_steps": self.wm_steps,
                "imagined": self.imagined, "replay": self.replay.snapshot()}

    def load_state_dict(self, sd: dict):
        self.den.load_state_dict(sd["den"]); self.sb.load_state_dict(sd["sb"])
        self.opt.load_state_dict(sd["opt"]); self.opt_sb.load_state_dict(sd["opt_sb"]); self.scaler.load_state_dict(sd["scaler"])
        self.wm_steps, self.imagined = sd["wm_steps"], sd["imagined"]
        self.replay.restore(sd["replay"])
        self.log(f"dream resumed: {self.wm_steps:,} dream steps, {self.imagined:,} imagined frames, "
                 f"{self.replay.size() * self.n_env:,} replay frames")

    # -- hooks for ppo_rnn.train
    def on_step(self, frame_u8, info, a, r, d):
        self.replay.add(frame_u8, info, a, r, d)

    def __call__(self, net: ImpalaGRU, learner: PPOLearner, t: int) -> dict:
        t0 = time.time()
        wm = self.train_world_model()
        out = {"wm_seconds": round(time.time() - t0, 1), **wm}
        if t >= self.cfg.warmup and self.wm_steps >= self.cfg.min_wm_steps:
            n = self.cfg.ac_updates
            if self.cfg.anneal_ac:                     # 0 -> 2 x ac_updates over training, as in the paper
                n = int(round(2 * self.cfg.ac_updates * t / self.total))
            t1 = time.time()
            st = []
            for _ in range(max(n, 1)):                 # stop early at the time cap: the budget per seed is fixed
                st.append(self.imagine_update(net, learner))
                if self.cfg.imag_seconds and time.time() - t1 > self.cfg.imag_seconds:
                    break
                if st[-1]["kl"] > self.cfg.target_kl:      # KL early stop: the dream may not drag the policy far
                    break
            out["ac_updates_done"] = len(st)
            out.update({"imagined_frames": self.imagined, "ac_updates": n, "imag_seconds": round(time.time() - t1, 1),
                        "imag_reward_per_step": float(np.mean([s["reward_per_step"] for s in st])),
                        "imag_kl": float(np.mean([s["kl"] for s in st])),
                        "imag_p_end": float(np.mean([s["p_end"] for s in st]))})
        else:
            out["imagined_frames"] = 0
        return out

    # -- world model
    def train_world_model(self) -> dict:
        from dreamcrafter.world_model.train import batch_to_torch

        cfg = self.cfg
        L = cfg.wm_prefix + self.den.cfg.context + cfg.wm_ar
        if self.replay.size() < L + 1:
            return {}
        self.den.train(); self.sb.train()
        logs, t0 = [], time.time()
        for _ in range(cfg.wm_updates):
            if cfg.wm_seconds and logs and time.time() - t0 > cfg.wm_seconds:
                break
            b = self.replay.sample(cfg.wm_batch, L)
            frames, actions, states, rewards, dones = batch_to_torch(b, self.dev)
            pos = torch.as_tensor(b["pos"], device=self.dev).long()
            P = cfg.wm_prefix
            self.opt.zero_grad(set_to_none=True); self.opt_sb.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=self.amp, enabled=self.amp is not None):
                loss, lg = self.den.loss(frames, actions, states, backward=lambda l: self.scaler.scale(l).backward(),
                                         positions=pos, prefix=P)
                sb_loss, slg = self.sb.loss(frames[:, P:], actions[:, P:], states[:, P:], rewards[:, P:], dones[:, P:],
                                            positions=pos[:, P:])
            self.scaler.scale(sb_loss).backward()
            self.scaler.unscale_(self.opt); self.scaler.unscale_(self.opt_sb)
            torch.nn.utils.clip_grad_norm_(self.den.parameters(), 1.0)
            torch.nn.utils.clip_grad_norm_(self.sb.parameters(), 1.0)
            self.scaler.step(self.opt); self.scaler.step(self.opt_sb); self.scaler.update()
            self.wm_steps += 1
            logs.append({**lg, **slg})
        return {"wm_steps": self.wm_steps, **{f"wm_{k}": float(np.mean([l[k] for l in logs])) for k in logs[0]}}

    # -- imagination
    def imagine_update(self, net: ImpalaGRU, learner: PPOLearner) -> dict:
        env, H, dev = self.env, self.cfg.horizon, self.dev
        obs = env.reset()                                            # K real context frames from the buffer
        to01 = lambda x: (x + 1) / 2                                 # noqa: E731  dream frames [-1, 1] -> [0, 1]
        net.eval()
        with torch.no_grad():
            h = net.initial(self.n_env, dev)
            for j in range(env.K - 1):                               # burn the GRU in on the real context
                _, _, h = net.step(to01(env.frames[:, j]), h)
            h0 = h.clone()
            xs, acts, logps, vals, rews, ends = [], [], [], [], [], []
            x = to01(env.frames[:, -1])
            reset = torch.zeros(self.n_env, dtype=torch.bool, device=dev)
            for _ in range(H):
                logits, v, h = net.step(x, h, reset)                 # memory restarts after an imagined game-over,
                                                                     # exactly as in the update (resets below)
                a = torch.distributions.Categorical(logits=logits.float()).sample()
                xs.append(x); acts.append(a); vals.append(learner.value_denorm(v.float()))
                logps.append(F.log_softmax(logits.float(), -1).gather(-1, a[:, None]).squeeze(-1))
                _, r, p_end = env.step(a)
                # an achievement only when the scoreboard is confident; otherwise only the small health terms (+-0.1),
                # so noise in the reward head cannot be farmed
                r = torch.where(r >= 0.5, torch.ones_like(r), r.clamp(-0.1, 0.1))
                end = torch.bernoulli(p_end.clamp(0, 1)).bool()
                rews.append(r); ends.append(end)
                x, reset = to01(env.frames[:, -1]), end
            _, v_last, _ = net.step(x, h)
        r, v, d = torch.stack(rews), torch.stack(vals), torch.stack(ends)
        adv, ret = gae(r, v, d, learner.value_denorm(v_last.float()), learner.cfg.gamma, learner.cfg.gae_lambda)
        resets = torch.zeros_like(d)
        resets[1:] = d[:-1]                                          # after an imagined end the GRU starts fresh
        batch = {"obs": torch.stack(xs), "actions": torch.stack(acts), "logp": torch.stack(logps),
                 "advantages": adv, "returns": ret, "resets": resets, "h0": h0}
        st = learner.update(batch, epochs=1, minibatches=1, update_norm=False, lr_scale=self.cfg.imag_lr_scale,
                            ent_coef=self.cfg.imag_ent_coef)
        # paper: 1 epoch, 1 minibatch (48 x 20). The dream's returns do not move the value normalisation (pilot 1: its
        # scale jumped 0.62 -> 1.48 at warmup); imagined advantages keep the real scale; reduced learning rate.
        with torch.no_grad():                      # how far did that update move the policy on this batch?
            net.train()
            logits, _ = net.unroll(batch["obs"], batch["h0"], batch["resets"])
            new_logp = F.log_softmax(logits.float(), -1).gather(-1, batch["actions"][..., None]).squeeze(-1)
            ratio = torch.exp(new_logp - batch["logp"])
            kl = float(((ratio - 1) - (new_logp - batch["logp"])).mean())
        self.imagined += H * self.n_env
        return {"reward_per_step": float(r.mean()), "p_end": float(d.float().mean()), "kl": kl, "entropy": st["entropy"]}
