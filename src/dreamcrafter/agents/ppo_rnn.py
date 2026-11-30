"""Step 7b: recurrent PPO on Craftax-Classic pixels, as the "best MFRL" agent of Dedieu et al. (ICML 2025, Sec. 3.2,
Sec. 4, Table 3), which reaches reward 55.49% / score 16.77% after 1M environment steps.

Their settings (paper): N_env = 48 parallel games, T_env = 96 steps per rollout, PPO 4 epochs x 8 minibatches (6 envs x
96 steps each), Adam lr 4.5e-4 with linear annealing, gamma 0.925, GAE lambda 0.625, clip 0.2, value coef 1.0, entropy
coef 0.01, max grad norm 0.5, advantages standardised per batch, value targets standardised with a moving average
(alpha 0.95). Network: ImpalaCNN (64, 64, 128) on the 63x63x3 image -> z (8 x 8 x 128 = 8192; per-sample GroupNorm instead of the paper's
BatchNorm, see ImpalaStack); LayerNorm, Linear 256,
ReLU, GRU 256 -> y, ReLU; actor and critic each on [y, z]: LayerNorm, Linear 2048 + ReLU, two residual dense blocks,
LayerNorm, output.

The game runs batched in JAX on the GPU (training worlds: fresh keys from the run seed, never the evaluation family);
the network is PyTorch. Episodes reset automatically. Every finished training episode's achievements are logged, so
the Crafter-paper protocol (success rates over training episodes) and a separate held-out evaluation are both available.

The `imagine` hook (Dyna, Sec. 3.4 of the paper) lets a world model add PPO updates on imagined rollouts after each
real update; see dyna.py.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from dreamcrafter.data.replay import get_env, get_renderer, labels, prepare
from dreamcrafter.expert.evaluate import achievement_names, crafter_score

N_ACTIONS = 17


@dataclass
class PPOConfig:
    total_steps: int = 1_000_000
    n_env: int = 48
    t_env: int = 96
    epochs: int = 4
    minibatches: int = 8
    lr: float = 4.5e-4
    anneal_lr: bool = True
    gamma: float = 0.925
    gae_lambda: float = 0.625
    clip: float = 0.2
    vf_coef: float = 1.0
    ent_coef: float = 0.01
    max_grad_norm: float = 0.5
    value_norm_alpha: float = 0.95
    hidden: int = 256
    head: int = 2048
    channels: tuple = (64, 64, 128)
    actor_init_std: float = 0.01     # orthogonal init of the policy's output layer with this gain (as CleanRL). With
                                     # PyTorch's default init the 2048-wide head starts so confident that the first PPO
                                     # update has KL ~15 and the policy goes deterministic (job 20b; reproduced on CPU)
    value_norm: bool = True          # standardise value targets with a moving average (paper); False = raw returns


# ------------------------------------------------------------------------------------------------ network

class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c1, self.c2 = nn.Conv2d(c, c, 3, padding=1), nn.Conv2d(c, c, 3, padding=1)

    def forward(self, x):
        return x + self.c2(F.relu(self.c1(F.relu(x))))


class ImpalaStack(nn.Module):
    def __init__(self, cin, c):
        super().__init__()
        # Per-sample normalisation (GroupNorm with one group), not BatchNorm: BatchNorm behaves differently in eval
        # mode (acting) and train mode (updating), so PPO's old and new log-probabilities disagreed and the policy
        # collapsed to one action within 50k steps (job 20, first try).
        self.bn, self.conv = nn.GroupNorm(1, cin), nn.Conv2d(cin, c, 3, padding=1)
        self.r1, self.r2 = ResBlock(c), ResBlock(c)

    def forward(self, x):
        x = F.max_pool2d(self.conv(self.bn(x)), 3, 2, padding=1)
        return self.r2(self.r1(x))


class DenseRes(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.l1, self.l2 = nn.Linear(d, d), nn.Linear(d, d)

    def forward(self, x):
        return x + self.l2(F.relu(self.l1(F.relu(x))))


class Head(nn.Module):
    def __init__(self, din, d, out):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(din), nn.Linear(din, d), nn.ReLU(), DenseRes(d), DenseRes(d), nn.LayerNorm(d))
        self.out = nn.Linear(d, out)

    def forward(self, x):
        return self.out(self.net(x))


class ImpalaGRU(nn.Module):
    """obs uint8 [B, 63, 63, 3] (or float [-1, 1] CHW frames via forward_chw) -> logits, value, new hidden."""

    def __init__(self, cfg: PPOConfig = PPOConfig()):
        super().__init__()
        c = cfg.channels
        self.cnn = nn.Sequential(ImpalaStack(3, c[0]), ImpalaStack(c[0], c[1]), ImpalaStack(c[1], c[2]))   # 63->32->16->8
        zdim = c[2] * 8 * 8
        self.pre = nn.Sequential(nn.LayerNorm(zdim), nn.Linear(zdim, cfg.hidden), nn.ReLU())
        self.gru = nn.GRUCell(cfg.hidden, cfg.hidden)
        self.actor = Head(zdim + cfg.hidden, cfg.head, N_ACTIONS)
        self.critic = Head(zdim + cfg.hidden, cfg.head, 1)
        self.hidden = cfg.hidden
        if cfg.actor_init_std > 0:
            nn.init.orthogonal_(self.actor.out.weight, gain=cfg.actor_init_std); nn.init.zeros_(self.actor.out.bias)
            nn.init.orthogonal_(self.critic.out.weight, gain=1.0); nn.init.zeros_(self.critic.out.bias)

    def initial(self, B, device):
        return torch.zeros(B, self.hidden, device=device)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """x float [B, 3, 63, 63] in [0, 1]."""
        return F.relu(self.cnn(x)).flatten(1)

    def step(self, x, h, reset=None):
        """One timestep. x float [B, 3, 63, 63] in [0, 1]; h [B, H]; reset [B] bool (start of an episode: zero h)."""
        if reset is not None:
            h = h * (~reset).float()[:, None]
        z = self.encode(x)
        h = self.gru(self.pre(z), h)
        yz = torch.cat([F.relu(h), z], -1)
        return self.actor(yz), self.critic(yz).squeeze(-1), h

    def unroll(self, x, h0, resets):
        """x [T, B, 3, 63, 63]; h0 [B, H]; resets [T, B] -> logits [T, B, A], values [T, B]."""
        T, B = x.shape[:2]
        z = self.encode(x.flatten(0, 1)).view(T, B, -1)
        p = self.pre(z)
        h, ys = h0, []
        for t in range(T):
            h = h * (~resets[t]).float()[:, None]
            h = self.gru(p[t], h)
            ys.append(F.relu(h))
        yz = torch.cat([torch.stack(ys), z], -1)
        return self.actor(yz), self.critic(yz).squeeze(-1)


def u8_to_input(frames_u8: torch.Tensor) -> torch.Tensor:
    """uint8 [..., 63, 63, 3] -> float [..., 3, 63, 63] in [0, 1]."""
    return frames_u8.movedim(-1, -3).float() / 255.0


# ------------------------------------------------------------------------------------------------ game (JAX)

@lru_cache(maxsize=None)
def _game():
    prepare()
    env, params = get_env()
    render = get_renderer()

    def fresh(key):
        k_world, k_ep = jax.random.split(key)
        _, s = env.reset(k_world, params)
        return s

    def info(s):                                   # labels of the state whose frame is shown (HUD numbers, position)
        lab = labels(s)
        return {"inventory": lab["inventory"], "vitals": lab["vitals"], "position": lab["position"]}

    @jax.jit
    def reset_all(keys):
        s = jax.vmap(fresh)(keys)
        return s, jax.vmap(render)(s), jax.vmap(info)(s)

    @jax.jit
    def step_all(states, actions, keys, reset_keys):
        def one(s, a, k, rk):
            _, ns, r, d, _ = env.step(k, s, a, params)
            ach = ns.achievements
            ns = jax.tree.map(lambda x, y: jnp.where(d, x, y), fresh(rk), ns)      # auto-reset on episode end
            return ns, r, d, ach
        ns, r, d, ach = jax.vmap(one)(states, actions, keys, reset_keys)
        return ns, jax.vmap(render)(ns), r, d, ach, jax.vmap(info)(ns)

    return reset_all, step_all


class CraftaxVec:
    """N training games; frames uint8 [N, 63, 63, 3] on the GPU as torch tensors."""

    def __init__(self, n: int, seed: int, device="cuda"):
        assert seed < 1_000_000, "training seeds stay below the evaluation key family"
        self.n, self.dev = n, device
        self.key = jax.random.PRNGKey(seed)
        self.reset_all, self.step_all = _game()
        self.key, k = jax.random.split(self.key)
        self.states, f, inf = self.reset_all(jax.random.split(k, n))
        self.frame = torch.as_tensor(np.array(f), device=device)
        self.info = {k: np.asarray(v) for k, v in inf.items()}     # labels of the current frame
        self.ep_return, self.ep_len = np.zeros(n), np.zeros(n, np.int64)

    def step(self, actions: torch.Tensor):
        self.key, k1, k2 = jax.random.split(self.key, 3)
        a = jnp.asarray(actions.cpu().numpy(), jnp.int32)
        self.states, f, r, d, ach, inf = self.step_all(self.states, a, jax.random.split(k1, self.n), jax.random.split(k2, self.n))
        r, d, ach = np.asarray(r), np.asarray(d), np.asarray(ach)
        self.ep_return += r; self.ep_len += 1
        finished = [{"return": float(self.ep_return[i]), "length": int(self.ep_len[i]), "achievements": ach[i].copy()}
                    for i in np.flatnonzero(d)]
        self.ep_return[d] = 0; self.ep_len[d] = 0
        self.frame = torch.as_tensor(np.array(f), device=self.dev)
        self.info = {k: np.asarray(v) for k, v in inf.items()}
        return self.frame, torch.as_tensor(r, device=self.dev, dtype=torch.float32), torch.as_tensor(d, device=self.dev), finished, self.info


def scores(episodes: list[dict]) -> dict:
    """Crafter metrics over a list of finished episodes: success % per achievement, score, reward % (mean success)."""
    names = achievement_names()
    if not episodes:
        return {"episodes": 0}
    ach = np.stack([e["achievements"] for e in episodes]).astype(np.float64)
    rates = 100 * ach.mean(0)
    return {"episodes": len(episodes), "score": crafter_score(rates), "reward_pct": float(rates.mean()),
            "return_mean": float(np.mean([e["return"] for e in episodes])),
            "length_mean": float(np.mean([e["length"] for e in episodes])),
            "success_rates": {n: float(x) for n, x in zip(names, rates)}}


# ------------------------------------------------------------------------------------------------ PPO

class ValueNorm:
    """Moving mean/std of the value targets (alpha = 0.95, as in the paper)."""

    def __init__(self, alpha: float):
        self.alpha, self.mean, self.var = alpha, 0.0, 1.0

    def update(self, x: torch.Tensor):
        self.mean = self.alpha * self.mean + (1 - self.alpha) * float(x.mean())
        self.var = self.alpha * self.var + (1 - self.alpha) * float(x.var())

    @property
    def std(self):
        return math.sqrt(max(self.var, 1e-8))


def gae(r, v, d, v_last, gamma, lam):
    """r, v, d [T, B] (d = episode ended after step t); v_last [B] -> advantages, returns [T, B]."""
    T = r.shape[0]
    adv = torch.zeros_like(r)
    last = torch.zeros_like(v_last)
    for t in reversed(range(T)):
        nv = v_last if t == T - 1 else v[t + 1]
        nonterm = 1.0 - d[t].float()
        delta = r[t] + gamma * nv * nonterm - v[t]
        last = delta + gamma * lam * nonterm * last
        adv[t] = last
    return adv, adv + v


class PPOLearner:
    """PPO update on a batch of sequences (real or imagined): obs uint8-derived float [T, B, 3, 63, 63], actions,
    old log-probs, advantages and returns (in raw reward units), resets [T, B], initial hidden [B, H]."""

    def __init__(self, net: ImpalaGRU, cfg: PPOConfig, device="cuda"):
        self.net, self.cfg, self.dev = net, cfg, device
        self.opt = torch.optim.Adam(net.parameters(), lr=cfg.lr, eps=1e-5)
        self.vnorm = ValueNorm(cfg.value_norm_alpha)
        self.adv_std = 1.0                     # moving std of REAL advantages (scale for imagined batches)

    def set_lr(self, frac_done: float):
        if self.cfg.anneal_lr:
            for g in self.opt.param_groups:
                g["lr"] = self.cfg.lr * max(0.0, 1.0 - frac_done)

    def update(self, batch: dict, epochs: int | None = None, minibatches: int | None = None, update_norm: bool = True,
               lr_scale: float = 1.0, ent_coef: float | None = None) -> dict:
        """ent_coef: overrides cfg.ent_coef for this update (Dedieu et al. use 0.05 for imagined data against action
        collapse). update_norm=False: do not move the value-normalisation statistics (imagined batches: the dream's returns
        must not rescale the value targets of real data)."""
        cfg = self.cfg
        ent_c = cfg.ent_coef if ent_coef is None else ent_coef
        epochs = epochs or cfg.epochs
        minibatches = minibatches or cfg.minibatches
        T, B = batch["actions"].shape
        if cfg.value_norm and update_norm:
            self.vnorm.update(batch["returns"])
        ret_n = (batch["returns"] - self.vnorm.mean) / self.vnorm.std
        adv = batch["advantages"]
        if update_norm:                        # real data: standardise, and remember the real scale
            self.adv_std = 0.95 * self.adv_std + 0.05 * float(adv.std())
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        else:                                  # imagined data: real scale, so the dream's noise is not blown up to
            adv = (adv - adv.mean()) / max(self.adv_std, 1e-3)   # full-size updates (pilots 1-2 collapsed)
        if lr_scale != 1.0:
            saved = [g["lr"] for g in self.opt.param_groups]
            for g in self.opt.param_groups:
                g["lr"] *= lr_scale
        per = max(1, B // minibatches)
        stats = []
        self.net.train()
        for _ in range(epochs):
            perm = torch.randperm(B, device=self.dev)
            for m in range(0, B, per):
                idx = perm[m:m + per]
                logits, v = self.net.unroll(batch["obs"][:, idx], batch["h0"][idx], batch["resets"][:, idx])
                logp_all = F.log_softmax(logits.float(), -1)
                logp = logp_all.gather(-1, batch["actions"][:, idx, None]).squeeze(-1)
                ratio = torch.exp(logp - batch["logp"][:, idx])
                a = adv[:, idx]
                pg = -torch.min(ratio * a, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * a).mean()
                vl = 0.5 * ((v.float() - ret_n[:, idx]) ** 2).mean()
                ent = -(logp_all.exp() * logp_all).sum(-1).mean()
                loss = pg + cfg.vf_coef * vl - ent_c * ent
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                gn = nn.utils.clip_grad_norm_(self.net.parameters(), cfg.max_grad_norm)
                self.opt.step()
                with torch.no_grad():
                    lr_ = logp - batch["logp"][:, idx]
                    kl = ((ratio - 1) - lr_).mean()                    # approx KL (Schulman's k3 estimator)
                    clipfrac = ((ratio - 1).abs() > cfg.clip).float().mean()
                stats.append((pg.item(), vl.item(), ent.item(), float(gn), kl.item(), clipfrac.item(),
                              logits.float().std().item(), logits.float().abs().max().item()))
        if lr_scale != 1.0:
            for g, lr in zip(self.opt.param_groups, saved):
                g["lr"] = lr
        s = np.mean(stats, 0)
        return {"pg": s[0], "vl": s[1], "entropy": s[2], "grad_norm": s[3], "approx_kl": s[4], "clipfrac": s[5],
                "logit_std": s[6], "logit_absmax": s[7], "adv_std_raw": float(batch["advantages"].std()),
                "ret_mean": float(batch["returns"].mean()), "vnorm_std": self.vnorm.std}

    def value_denorm(self, v: torch.Tensor) -> torch.Tensor:
        return v * self.vnorm.std + self.vnorm.mean


def collect(env: CraftaxVec, net: ImpalaGRU, h: torch.Tensor, learner: PPOLearner, T: int, start_reset: torch.Tensor,
            on_step=None):
    """T steps of real play. Returns the batch for PPO, the final hidden state and the finished episodes."""
    dev = env.dev
    obs, acts, logps, vals, rews, dones, resets = [], [], [], [], [], [], []
    h0 = h.clone()
    reset = start_reset
    finished = []
    net.eval()
    for t in range(T):
        x = u8_to_input(env.frame)
        with torch.no_grad():
            logits, v, h_new = net.step(x, h, reset)
            a = torch.distributions.Categorical(logits=logits.float()).sample()
            logp = F.log_softmax(logits.float(), -1).gather(-1, a[:, None]).squeeze(-1)
        obs.append(env.frame); resets.append(reset)
        cur_info = env.info
        frame, r, d, fin, _ = env.step(a)
        if on_step is not None:                       # the frame, ITS labels, the action and what followed
            on_step(obs[-1], cur_info, a, r, d)
        finished += fin
        acts.append(a); logps.append(logp); vals.append(learner.value_denorm(v.float())); rews.append(r); dones.append(d)
        h, reset = h_new, d
    with torch.no_grad():
        _, v_last, _ = net.step(u8_to_input(env.frame), h, reset)
    r, v, d = torch.stack(rews), torch.stack(vals), torch.stack(dones)
    adv, ret = gae(r, v, d, learner.value_denorm(v_last.float()), learner.cfg.gamma, learner.cfg.gae_lambda)
    batch = {"obs": u8_to_input(torch.stack(obs)), "actions": torch.stack(acts), "logp": torch.stack(logps),
             "advantages": adv, "returns": ret, "resets": torch.stack(resets), "h0": h0}
    return batch, h, reset, finished


@torch.no_grad()
def evaluate_recurrent(net: ImpalaGRU, n_episodes: int = 256, seed: int = 0, max_steps: int = 10_000, greedy: bool = False,
                       device="cuda", log=None) -> dict:
    """Held-out evaluation worlds (dreamcrafter.env.seeds.eval_world_keys), one episode each, no auto-reset."""
    from dreamcrafter.agents.realgame import _fns
    from dreamcrafter.env.seeds import eval_world_keys

    t0 = time.time()
    reset_batch, step_batch = _fns()
    wk = jnp.asarray(eval_world_keys(n_episodes))
    ek = jax.vmap(lambda k: jax.random.fold_in(k, 1000 + seed))(wk)
    states, frame = reset_batch(wk, ek)
    h = net.initial(n_episodes, device)
    finished = np.zeros(n_episodes, bool)
    ret, length = np.zeros(n_episodes), np.zeros(n_episodes, np.int64)
    ach = np.zeros((n_episodes, len(achievement_names())), bool)
    g = torch.Generator(device=device).manual_seed(seed)
    net.eval()
    for t in range(max_steps):
        logits, _, h = net.step(u8_to_input(torch.as_tensor(np.asarray(frame), device=device)), h)
        a = logits.argmax(-1) if greedy else torch.multinomial(torch.softmax(logits.float(), -1), 1, generator=g).squeeze(-1)
        states, r, d, frame, achv = step_batch(states, jnp.asarray(a.cpu().numpy(), jnp.int32), ek, t)
        r, d, achv = np.asarray(r), np.asarray(d), np.asarray(achv)
        alive = ~finished
        ret += r * alive; length += alive
        ach = np.where(alive[:, None], achv, ach)
        finished |= d
        if log and t % 2000 == 1999:
            log(f"held-out eval: step {t + 1}, {finished.sum()}/{n_episodes} finished")
        if finished.all():
            break
    eps = [{"return": float(ret[i]), "length": int(length[i]), "achievements": ach[i]} for i in range(n_episodes)]
    out = scores(eps)
    out.update({"seed": seed, "greedy": greedy, "all_finished": bool(finished.all()), "seconds": round(time.time() - t0, 1)})
    return out


def train(cfg: PPOConfig, seed: int, device="cuda", log=print, imagine=None, on_step=None, checkpoint=None,
          resume: dict | None = None, log_every: int = 10) -> dict:
    """Real-environment PPO with an optional Dyna hook: imagine(net, learner, t) runs PPO updates on imagined data
    after each real update (it decides itself whether to act, e.g. only after a warmup). on_step(frame_u8,
    labels_of_that_frame, action, reward, done) sees every real transition (to fill a replay buffer).
    checkpoint(state_dict) is called every ~20 min."""
    torch.manual_seed(seed); np.random.seed(seed)
    net = ImpalaGRU(cfg).to(device)
    learner = PPOLearner(net, cfg, device)
    env = CraftaxVec(cfg.n_env, seed, device)
    h, reset = net.initial(cfg.n_env, device), torch.ones(cfg.n_env, dtype=torch.bool, device=device)
    t, episodes, history = 0, [], []
    if resume:
        net.load_state_dict(resume["net"]); learner.opt.load_state_dict(resume["opt"])
        learner.vnorm.mean, learner.vnorm.var = resume["vnorm"]
        t, episodes, history = resume["t"], resume["episodes"], resume["history"]
        log(f"resumed at {t:,} environment steps")
    per_iter = cfg.n_env * cfg.t_env
    t0, last_ck = time.time(), time.time()
    while t < cfg.total_steps:
        learner.set_lr(t / cfg.total_steps)
        batch, h, reset, fin = collect(env, net, h, learner, cfg.t_env, reset, on_step)
        t += per_iter
        episodes += fin
        st = learner.update(batch)
        if imagine is not None:
            st.update(imagine(net, learner, t) or {})
        if (t // per_iter) % log_every == 0 or t >= cfg.total_steps:
            recent = scores(episodes[-200:])
            row = {"t": t, "minutes": round((time.time() - t0) / 60, 1), **{k: v for k, v in st.items() if not isinstance(v, (list, dict))},
                   "recent_score": recent.get("score"), "recent_reward_pct": recent.get("reward_pct"), "episodes": len(episodes)}
            history.append(row)
            log(f"t {t:,} | {row['minutes']} min | recent 200 episodes: score {row['recent_score'] or 0:.2f} "
                f"reward {row['recent_reward_pct'] or 0:.1f}% | entropy {st['entropy']:.2f} | kl {st['approx_kl']:.4f} "
                f"clip {st['clipfrac']:.2f} | logit std {st['logit_std']:.1f} max {st['logit_absmax']:.0f} | "
                f"adv std {st['adv_std_raw']:.3f} vnorm std {st['vnorm_std']:.3f}"
                + (f" | dream steps {st['wm_steps']:,} loss {st.get('wm_loss_denoise', 0):.4f} sb {st.get('wm_loss_scoreboard', 0):.3f}"
                   if 'wm_steps' in st else "")
                + (f" | imagined {st.get('imagined_frames', 0):,}" if 'imagined_frames' in st else "")
                + (f" (r/step {st['imag_reward_per_step']:.3f} p_end {st['imag_p_end']:.3f} kl {st.get('imag_kl', 0):.3f} updates {st.get('ac_updates_done')})"
                   if 'imag_reward_per_step' in st else ""))
        if checkpoint is not None and time.time() - last_ck > 20 * 60:
            checkpoint({"net": net.state_dict(), "opt": learner.opt.state_dict(), "vnorm": (learner.vnorm.mean, learner.vnorm.var),
                        "t": t, "episodes": episodes, "history": history})
            last_ck = time.time()
    return {"net": net, "learner": learner, "episodes": episodes, "history": history, "config": asdict(cfg),
            "train_protocol": scores(episodes), "minutes": round((time.time() - t0) / 60, 1)}
