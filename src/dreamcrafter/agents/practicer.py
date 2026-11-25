"""The practicer: an actor-critic trained only inside the dream (Step 7, plan section 3.4; DIAMOND-style imagination).

Each update starts B dreams from real contexts of the frame cache, lets the policy act for H dream steps (the dream
draws the frames, the scoreboard predicts the reward and the probability that the game ended), and trains on those
imagined steps:
  - lambda-returns  G_t = r_t + gamma * c_t * ((1 - lambda) * V(s_{t+1}) + lambda * G_{t+1}),  G_H = V(s_H),
    with c_t = 1 - P(end at t);
  - value loss 0.5 (V - G)^2, policy gradient with the advantage (G - V) scaled by a running return range
    (DreamerV3-style: max(1, P95 - P5)), and an entropy bonus;
  - every step is weighted by the probability the game was still running (the product of earlier c).
The agent never sees the real game during training. The real game is only played to *measure* it (every eval_every
updates and at the end), as the plan requires: dream-trained agents can exploit dream glitches with no in-dream sign.
"""

from __future__ import annotations

import io
import time

import numpy as np
import torch
import torch.nn.functional as F

from dreamcrafter.agents.dreamenv import DreamEnv
from dreamcrafter.agents.policy import Policy


def local_path(run: str, suffix: str) -> str:
    """Local file for a run named like an HF folder ("07b/sweep_h15" -> /content/07b_sweep_h15<suffix>); a slash
    in the name made torch.save fail (job 40)."""
    return f"/content/{run.replace('/', '_')}{suffix}"


def lambda_returns(r, c, v, gamma: float, lam: float):
    """r, c [H, B]; v [H+1, B] -> G [H, B]."""
    H = r.shape[0]
    G = torch.empty_like(r)
    nxt = v[H]
    for t in reversed(range(H)):
        nxt = r[t] + gamma * c[t] * ((1 - lam) * v[t + 1] + lam * nxt)
        G[t] = nxt
    return G


class Practicer:
    def __init__(self, env: DreamEnv, seed: int = 0, lr: float = 3e-4, horizon: int = 15, gamma: float = 0.985,
                 lam: float = 0.95, entropy: float = 3e-3, device: str = "cuda", init_policy: dict | None = None,
                 kl_coef: float = 0.0):
        """init_policy: start from these Policy weights (e.g. the copier's); kl_coef > 0 adds KL(start || current)
        on the imagined states, keeping the agent close to where it started (offline model-based RL from imitation)."""
        torch.manual_seed(seed)
        self.env, self.H, self.gamma, self.lam, self.ent, self.dev = env, horizon, gamma, lam, entropy, device
        self.pol = Policy().to(device)
        self.ref, self.kl_coef = None, kl_coef
        if init_policy is not None:
            self.pol.load_state_dict(init_policy)
            if kl_coef > 0:
                self.ref = Policy().to(device)
                self.ref.load_state_dict(init_policy)
                self.ref.eval().requires_grad_(False)
        self.opt = torch.optim.Adam(self.pol.parameters(), lr=lr, eps=1e-5)
        self.scaler = torch.amp.GradScaler(enabled=device == "cuda")
        self.ret_scale = 1.0
        self.update = 0
        self.gen = torch.Generator(device=device).manual_seed(seed)

    def state_dict(self) -> dict:
        return {"pol": self.pol.state_dict(), "opt": self.opt.state_dict(), "scaler": self.scaler.state_dict(),
                "ret_scale": self.ret_scale, "update": self.update}

    def load_state_dict(self, sd: dict) -> None:
        self.pol.load_state_dict(sd["pol"]); self.opt.load_state_dict(sd["opt"]); self.scaler.load_state_dict(sd["scaler"])
        self.ret_scale, self.update = sd["ret_scale"], sd["update"]

    def step(self) -> dict:
        env, H, dev = self.env, self.H, self.dev
        B = env.B
        auto = dict(device_type="cuda", dtype=torch.float16, enabled=dev == "cuda")
        obs = [env.reset()]
        acts, rews, conts = [], [], []
        self.pol.eval()
        for _ in range(H):
            with torch.no_grad(), torch.autocast(**auto):
                a = self.pol.act(obs[-1], generator=self.gen)
            o, r, p_end = env.step(a)
            obs.append(o); acts.append(a); rews.append(r); conts.append(1 - p_end)
        obs = torch.stack(obs)                                   # [H+1, B, 6, 63, 63]
        a, r, c = torch.stack(acts), torch.stack(rews), torch.stack(conts)
        self.pol.train()
        flat = obs.reshape((H + 1) * B, 6, 63, 63)
        outs = []
        for i in range(0, len(flat), 1024):                     # chunks: 51 x 64 frames at once ran out of memory (job 40b, H=50)
            with torch.autocast(**auto):
                outs.append(self.pol(flat[i:i + 1024]))
        logits = torch.cat([o[0] for o in outs]); v = torch.cat([o[1] for o in outs])
        logits, v = logits.float().view(H + 1, B, -1)[:H], v.float().view(H + 1, B)
        with torch.no_grad():
            G = lambda_returns(r, c, v.detach(), self.gamma, self.lam)
            w = torch.cat([torch.ones(1, B, device=dev), torch.cumprod(c, 0)[:-1]])      # P(still running) at t
            lo, hi = torch.quantile(G.flatten(), torch.tensor([0.05, 0.95], device=dev))
            self.ret_scale = 0.99 * self.ret_scale + 0.01 * max(1.0, float(hi - lo))
            adv = (G - v[:H].detach()) / self.ret_scale
        logp = F.log_softmax(logits, -1)
        ent = -(logp.exp() * logp).sum(-1)
        pg = -(logp.gather(-1, a[..., None]).squeeze(-1) * adv)
        loss_pi = ((pg - self.ent * ent) * w).mean()
        loss_v = (0.5 * (v[:H] - G) ** 2 * w).mean()
        loss = loss_pi + loss_v
        kl = torch.zeros(())
        if self.ref is not None:
            with torch.no_grad(), torch.autocast(**auto):
                flat_ref = obs[:H].reshape(H * B, 6, 63, 63)
                ref_logits = torch.cat([self.ref(flat_ref[i:i + 1024])[0] for i in range(0, len(flat_ref), 1024)])
            ref_logp = F.log_softmax(ref_logits.float().view(H, B, -1), -1)
            kl = (ref_logp.exp() * (ref_logp - logp)).sum(-1)
            loss = loss + self.kl_coef * (kl * w).mean()
        self.opt.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.opt)
        gn = torch.nn.utils.clip_grad_norm_(self.pol.parameters(), 1.0)
        self.scaler.step(self.opt); self.scaler.update()
        self.update += 1
        return {"update": self.update, "dream_reward_per_step": float((r * w).sum() / w.sum()),
                "dream_return": float((r * w).sum(0).mean()), "p_end": float((1 - c).mean()),
                "entropy": float(ent.mean()), "value": float(v.mean()), "loss_v": float(loss_v),
                "grad_norm": float(gn), "ret_scale": self.ret_scale, "kl_to_start": float(kl.mean()),
                "actions": np.bincount(a.flatten().cpu().numpy(), minlength=17).tolist()}


def to_bytes(obj) -> bytes:
    buf = io.BytesIO()
    torch.save(obj, buf)
    return buf.getvalue()


def train_practicer(run: str, den, sb, cache_dir, updates: int, batch: int = 128, seed: int = 0, horizon: int = 15,
                    eval_every: int = 250, eval_episodes: int = 64, final_episodes: int = 256, ckpt_minutes: float = 20,
                    eval_max_steps: int = 2000, start_window: int | None = None, sampler_steps: int = 3,
                    log=print, **kw) -> dict:
    """Train with periodic real-game checks; checkpoints to 07_proof/<run>/checkpoint.pt and resumes from it."""
    from dreamcrafter.agents.dreamenv import StartSampler
    from dreamcrafter.agents.jobs import AREA, HF_RUNS, token, upload_file, upload_json
    from dreamcrafter.agents.realgame import evaluate_real

    env = DreamEnv(den, sb, StartSampler(cache_dir, den.cfg.context, seed=seed, start_window=start_window), batch,
                   steps=sampler_steps)
    pr = Practicer(env, seed=seed, horizon=horizon, **kw)
    hist, evals = [], []
    try:
        from huggingface_hub import hf_hub_download
        ck = torch.load(hf_hub_download(HF_RUNS, f"{AREA}/{run}/checkpoint.pt", repo_type="dataset", token=token()),
                        map_location="cuda", weights_only=False)
        pr.load_state_dict(ck["practicer"]); hist, evals = ck["hist"], ck["evals"]
        log(f"{run}: resumed at update {pr.update}")
    except Exception:
        log(f"{run}: starting fresh")
    t0 = last_ck = time.time()

    def checkpoint():
        torch.save({"practicer": pr.state_dict(), "hist": hist, "evals": evals}, local_path(run, "_ck.pt"))
        upload_file(local_path(run, "_ck.pt"), f"{run}/checkpoint.pt")

    def real_check(n, final=False):
        res = evaluate_real(pr.pol, n_episodes=n, seed=seed + (100 if final else 0),
                            max_steps=10_000 if final else eval_max_steps)   # checks are capped to stay cheap
        res["update"] = pr.update
        evals.append(res)
        log(f"{run} update {pr.update}: REAL GAME score {res['score']:.2f} | return {res['return_mean']:.2f} | length "
            f"{res['length_mean']:.0f} | " + ", ".join(f"{k} {v:.0f}" for k, v in res["success_rates"].items() if v > 0))
        return res

    while pr.update < updates:
        out = pr.step()
        hist.append(out)
        if pr.update % 25 == 0:
            m = {k: float(np.mean([h[k] for h in hist[-25:]])) for k in ("dream_return", "p_end", "entropy", "value", "loss_v")}
            fps = batch * horizon * len(hist[-25:]) / max(1e-6, time.time() - t0) if pr.update == 25 else None
            log(f"{run} update {pr.update}/{updates} | dream return {m['dream_return']:.3f} | p_end {m['p_end']:.3f} | "
                f"entropy {m['entropy']:.2f} | V {m['value']:.2f} | {(time.time() - t0) / 60:.1f} min")
        if pr.update % eval_every == 0:
            real_check(eval_episodes)
        if time.time() - last_ck > ckpt_minutes * 60:
            checkpoint(); last_ck = time.time()
            if hasattr(log, "flush"):
                log.flush()
    final = real_check(final_episodes, final=True)
    checkpoint()
    torch.save(pr.pol.state_dict(), local_path(run, ".pt"))
    upload_file(local_path(run, ".pt"), f"{run}/policy.pt")
    summary = {"run": run, "updates": pr.update, "batch": batch, "horizon": horizon, "dream_frames": pr.update * batch * horizon,
               "minutes": round((time.time() - t0) / 60, 1), "real_game": final, "checks": evals,
               "train_tail": {k: float(np.mean([h[k] for h in hist[-50:]])) for k in ("dream_return", "p_end", "entropy")}}
    upload_json(summary, f"{run}/results.json")
    return summary
