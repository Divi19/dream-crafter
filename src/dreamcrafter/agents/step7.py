"""Step 7 pipeline (copier vs. practicer), one function per Colab cell. Results go to the private HF
runs repo, 07_agents/<run>/. Reuses the Step 4 frame cache (dataset v0) and a dream checkpoint.

    cache = prepare_cache(max_frames=1_500_000)                    # dreamcrafter.world_model.step4
    speed = speed_check(weights, cache)                             # measured speeds -> units for the real runs
    base = baselines()                                              # random policy in the real game
    copier("copier_s0", cache, seed=0)
    practicer("practicer_s0", weights, cache, seed=0)
"""

from __future__ import annotations

import json
import pathlib
import time

import torch

from dreamcrafter.world_model.step4 import HF_RUNS, _token

WORK = pathlib.Path("/content/runs/07_agents")
L4_UNITS_PER_HOUR = 1.94


def _mirror_and_log(run: str):
    from dreamcrafter.hub import HubMirror

    run_dir = WORK / run
    run_dir.mkdir(parents=True, exist_ok=True)
    mirror = HubMirror(HF_RUNS, f"07_agents/{run}", run_dir, token=_token(), log=lambda m: print(m, flush=True))
    if not (run_dir / "checkpoint.pt").exists():                       # resume from the Hub if this machine has nothing
        from huggingface_hub import hf_hub_download
        for f in mirror.list_remote():
            if f.endswith(("/checkpoint.pt", "/config.json", "/metrics.jsonl", "/train.log")):
                local = run_dir / f[len(f"07_agents/{run}/"):]
                local.parent.mkdir(parents=True, exist_ok=True)
                local.write_bytes(pathlib.Path(hf_hub_download(HF_RUNS, f, repo_type="dataset", token=_token())).read_bytes())
    log_file = open(run_dir / "train.log", "a")

    def log(m):
        line = f"[{time.strftime('%H:%M:%S')}] {m}"
        print(line, flush=True)
        log_file.write(line + "\n"); log_file.flush()

    return run_dir, mirror, log


def real_eval_fn(num_episodes: int = 256, log=print, **kw):
    """eval_fn for the trainers: sampled actions (the policy's own distribution) in the real game."""
    from dreamcrafter.agents.real_eval import evaluate_policy

    def fn(policy, step, *frames):
        r = evaluate_policy(policy, num_episodes=num_episodes, device="cuda", **kw)
        log(f"real game @ {step}: score {r['score']:.2f} | return {r['return_mean']:.2f} | stone-tier+ "
            f"{r['stone_tier_plus_mean']:.1f}% | length {r['length_mean']:.0f} | {r['eval_seconds']:.0f}s")
        return r
    return fn


def build_env(weights: str | pathlib.Path, cache, num_envs: int = 512, frame_stack: int = 1, horizon: int = 256,
              pool_size: int = 4096, start_mode: str = "anywhere", seed: int = 0, **env_kw):
    from dreamcrafter.agents.dream_env import DreamEnv, DreamEnvConfig, StartPool, load_dream

    den, sb = load_dream(weights, "cuda")
    pool = StartPool.from_cache(cache, pool_size, context=den.cfg.context, mode=start_mode, seed=seed, device="cuda")
    cfg = DreamEnvConfig(num_envs=num_envs, frame_stack=frame_stack, horizon=horizon, seed=seed, **env_kw)
    return DreamEnv(den, sb, pool, cfg, device="cuda")


@torch.no_grad()
def speed_check(weights, cache, num_envs=(256, 512), steps: int = 20, bc_steps: int = 100, eval_steps: int = 500) -> dict:
    """Measures what the units estimate needs: dream env frames/s (incl. policy forward), PPO update time,
    copier steps/s and real-game eval steps/s. A few minutes on an L4."""
    from dreamcrafter.agents.copier import bc_batch, bc_loss
    from dreamcrafter.agents.policy import PixelPolicy
    from dreamcrafter.agents.real_eval import evaluate_policy
    from dreamcrafter.data.cache import ClipSampler

    out = {"dream_env": {}}
    pol = PixelPolicy().cuda().eval()
    for n in num_envs:
        env = build_env(weights, cache, num_envs=n)
        obs = env.reset()
        for i in range(steps + 3):
            if i == 3:
                torch.cuda.synchronize(); t0 = time.time()
            a, _ = pol.act(obs)
            obs, *_ = env.step(a)
        torch.cuda.synchronize()
        out["dream_env"][n] = n * steps / (time.time() - t0)
        print(f"dream env, {n} envs: {out['dream_env'][n]:.0f} frames/s", flush=True)
        del env
    with torch.enable_grad():
        pol.train()
        opt = torch.optim.Adam(pol.parameters(), 1e-4)
        smp = ClipSampler(cache, length=2, batch=256, seed=0)
        for i in range(bc_steps + 5):
            if i == 5:
                torch.cuda.synchronize(); t0 = time.time()
            loss, _ = bc_loss(pol, *bc_batch(smp.next(), 1, "cuda"))
            opt.zero_grad(); loss.backward(); opt.step()
        torch.cuda.synchronize()
        out["copier_steps_per_s"] = bc_steps / (time.time() - t0)
        # one PPO minibatch pass, as in train_practicer defaults (512 x 32 / 8 = 2048 samples)
        x = torch.randint(0, 256, (2048, 1, 63, 63, 3), dtype=torch.uint8, device="cuda")
        torch.cuda.synchronize(); t0 = time.time()
        for _ in range(32):                                            # 4 epochs x 8 minibatches
            logits, v = pol(x)
            (logits.logsumexp(-1).mean() + v.mean()).backward()
        torch.cuda.synchronize()
        out["ppo_update_s"] = time.time() - t0
    print(f"copier: {out['copier_steps_per_s']:.1f} steps/s (batch 256) | PPO update: {out['ppo_update_s']:.1f}s", flush=True)
    pol.eval()
    evaluate_policy(pol, num_episodes=256, max_steps=10, device="cuda")      # compile
    r = evaluate_policy(pol, num_episodes=256, max_steps=eval_steps, device="cuda")
    out["eval_env_steps_per_s"] = 256 * r["steps_run"] / r["eval_seconds"]
    print(f"real-game eval: {out['eval_env_steps_per_s']:.0f} env steps/s at 256 episodes", flush=True)
    return out


def baselines(num_episodes: int = 256) -> dict:
    """Random policy in the real game (the floor). The expert's own numbers come from Step 1."""
    from dreamcrafter.agents.real_eval import evaluate_policy

    run_dir, mirror, log = _mirror_and_log("baselines")
    r = evaluate_policy(None, num_episodes=num_episodes, device="cuda")
    log(f"random: score {r['score']:.2f} | return {r['return_mean']:.2f} | stone-tier+ {r['stone_tier_plus_mean']:.1f}%")
    (run_dir / "random.json").write_text(json.dumps(r, indent=1))
    mirror.upload([run_dir / "random.json", run_dir / "train.log"])
    return r


def copier(run: str, cache, seed: int = 0, steps: int = 20_000, frame_stack: int = 1, eval_every: int = 5000,
           eval_episodes: int = 256):
    from dreamcrafter.agents.copier import BCConfig, train_copier
    from dreamcrafter.agents.policy import PolicyConfig

    run_dir, mirror, log = _mirror_and_log(run)
    cfg = BCConfig(run=run, steps=steps, seed=seed, eval_every=eval_every, policy=PolicyConfig(frame_stack=frame_stack))
    return train_copier(cfg, cache, run_dir, eval_fn=real_eval_fn(eval_episodes, log), on_save=mirror.upload, log=log)


def practicer(run: str, weights, cache, seed: int = 0, total_frames: int = 2_000_000, num_envs: int = 512,
              frame_stack: int = 1, horizon: int = 256, eval_every: int = 20, eval_episodes: int = 256,
              init_from: str | None = None, **env_kw):
    from dreamcrafter.agents.policy import PolicyConfig
    from dreamcrafter.agents.practicer import PPOConfig, train_practicer

    run_dir, mirror, log = _mirror_and_log(run)
    env = build_env(weights, cache, num_envs=num_envs, frame_stack=frame_stack, horizon=horizon, seed=seed, **env_kw)
    cfg = PPOConfig(run=run, total_frames=total_frames, seed=seed, eval_every=eval_every, init_from=init_from,
                    policy=PolicyConfig(frame_stack=frame_stack))
    return train_practicer(cfg, env, run_dir, eval_fn=real_eval_fn(eval_episodes, log), on_save=mirror.upload, log=log)
