"""Step 7b job 41 (fix plan 3, model-based offline RL from imitation): start from the copier (seed 0, real-game score
44.7) and practise ONLY inside the mem_v2 dream, with a KL term keeping it near the copier; horizon from job 40.
600 updates, real-game checks every 200 (64 games, capped 2,000 steps), 256 games at the end."""
import json
import pathlib

import torch

from dreamcrafter.agents.jobs import Log, best_scoreboard, chosen_sampler_steps, download, mark_done
from dreamcrafter.agents.practicer import train_practicer
from dreamcrafter.export.dream_onnx import load_dream
from dreamcrafter.world_model.step4 import prepare_cache

log = Log("41_refine_copier")
cache = prepare_cache(out=pathlib.Path("/content/cache/v0pos"))
den, sb, _ = load_dream(download("06_memory/mem_v2/weights_5000.pt"))
den, sb = den.cuda(), best_scoreboard(sb.cuda(), log)
steps = chosen_sampler_steps(log)
try:
    H = int(json.load(open(download("07_proof/07b/practicer_sweep.json")))["best_horizon"])
except Exception:
    H = 30            # job 40b measured H=15 -> 2.35, H=30 -> 3.58 (H=50 ran out of memory before its summary)
log(f"horizon {H}")
copier = torch.load(download("07_proof/copier_s0/policy.pt"), map_location="cuda")
r = train_practicer("07b/refined_copier_s0", den, sb, cache, updates=600, batch=64, seed=0, horizon=H, eval_every=200,
                    final_episodes=256, sampler_steps=steps, init_policy=copier, kl_coef=0.05, lr=1e-4, log=log)
log(f"refined copier: real-game score {r['real_game']['score']:.2f} (copier alone 44.67)")
log.flush()
mark_done("41_refine_copier")
