"""Step 7 job 02b (replaces 02, whose random single-frame reads trained at 2.4 steps/s): the copier (behaviour cloning on the expert episodes of the frozen dataset v0), 3 seeds.
Each seed: 15k steps, then 256 real-game episodes on held-out worlds. Weights and results to 07_proof/copier_s<seed>/."""
import json
import pathlib

import numpy as np
import torch

from dreamcrafter.agents.copier import train_copier
from dreamcrafter.agents.jobs import Log, mark_done, upload_file, upload_json
from dreamcrafter.agents.realgame import evaluate_real
from dreamcrafter.evals.step3 import load_shards
from dreamcrafter.world_model.step4 import prepare_cache

log = Log("02b_copier")
cache = prepare_cache(out=pathlib.Path("/content/cache/v0pos"))
policy_of_episode = np.concatenate([s["policy"] for s in load_shards("v0")])
for seed in (0, 1, 2):
    run = f"copier_s{seed}"
    pol, info = train_copier(cache, policy_of_episode, steps=15_000, seed=seed, log=log)
    torch.save(pol.state_dict(), f"/content/{run}.pt")
    upload_file(f"/content/{run}.pt", f"{run}/policy.pt")
    res = evaluate_real(pol, n_episodes=256, seed=seed, log=log)
    log(f"{run}: real-game score {res['score']:.2f} | return {res['return_mean']:.2f} | length {res['length_mean']:.0f} | "
        + ", ".join(f"{k} {v:.0f}" for k, v in res["success_rates"].items() if v > 0))
    upload_json({"run": run, "train": info, "real_game": res}, f"{run}/results.json")
    log.flush()
mark_done("02b_copier")
