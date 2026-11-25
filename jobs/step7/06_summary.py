"""Step 7 job 06: random-policy baseline on the same 256 held-out worlds (seed 0), then 07_proof/summary.json with every
agent's real-game result (copier and practicer seeds, random). The expert reference is Step 1's held-out evaluation."""
import json

import numpy as np
import torch

from dreamcrafter.agents.jobs import Log, download, mark_done, upload_json
from dreamcrafter.agents.policy import Policy
from dreamcrafter.agents.realgame import evaluate_real

log = Log("06_summary")
rand = Policy().cuda()                       # zero-initialised policy head = uniform over the 17 actions
res_random = evaluate_real(rand, n_episodes=256, seed=0, log=log)
log(f"random: score {res_random['score']:.2f} | return {res_random['return_mean']:.2f} | length {res_random['length_mean']:.0f}")
runs = {"random": res_random}
for name in [f"copier_s{s}" for s in range(3)] + [f"practicer_s{s}" for s in range(3)]:
    try:
        runs[name] = json.load(open(download(f"07_proof/{name}/results.json")))["real_game"]
    except Exception as e:
        log(f"{name}: no results ({e})")
names = list(next(iter(runs.values()))["success_rates"])
table = {k: {"score": v["score"], "return": v["return_mean"], "length": v["length_mean"], **v["success_rates"]} for k, v in runs.items()}
groups = {}
for g in ("copier", "practicer"):
    rs = [table[k] for k in table if k.startswith(g)]
    if rs:
        groups[g] = {m: {"mean": float(np.mean([r[m] for r in rs])), "min": float(np.min([r[m] for r in rs])),
                         "max": float(np.max([r[m] for r in rs]))} for m in rs[0]}
upload_json({"per_run": table, "per_group": groups, "achievements": names}, "summary.json")
for g, d in groups.items():
    log(f"{g}: score mean {d['score']['mean']:.2f} (min {d['score']['min']:.2f}, max {d['score']['max']:.2f})")
log.flush()
mark_done("06_summary")
