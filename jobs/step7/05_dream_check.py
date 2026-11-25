"""Step 7 job 05: every agent's return INSIDE the dream, on the same start states (mem_v2 dream, 64 starts x 15 steps,
repeated 20 times with the same seeds for every agent). Compared with the real-game scores this separates two failure modes:
the dream not rewarding good play (the copier also earns little in the dream) from the practicer exploiting the dream
(it earns more in the dream than the copier, yet far less in the real game). Writes 07_proof/dream_check.json."""
import json
import pathlib

import numpy as np
import torch

from dreamcrafter.agents.dreamenv import DreamEnv, StartSampler
from dreamcrafter.agents.jobs import Log, download, mark_done, upload_json
from dreamcrafter.agents.policy import Policy
from dreamcrafter.export.dream_onnx import load_dream
from dreamcrafter.world_model.step4 import prepare_cache

log = Log("05_dream_check")
cache = prepare_cache(out=pathlib.Path("/content/cache/v0pos"))
den, sb, _ = load_dream(download("06_memory/mem_v2/weights_5000.pt"))
den, sb = den.cuda(), sb.cuda()
agents = {"random": None}
for name in ["copier_s0", "copier_s1", "copier_s2", "practicer_s0", "practicer_s1"]:
    try:
        p = Policy().cuda(); p.load_state_dict(torch.load(download(f"07_proof/{name}/policy.pt"), map_location="cuda")); agents[name] = p.eval()
    except Exception as e:
        log(f"{name}: not available ({e})")
out = {}
for name, pol in agents.items():
    env = DreamEnv(den, sb, StartSampler(cache, den.cfg.context, seed=123), 64)
    g = torch.Generator(device="cuda").manual_seed(0)
    torch.manual_seed(0)
    rets, ends, acts = [], [], np.zeros(17)
    for rep in range(20):
        obs, ret, alive = env.reset(), torch.zeros(64, device="cuda"), torch.ones(64, device="cuda")
        for t in range(15):
            if pol is None:
                a = torch.randint(0, 17, (64,), device="cuda", generator=g)
            else:
                with torch.autocast("cuda", dtype=torch.float16):
                    a = pol.act(obs, generator=g)
            acts += np.bincount(a.cpu().numpy(), minlength=17)
            obs, r, p_end = env.step(a)
            ret += r * alive; alive = alive * (1 - p_end)
        rets.append(ret.cpu().numpy()); ends.append(float(1 - alive.mean()))
    r = np.concatenate(rets)
    out[name] = {"dream_return_mean": float(r.mean()), "dream_return_se": float(r.std() / np.sqrt(len(r))),
                 "p_end_by_15": float(np.mean(ends)), "action_share": (acts / acts.sum()).round(4).tolist()}
    log(f"{name}: dream return {r.mean():.3f} +- {r.std() / np.sqrt(len(r)):.3f} per 15 steps | P(end) {np.mean(ends):.3f}")
upload_json(out, "dream_check.json")
log.flush()
mark_done("05_dream_check")
