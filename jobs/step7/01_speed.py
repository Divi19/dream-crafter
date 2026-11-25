"""Step 7 job 01: build the frame cache (kept on this VM for the later jobs) and measure speeds on this GPU:
the dream as an RL environment (mem_v2 with the map memory, nomem_v1 without) at several batch sizes, with the
untrained policy acting, and the real game with the policy acting. Writes 07_proof/speed.json."""
import json
import pathlib
import time

import numpy as np
import torch

from dreamcrafter.agents.dreamenv import DreamEnv, StartSampler
from dreamcrafter.agents.jobs import download, mark_done, upload_json
from dreamcrafter.agents.policy import Policy
from dreamcrafter.agents.realgame import evaluate_real
from dreamcrafter.export.dream_onnx import load_dream
from dreamcrafter.world_model.step4 import prepare_cache

cache = prepare_cache(out=pathlib.Path("/content/cache/v0pos"))
out = {"gpu": torch.cuda.get_device_name(0), "dream": {}, "real": {}}
pol = Policy().cuda().eval()
for name, path in [("mem_v2", "06_memory/mem_v2/weights_5000.pt"), ("nomem_v1", "06_memory/nomem_v1/weights_10000.pt")]:
    den, sb, _ = load_dream(download(path))
    den, sb = den.cuda(), sb.cuda()
    starts = StartSampler(cache, den.cfg.context)
    for B in (64, 128, 256):
        env = DreamEnv(den, sb, starts, B)
        obs = env.reset()
        for _ in range(2):                                   # warm up
            obs, r, e = env.step(pol.act(obs))
        torch.cuda.synchronize(); t0 = time.time(); n = 15
        for _ in range(n):
            with torch.autocast("cuda", dtype=torch.float16):
                a = pol.act(obs)
            obs, r, e = env.step(a)
        torch.cuda.synchronize(); dt = time.time() - t0
        fps = B * n / dt
        out["dream"][f"{name}_B{B}"] = {"frames_per_s": round(fps, 1), "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}
        print(f"dream {name} B={B}: {fps:.0f} frames/s | reward mean {float(r.mean()):.3f} p_end mean {float(e.mean()):.3f}", flush=True)
    del den, sb, env; torch.cuda.empty_cache()
r = evaluate_real(pol, n_episodes=256, seed=0, max_steps=1000, log=lambda m: print(m, flush=True))
steps = r["length_mean"] * 256
out["real"] = {"episodes": 256, "seconds": r["seconds"], "agent_steps_per_s": round(steps / r["seconds"], 1),
               "random_policy_score": r["score"], "length_mean": r["length_mean"]}
print("real game:", out["real"], flush=True)
upload_json(out, "speed.json")
mark_done("01_speed")
