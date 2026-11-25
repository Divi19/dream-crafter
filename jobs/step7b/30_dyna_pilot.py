"""Step 7b job 30: Dyna pilot, 500k environment steps, seed 0. Recurrent PPO on real data + our dream (trained online
from this run's own data only) for imagined PPO updates after a 200k-step warmup. Compared with job 20 (model-free) at
the same step count; this decides the full 1M runs. Denoising steps for imagination: the fewest whose 10-step terrain
accuracy is within 0.02 of 3 steps (job 10). Time caps keep each iteration to ~2 min of dream work."""
import json

import torch

from dreamcrafter.agents.dyna import Dyna, DynaConfig
from dreamcrafter.agents.jobs import Log, download, mark_done, upload_file, upload_json
from dreamcrafter.agents.ppo_rnn import PPOConfig, evaluate_recurrent, scores, train

RUN = "07b/dyna_pilot_s0"
log = Log("30_dyna_pilot")
steps = 3
try:
    chk = json.load(open(download("07_proof/07b/dream_checks.json")))["sampler_steps"]
    ref = chk["3"]["h10_tiles"]
    steps = min(int(s) for s, v in chk.items() if v["h10_tiles"] >= ref - 0.02)
except Exception as e:
    log(f"no dream_checks.json ({e}); using 3 denoising steps")
log(f"imagination uses {steps} denoising step(s)")
cfg = PPOConfig(total_steps=500_000)
dyna = Dyna(DynaConfig(sampler_steps=steps, wm_updates=100, wm_seconds=60, ac_updates=30, imag_seconds=60),
            n_env=cfg.n_env, total_steps=1_000_000, log=log)      # anneal as if the run were 1M long
out = train(cfg, seed=0, log=log, imagine=dyna, on_step=dyna.on_step)
torch.save(out["net"].state_dict(), "/content/dyna_pilot.pt"); upload_file("/content/dyna_pilot.pt", f"{RUN}/policy.pt")
torch.save({"den": dyna.den.state_dict(), "sb": dyna.sb.state_dict()}, "/content/dyna_pilot_dream.pt")
upload_file("/content/dyna_pilot_dream.pt", f"{RUN}/dream.pt")
ev = evaluate_recurrent(out["net"], n_episodes=128, seed=0, log=log)
log(f"pilot @500k: last-200 training episodes score {scores(out['episodes'][-200:]).get('score', 0):.2f} | held-out 128: score "
    f"{ev['score']:.2f} reward {ev['reward_pct']:.2f}% | imagined frames {dyna.imagined:,} | dream steps {dyna.wm_steps:,}")
upload_json({"run": RUN, "sampler_steps": steps, "history": out["history"], "minutes": out["minutes"],
             "train_last_200": scores(out["episodes"][-200:]), "held_out_128": ev,
             "imagined_frames": dyna.imagined, "wm_steps": dyna.wm_steps}, f"{RUN}/results.json")
log.flush()
mark_done("30_dyna_pilot")
