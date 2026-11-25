"""Step 7b job 40 (fix plan 1-3): the dream-only practicer of Step 7, now starting at the BEGINNING of real games
(every achievement still to earn), with imagined runs of 15, 30 and 50 steps; 300 updates each, then 64 real games.
Step 7 (mid-episode starts, 15 steps) scored 1.26 / 2.54 at update 300. Writes 07_proof/07b/practicer_sweep.json."""
import json
import pathlib

from dreamcrafter.agents.jobs import Log, best_scoreboard, chosen_sampler_steps, download, mark_done, upload_json
from dreamcrafter.agents.practicer import train_practicer
from dreamcrafter.export.dream_onnx import load_dream
from dreamcrafter.world_model.step4 import prepare_cache

log = Log("40b_practicer_sweep")
cache = prepare_cache(out=pathlib.Path("/content/cache/v0pos"))
den, sb, _ = load_dream(download("06_memory/mem_v2/weights_5000.pt"))
den, sb = den.cuda(), best_scoreboard(sb.cuda(), log)
steps = chosen_sampler_steps(log)
out = {}
for H in (15, 30, 50):
    r = train_practicer(f"07b/sweep_h{H}", den, sb, cache, updates=300, batch=64, seed=0, horizon=H, eval_every=10_000,
                        final_episodes=64, start_window=1, sampler_steps=steps, log=log)
    out[H] = {"score": r["real_game"]["score"], "reward_pct": sum(r["real_game"]["success_rates"].values()) / 22,
              "success_rates": r["real_game"]["success_rates"], "minutes": r["minutes"], "dream_frames": r["dream_frames"]}
    log(f"H={H}: real-game score {out[H]['score']:.2f} after {r['dream_frames']:,} dream frames ({r['minutes']} min)")
best = max(out, key=lambda h: out[h]["score"])
upload_json({"sampler_steps": steps, "by_horizon": out, "best_horizon": best}, "07b/practicer_sweep.json")
log(f"best horizon {best}")
log.flush()
mark_done("40b_practicer_sweep")
