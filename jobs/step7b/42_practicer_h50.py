"""Step 7b job 42: the last point of the practice-length sweep (job 40b ran out of memory at H=50 before saving its
summary; the practicer's forward pass now runs in chunks). Same settings as 40b: starts at episode beginnings,
300 updates, 64 real games. 40b: H=15 -> score 2.35, H=30 -> 3.58."""
import pathlib

from dreamcrafter.agents.jobs import Log, best_scoreboard, chosen_sampler_steps, download, mark_done, upload_json
from dreamcrafter.agents.practicer import train_practicer
from dreamcrafter.export.dream_onnx import load_dream
from dreamcrafter.world_model.step4 import prepare_cache

log = Log("42_practicer_h50")
cache = prepare_cache(out=pathlib.Path("/content/cache/v0pos"))
den, sb, _ = load_dream(download("06_memory/mem_v2/weights_5000.pt"))
den, sb = den.cuda(), best_scoreboard(sb.cuda(), log)
steps = chosen_sampler_steps(log)
r = train_practicer("07b/sweep_h50", den, sb, cache, updates=300, batch=64, seed=0, horizon=50, eval_every=10_000,
                    final_episodes=64, start_window=1, sampler_steps=steps, log=log)
log(f"H=50: real-game score {r['real_game']['score']:.2f} after {r['dream_frames']:,} dream frames ({r['minutes']} min)")
upload_json({"by_horizon": {"15": 2.35, "30": 3.58, "50": r["real_game"]["score"]},
             "note": "H=15 and H=30 from job 40b's log; H=50 from this job"}, "07b/practicer_sweep.json")
log.flush()
mark_done("42_practicer_h50")
