"""Step 7 job 05: practicer seed 2. Actor-critic trained only inside the mem_v2 dream (map memory): 1,500 updates of
64 dreams x 15 steps (1.44M dream frames, ~160 frames/s on a T4), real-game checks every 300 updates (64 episodes)
and 256 episodes at the end. Resumes from 07_proof/practicer_s2/checkpoint.pt if the runtime was lost."""
import pathlib

from dreamcrafter.agents.jobs import Log, download, mark_done
from dreamcrafter.agents.practicer import train_practicer
from dreamcrafter.export.dream_onnx import load_dream
from dreamcrafter.world_model.step4 import prepare_cache

log = Log("05_practicer_s2")
cache = prepare_cache(out=pathlib.Path("/content/cache/v0pos"))
den, sb, _ = load_dream(download("06_memory/mem_v2/weights_5000.pt"))
s = train_practicer("practicer_s2", den.cuda(), sb.cuda(), cache, updates=1500, batch=64, seed=2,
                    eval_every=300, eval_episodes=64, final_episodes=256, log=log)
log(f"practicer_s2 done: real-game score {s['real_game']['score']:.2f} after {s['dream_frames']:,} dream frames, {s['minutes']} min")
log.flush()
mark_done("05_practicer_s2")
