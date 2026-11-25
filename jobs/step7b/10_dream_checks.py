"""Step 7b job 10: is the mem_v2 dream a correct and fast training ground?
(a) scoreboard reward / game-over predictions vs real transitions on held-out eval worlds (eval-v0 cache);
(b) dream quality and speed at 1, 2 and 3 denoising steps. Writes 07b/dream_checks.json."""
import pathlib

from dreamcrafter.agents.dream_checks import sampler_steps, scoreboard_accuracy
from dreamcrafter.agents.jobs import Log, download, mark_done, upload_json
from dreamcrafter.data.cache import build_cache
from dreamcrafter.export.dream_onnx import load_dream
from dreamcrafter.world_model.step4 import load_referee_and_eval, prepare_cache

log = Log("10_dream_checks")
cache = prepare_cache(out=pathlib.Path("/content/cache/v0pos"))          # training worlds (start states for the speed test)
referee, shards_eval = load_referee_and_eval()
ev = pathlib.Path("/content/cache/evalpos")
if not (ev / "meta.json").exists():
    build_cache(shards_eval, ev, max_frames=300_000, seed=1, log=log)    # held-out worlds only
den, sb, _ = load_dream(download("06_memory/mem_v2/weights_5000.pt"))
den, sb = den.cuda(), sb.cuda()
acc = scoreboard_accuracy(sb, ev)
log("scoreboard on held-out transitions: " + ", ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in acc.items()))
steps = sampler_steps(den, sb, referee, shards_eval, cache, log=log)
upload_json({"scoreboard": acc, "sampler_steps": steps}, "07b/dream_checks.json")
log.flush()
mark_done("10_dream_checks")
