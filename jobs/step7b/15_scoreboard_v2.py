"""Step 7b job 15 (fix plan 3.2): job 10 found the mem_v2 scoreboard catches 71% of achievement rewards (target 80%)
and gives deaths a mean P(end) of 0.39. Fine-tune the scoreboard only (denoiser untouched) with rewards and game-overs
weighted x10 and 25% event clips, then re-check on the held-out cache. Saved as 07_proof/07b/scoreboard_v2.pt; the
offline practicer jobs (40, 41) use it when it beats the original."""
import pathlib

import numpy as np
import torch

from dreamcrafter.agents.dream_checks import scoreboard_accuracy
from dreamcrafter.agents.jobs import Log, download, mark_done, upload_file, upload_json
from dreamcrafter.data.cache import ClipSampler
from dreamcrafter.export.dream_onnx import load_dream
from dreamcrafter.world_model.step4 import prepare_cache
from dreamcrafter.world_model.train import batch_to_torch

log = Log("15_scoreboard_v2")
cache = prepare_cache(out=pathlib.Path("/content/cache/v0pos"))
ev = pathlib.Path("/content/cache/evalpos")
_, sb, _ = load_dream(download("06_memory/mem_v2/weights_5000.pt"))
sb = sb.cuda()
before = scoreboard_accuracy(sb, ev)
sb.event_weight = 10.0
sampler = ClipSampler(cache, length=sb.context + 4, batch=64, seed=7, event_frac=0.25, context=sb.context)
opt = torch.optim.AdamW(sb.parameters(), lr=1e-4, weight_decay=1e-4)
sb.train()
for step in range(1, 3001):
    b = sampler.next()
    frames, actions, states, rewards, dones = batch_to_torch(b, "cuda")
    pos = torch.as_tensor(b["pos"], device="cuda").long()
    loss, lg = sb.loss(frames, actions, states, rewards, dones, positions=pos)
    opt.zero_grad(set_to_none=True); loss.backward()
    torch.nn.utils.clip_grad_norm_(sb.parameters(), 1.0); opt.step()
    if step % 500 == 0:
        log(f"step {step}: {lg}")
sb.eval()
after = scoreboard_accuracy(sb, ev)
for k in ("achievement_recall_at_0.5", "achievement_precision_at_0.5", "false_reward_rate_at_0.5", "p_end_mean_on_deaths",
          "death_recall_at_0.5", "false_end_rate_at_0.1", "death_auroc"):
    log(f"{k}: {before[k]:.3f} -> {after[k]:.3f}")
torch.save(sb.state_dict(), "/content/scoreboard_v2.pt"); upload_file("/content/scoreboard_v2.pt", "07b/scoreboard_v2.pt")
upload_json({"before": before, "after": after}, "07b/scoreboard_v2.json")
log.flush()
mark_done("15_scoreboard_v2")
