"""Step 7b job 50 (table C5): round-trip memory metrics for every Step 6 variant and the copy-last-frame baseline,
on the same out-and-back cases (32 per walk length 2/4/8/12): PSNR / SSIM / LPIPS of the returning view (map rows) plus
static-tile accuracy. Writes 07_proof/07b/roundtrip.json."""
import subprocess
import sys

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "lpips", "scikit-image"], check=True)

import numpy as np  # noqa: E402

from dreamcrafter.agents.jobs import Log, mark_done, upload_json  # noqa: E402
from dreamcrafter.evals.cases import out_and_back_cases  # noqa: E402
from dreamcrafter.evals.models import CopyLast  # noqa: E402
from dreamcrafter.evals.roundtrip import roundtrip_metrics  # noqa: E402
from dreamcrafter.evals.suite import score_out_and_back  # noqa: E402
from dreamcrafter.world_model.dream import DreamModel  # noqa: E402
from dreamcrafter.world_model.step4 import load_referee_and_eval, load_weights  # noqa: E402

log = Log("50_roundtrip")
referee, _ = load_referee_and_eval()
case = out_and_back_cases(4, worlds_per=8)
idx, K = case["return_index"], case["context"]
b = np.arange(len(idx))
real = case["real"]["frame"][b, idx]
dist = np.array([m["distance"] for m in case["meta"]])
models = {"copy_last_frame": CopyLast()}
for name, (run, step) in {"dream_v3 (no memory, before Step 6)": ("dream_v3", 10_000),
                          "nomem_v1 (no memory, same training)": ("06_memory/nomem_v1", 10_000),
                          "ctx16_v1 (16-frame context)": ("06_memory/ctx16_v1", 10_000),
                          "mem_v1 (map memory, newest)": ("06_memory/mem_v1", 10_000),
                          "mem_v2 (map memory, keep)": ("06_memory/mem_v2", 5_000)}.items():
    den, sb = load_weights(run, step)
    models[name] = DreamModel(den, sb, steps=3)
out = {}
for name, model in models.items():
    dream = model.rollout(case["real"]["frame"][:, :K], case["actions"], case)
    m = roundtrip_metrics(dream[b, idx - K], real, dist)
    m["static_tile_acc"] = score_out_and_back(model, referee, case, "cuda")["static_tile_acc"]
    out[name] = m
    log(f"{name}: PSNR {m['psnr']:.2f} SSIM {m['ssim']:.3f} LPIPS {m['lpips']:.3f} tiles {m['static_tile_acc']:.3f}")
upload_json(out, "07b/roundtrip.json")
log.flush()
mark_done("50_roundtrip")
