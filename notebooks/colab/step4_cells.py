# Step 4 cells for the visible Colab runner (cell 1 SETUP with REF = "step4/dream", plus the DIAMOND clone).

# ---- 1. SETUP additions. Memory: set these BEFORE jax is imported, or JAX keeps the ~16 GB it used
#         to build the frame cache and the dream training runs out of GPU memory (seen on an L4):
os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
#         DIAMOND at the pinned commit (its network blocks are reused):
DIAMOND = pathlib.Path("/content/third_party/diamond")
if not DIAMOND.exists():
    subprocess.run(["git", "clone", "-q", "https://github.com/eloialonso/diamond", str(DIAMOND)], check=True)
subprocess.run(["git", "checkout", "-q", "5bcd1599755b4f2fae8e5e079e02f0728e174965"], cwd=DIAMOND, check=True)
os.environ["DIAMOND_SRC"] = str(DIAMOND / "src")

# ---- 2. FRAME CACHE: re-render 1.5M frames of dataset v0 to this machine's disk (once per session)
from dreamcrafter.world_model.step4 import prepare_cache, load_referee_and_eval
cache = prepare_cache(max_frames=1_500_000)
referee, shards_eval = load_referee_and_eval()

# ---- 3. SHORT CHECK RUN: 1,500 steps, one evaluation (speed + everything wired up)
from dreamcrafter.world_model.step4 import train
den, sb = train("dream_check", steps=1500, cache=cache, referee=referee, shards_eval=shards_eval, eval_every=1500)

# ---- 4. MAIN RUN: resumes from the Hub if interrupted (rerun cells 1-2, then this one)
den, sb = train("dream_v0", steps=40_000, cache=cache, referee=referee, shards_eval=shards_eval, eval_every=5000)

# ---- 5. FINAL EVALUATION: full suite with 1000-step dreams + side-by-side clips
from dreamcrafter.world_model.step4 import final_eval
final = final_eval("dream_v0", den, sb, referee, shards_eval)

# ---- 2b. PRECISION TEST (2026-11-21): fp32 vs bf16, 1,500 steps each on a 300k-frame cache.
#          Result: both ~27-28 one-step error (copying the last frame: 4.1), so precision was not the problem.

# ---- 2c. CHECK RUN OF THE FIX (2026-11-22): residual dream (diffuses the change from the last frame),
#          no offset noise, 10k steps, bf16, L4. Stop rule: error < 20 at step 5,000. Result: 3.9 at 10k steps.
from dreamcrafter.world_model.model import DreamConfig
from dreamcrafter.world_model.train import TrainConfig, train_dream
dcfg = DreamConfig(residual=True, sigma_offset_noise=0.0)
den, sb = train_dream(TrainConfig(run="check_residual", steps=10_000, amp="bf16", eval_every=1000, log_every=500, ckpt_every_s=1e9),
                      small, "/content/runs/check_residual", dcfg=dcfg, eval_fn=ev)   # ev: one-step error + stop rule
# Release cells must call runtime.unassign() in a `finally:` block (see runner_cells.py cell 4).

# ---- 7. GPU SPEED TEST (~0.8 units, ~25 min on L4; run after dream_v1, before the Step 6 runs).
#          dream_v1 used only 9.7 / 22.5 GB of GPU memory at batch 32. Measures clips/s, GPU utilization and memory for
#          batch 32/64/128, torch.compile and channels_last, the data loader alone, and bulk dream frames/s.
#          Speed only: a faster setting still needs a short quality check before a long run uses it. ALWAYS releases the GPU.
import json, datetime, torch
from google.colab import runtime
from huggingface_hub import HfApi
try:
    from dreamcrafter.world_model.step4 import prepare_cache
    from dreamcrafter.world_model.speedtest import run_speed_test
    small = prepare_cache(max_frames=300_000, out=pathlib.Path("/content/cache/small"))
    speed = run_speed_test(small)
finally:
    try:
        stamp = datetime.datetime.now(datetime.UTC).strftime("%Y%m%d-%H%M%S")
        p = f"/content/speed_test_{stamp}.json"; json.dump(speed if "speed" in dir() else {}, open(p, "w"), default=str)
        HfApi(token=os.environ["HF_WRITE_TOKEN"]).upload_file(path_or_fileobj=p, path_in_repo=f"04_dream/speed_test_{stamp}.json",
                                                            repo_id="Divi19/dream-crafter-runs", repo_type="dataset")
    finally:
        print("releasing the GPU", flush=True); runtime.unassign()

# ---- 8. RE-CHECK dream_v1 (2026-11-23, ~0.5-0.8 units, ~20 min on L4): the stop rule fired at 40k on 16 episodes
#          (0.561 -> 0.542 -> 0.511). Re-test the saved weights nearest 10k/20k/30k/40k on 64 episodes with
#          standard errors. No frame cache needed. ALWAYS releases the GPU.
from google.colab import runtime
try:
    from dreamcrafter.world_model.step4 import load_referee_and_eval, recheck_checkpoints
    referee, shards_eval = load_referee_and_eval()
    recheck = recheck_checkpoints("dream_v1", referee, shards_eval)
finally:
    print("releasing the GPU", flush=True); runtime.unassign()

# ---- 9. FINAL EVALUATION of dream_v1 at the 29,356 weights (best in the re-check; ~0.5 units, ~15-20 min on L4).
#          1000-step dreams cold + warm, out-and-back, actions, side-by-side clips -> 04_dream/dream_v1/final_eval.json.
from google.colab import runtime
try:
    from dreamcrafter.world_model.step4 import load_referee_and_eval, load_weights, final_eval
    referee, shards_eval = load_referee_and_eval()
    den, sb = load_weights("dream_v1", 29_356)
    final = final_eval("dream_v1", den, sb, referee, shards_eval, weights_step=29_356)
finally:
    print("releasing the GPU", flush=True); runtime.unassign()

# ---- 10. SKILL CHECK at the 29,356 weights (~0.5 units, ~15 min on L4): chop, place table, wooden pickaxe, walk,
#          nightfall, found in real evaluation episodes and dreamed from just before they happen.
from google.colab import runtime
try:
    from dreamcrafter.world_model.step4 import load_referee_and_eval, skill_check
    referee, shards_eval = load_referee_and_eval()
    skills = skill_check("dream_v1", 29_356, referee, shards_eval)
finally:
    print("releasing the GPU", flush=True); runtime.unassign()

# ---- 11. SKILL DIAGNOSIS at the 29,356 weights (~0.2 units, <10 min on L4): one step from real frames on the
#          skill-check cases; scoreboard numbers vs drawn pixels vs the action's effect.
from google.colab import runtime
try:
    from dreamcrafter.world_model.step4 import load_referee_and_eval, diagnose_skills
    referee, shards_eval = load_referee_and_eval()
    diag = diagnose_skills("dream_v1", 29_356, referee, shards_eval)
finally:
    print("releasing the GPU", flush=True); runtime.unassign()

# ---- 12. FINE-TUNE dream_v2 (~3.3 units, ~1.7 h on L4): from dream_v1's 29,356 weights, 10k steps, 25% of each batch
#          from event clips (inventory changes; action types drawn evenly so place-table / make-pickaxe are boosted),
#          lr 5e-5. Then the same checks as dream_v1: final evaluation, skill check, skill diagnosis.
den, sb = train("dream_v2", steps=10_000, cache=cache, referee=referee, shards_eval=shards_eval, eval_every=5000,
                init_from=("dream_v1", 29_356), event_frac=0.25, lr=5e-5, warmup=200)
final = final_eval("dream_v2", den, sb, referee, shards_eval, weights_step=10_000)
skills = skill_check("dream_v2", 10_000, referee, shards_eval)
diag = diagnose_skills("dream_v2", 10_000, referee, shards_eval)

# ---- 13. FINE-TUNE dream_v3 (~5.3 units, ~2.75 h on L4): from dream_v2's 10,000 weights, 10k steps with 8 autoregressive
#          steps per clip (was 4: the model practises longer on its own predictions, against drift), 25% event clips,
#          lr 5e-5. Then final evaluation, skill check, skill diagnosis. Hard ceiling 4 h.
den, sb = train("dream_v3", steps=10_000, cache=cache, referee=referee, shards_eval=shards_eval, eval_every=5000, ar_steps=8,
                init_from=("dream_v2", 10_000), event_frac=0.25, lr=5e-5, warmup=200)
final = final_eval("dream_v3", den, sb, referee, shards_eval, weights_step=10_000)
skills = skill_check("dream_v3", 10_000, referee, shards_eval)
diag = diagnose_skills("dream_v3", 10_000, referee, shards_eval)

# ---- 14. T4 CHECK for dream_v3 (~0.3 units, ~15 min on T4; no L4/A100 available for days). From dream_v2's weights with
#          dream_v3's settings (8 autoregressive steps, 25% event clips, lr 5e-5): 300 steps in fp16 (T4 has no bf16),
#          60 in fp32 for speed only. Checks speed, NaN/inf, loss and one-step error before/after; times a 300k-frame cache
#          build to extrapolate the 1.5M one. Nothing goes to HF. ALWAYS releases the GPU.
import json, time, math, shutil, torch, numpy as np
from google.colab import runtime
res = {"gpu": torch.cuda.get_device_name(0)}
try:
    for name in [m for m in sys.modules if m.startswith("dreamcrafter")]:
        del sys.modules[name]
    from huggingface_hub import hf_hub_download
    from dreamcrafter.world_model.step4 import prepare_cache, one_step_mae, load_weights, HF_RUNS
    from dreamcrafter.world_model.train import TrainConfig, train_dream
    from dreamcrafter.world_model.model import DreamConfig
    from dreamcrafter.evals.step3 import load_shards
    from dreamcrafter.evals.cases import episode_cases
    res["torch_says_bf16_supported"] = torch.cuda.is_bf16_supported()
    t0 = time.time(); small = prepare_cache(max_frames=300_000, out=pathlib.Path("/content/cache/small"))
    res["cache_300k_min"] = (time.time() - t0) / 60
    case = episode_cases(load_shards("eval-v0")[0], 4, horizon=2, n=64, seed=3)
    den0, _ = load_weights("dream_v2", 10_000); res["one_step_before"] = one_step_mae(den0, case); del den0
    print(json.dumps(res), flush=True)
    w = hf_hub_download(HF_RUNS, "04_dream/dream_v2/weights_10000.pt", repo_type="dataset", token=os.environ["HF_WRITE_TOKEN"])
    for amp, steps in [("fp16", 300), ("off", 60)]:
        rd = pathlib.Path(f"/content/runs/t4check_{amp}"); shutil.rmtree(rd, ignore_errors=True)
        after = {}
        def ev(den, sb, step, after=after):
            after["mae"] = one_step_mae(den, case); return {"one_step_mae": after["mae"]}
        torch.cuda.reset_peak_memory_stats()
        tc = TrainConfig(run=f"t4check_{amp}", steps=steps, batch=32, ar_steps=8, lr=5e-5, warmup=50, amp=amp, log_every=20,
                         ckpt_every_s=1e9, eval_every=steps, event_frac=0.25, init_weights=w)
        train_dream(tc, small, rd, dcfg=DreamConfig(residual=True, sigma_offset_noise=0.0), eval_fn=ev if amp == "fp16" else None)
        recs = [json.loads(l) for l in open(rd / "metrics.jsonl")]
        res[amp] = {"steps": steps, "steps_per_s": float(np.median([r["steps_per_s"] for r in recs[1:]])),
                    "loss_first": recs[0]["loss_denoise"], "loss_last": recs[-1]["loss_denoise"],
                    "loss_max": max(r["loss_denoise"] for r in recs),
                    "nonfinite_logs": sum(not math.isfinite(r["loss_denoise"]) for r in recs),
                    "one_step_after": after.get("mae"), "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9}
        print(amp, json.dumps(res[amp]), flush=True)
    sps = res["fp16"]["steps_per_s"]
    res["estimate_full_run_h"] = 10_000 / sps / 3600 + res["cache_300k_min"] * 5 / 60 + 0.4   # + 1.5M cache + checks
    print("RESULT", json.dumps(res), flush=True)
except Exception as e:
    import traceback; traceback.print_exc()
finally:
    print("releasing the GPU", flush=True); runtime.unassign()

# ---- 13b. dream_v3 ON A T4 (~5 h, ~6-7 units): as cell 13 but fp16 (T4 has no bf16; torch.cuda.is_bf16_supported() wrongly
#           says True, so amp must be set explicitly) and a 7 h ceiling. T4 check: fp16 stable, 0.73 steps/s, 2.7 GB peak.
den, sb = train("dream_v3", steps=10_000, cache=cache, referee=referee, shards_eval=shards_eval, eval_every=5000, ar_steps=8,
                init_from=("dream_v2", 10_000), event_frac=0.25, lr=5e-5, warmup=200, amp="fp16")


# ---- 15. dream_v3 SKILL CHECK + DIAGNOSIS in a fresh kernel (~0.5 units, ~25 min on a T4). Cell 13b's kernel died here
#          (T4 machines have 12.7 GB RAM): these only need the eval shards and the saved weights, not the 18 GB training cache.
#          Same cases as v1/v2 (96 episodes, 48 per event). Hard ceiling 1.5 h. ALWAYS releases the GPU.
import json, time, threading, resource, torch
from google.colab import runtime
for name in [m for m in sys.modules if m.startswith("dreamcrafter")]:
    del sys.modules[name]
ceiling = threading.Timer(1.5 * 3600, lambda: (print("1.5 h ceiling reached: releasing the GPU", flush=True), runtime.unassign()))
ceiling.daemon = True; ceiling.start()
rss = lambda: f"RAM peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB"
try:
    from dreamcrafter.world_model.step4 import load_referee_and_eval, skill_check, diagnose_skills
    referee, shards_eval = load_referee_and_eval(); print(rss(), flush=True)
    skills = skill_check("dream_v3", 10_000, referee, shards_eval); print(rss(), flush=True)
    diag = diagnose_skills("dream_v3", 10_000, referee, shards_eval); print(rss(), flush=True)
    print("SKILLS", json.dumps(skills.get("pass", {}), default=float), flush=True)
except Exception as e:
    import traceback; traceback.print_exc()
finally:
    ceiling.cancel(); print("releasing the GPU", flush=True); runtime.unassign()


# ---- 16. BUILD THE PRIVATE HF SPACE (CPU runtime, no GPU units, ~10 min): code from step5/launch, dream_v3 weights -> ONNX
#     (parity check), 3 replay recordings from eval-v0, then upload to a PRIVATE static Space. Making it public is the user's call.
import os, sys, subprocess, pathlib
from google.colab import userdata
GITHUB_TOKEN = userdata.get("GITHUB_TOKEN"); os.environ["HF_WRITE_TOKEN"] = HF = userdata.get("HF_WRITE_TOKEN")
REPO, REF = "Divi19/dream-crafter", "step5/launch"
ROOT = pathlib.Path("/content/dream-crafter")
def run(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    out = (r.stdout + r.stderr).replace(GITHUB_TOKEN, "***").replace(HF, "***")
    print(out[-1500:], flush=True)
    if r.returncode: raise RuntimeError(f"failed: {cmd[:3]}")
if not ROOT.exists():
    run(["git", "clone", "-q", f"https://x-access-token:{GITHUB_TOKEN}@github.com/{REPO}.git", str(ROOT)])
run(["git", "fetch", "-q", f"https://x-access-token:{GITHUB_TOKEN}@github.com/{REPO}.git", f"+refs/heads/{REF}:refs/remotes/origin/{REF}"], cwd=ROOT)
run(["git", "remote", "set-url", "origin", f"https://github.com/{REPO}.git"], cwd=ROOT)
run(["git", "checkout", "-q", "--detach", f"origin/{REF}"], cwd=ROOT)
run(["git", "log", "--oneline", "-1"], cwd=ROOT)
DIAMOND = pathlib.Path("/content/third_party/diamond")
if not DIAMOND.exists():
    run(["git", "clone", "-q", "https://github.com/eloialonso/diamond", str(DIAMOND)])
run(["git", "checkout", "-q", "5bcd1599755b4f2fae8e5e079e02f0728e174965"], cwd=DIAMOND)
run(["pip", "install", "-q", "craftax==1.7.0", "flax==0.12.12", "distrax==0.1.9", "imageio", "onnx==1.23.2", "onnxruntime==1.32.0", "onnxscript"])
env = {**os.environ, "DIAMOND_SRC": str(DIAMOND / "src"), "PYTHONPATH": str(ROOT / "src")}
from huggingface_hub import hf_hub_download, HfApi
w = hf_hub_download("Divi19/dream-crafter-runs", "04_dream/dream_v3/weights_10000.pt", repo_type="dataset", token=HF)
shard = hf_hub_download("Divi19/dream-crafter-data", "eval-v0/shards/shard_00000.npz", repo_type="dataset", token=HF)
run([sys.executable, "scripts/export_dream_onnx.py", "--weights", w], cwd=ROOT, env=env)
run([sys.executable, "scripts/make_replay_assets.py", "--shard", shard], cwd=ROOT, env=env)
run([sys.executable, "scripts/build_space.py", "--out", "/content/space"], cwd=ROOT, env=env)
api = HfApi(token=HF)
SPACE = api.whoami()["name"] + "/dream-crafter"
api.create_repo(SPACE, repo_type="space", space_sdk="static", private=True, exist_ok=True)
assert api.space_info(SPACE).private, "Space is not private: stopping before upload"
api.upload_folder(repo_id=SPACE, repo_type="space", folder_path="/content/space", commit_message="Dream Crafter v0: dream_v3, replay mode, dream controls")
print("SPACE", SPACE, "private:", api.space_info(SPACE).private, flush=True)
