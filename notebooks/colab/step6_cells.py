"""Colab cells for Step 6 (memory). Each runs after the setup cell (cell 1 of step4_cells.py with REF = "step6/memory").
Run in a notebook that has access to the GITHUB_TOKEN and HF_WRITE_TOKEN secrets. Every cell releases the GPU itself."""


# ---- 17. STEP 6 mem_v1: map-memory fine-tune of dream_v3 (10k steps, 8 dream steps per clip, 32 prefix frames feed
#          the memory, 25% event clips, lr 5e-5). Cache rebuilt with positions. Final eval at the end. 7 h ceiling.
#          ALWAYS releases the GPU.
import threading, json, time
from google.colab import runtime
for name in [m for m in sys.modules if m.startswith("dreamcrafter")]:
    del sys.modules[name]
gpu = torch.cuda.get_device_name(0); amp = "bf16" if ("L4" in gpu or "A100" in gpu) else "fp16"
print("GPU", gpu, "amp", amp, flush=True)
ceiling = threading.Timer(7 * 3600, lambda: (print("7 h ceiling reached: releasing the GPU", flush=True), runtime.unassign()))
ceiling.daemon = True; ceiling.start()
try:
    from dreamcrafter.world_model.step4 import prepare_cache, load_referee_and_eval, train, final_eval
    from dreamcrafter.world_model.model import DreamConfig
    cache = prepare_cache(out=pathlib.Path("/content/cache/v0pos"))
    referee, shards_eval = load_referee_and_eval()
    den, sb = train("mem_v1", 10_000, cache, referee, shards_eval, ar_steps=8, init_from=("dream_v3", 10_000),
                    event_frac=0.25, lr=5e-5, warmup=200, amp=amp, prefix=32, area="06_memory",
                    dcfg=DreamConfig(residual=True, sigma_offset_noise=0.0, memory=True))
    final_eval("06_memory/mem_v1", den, sb, referee, shards_eval, weights_step=10_000)
    print("DONE mem_v1", flush=True)
except Exception as e:
    import traceback; traceback.print_exc()
finally:
    ceiling.cancel(); print("releasing the GPU", flush=True); runtime.unassign()


# ---- 18. STEP 6 baseline nomem_v1: the SAME fine-tune of dream_v3 without memory (10k steps, 8 dream steps per clip,
#          25% event clips, lr 5e-5), so mem_v1 is compared at equal training. Cache rebuilt with positions. Final eval at the end. 7 h ceiling.
#          ALWAYS releases the GPU.
import threading, json, time
from google.colab import runtime
for name in [m for m in sys.modules if m.startswith("dreamcrafter")]:
    del sys.modules[name]
gpu = torch.cuda.get_device_name(0); amp = "bf16" if ("L4" in gpu or "A100" in gpu) else "fp16"
print("GPU", gpu, "amp", amp, flush=True)
ceiling = threading.Timer(7 * 3600, lambda: (print("7 h ceiling reached: releasing the GPU", flush=True), runtime.unassign()))
ceiling.daemon = True; ceiling.start()
try:
    from dreamcrafter.world_model.step4 import prepare_cache, load_referee_and_eval, train, final_eval
    from dreamcrafter.world_model.model import DreamConfig
    cache = prepare_cache(out=pathlib.Path("/content/cache/v0pos"))
    referee, shards_eval = load_referee_and_eval()
    den, sb = train("nomem_v1", 10_000, cache, referee, shards_eval, ar_steps=8, init_from=("dream_v3", 10_000),
                    event_frac=0.25, lr=5e-5, warmup=200, amp=amp, prefix=0, area="06_memory",
                    dcfg=DreamConfig(residual=True, sigma_offset_noise=0.0))
    final_eval("06_memory/nomem_v1", den, sb, referee, shards_eval, weights_step=10_000)
    print("DONE nomem_v1", flush=True)
except Exception as e:
    import traceback; traceback.print_exc()
finally:
    ceiling.cancel(); print("releasing the GPU", flush=True); runtime.unassign()


# ---- 19. STEP 6 baseline ctx16_v1: the same fine-tune of dream_v3 with a 16-frame context instead of a map memory
#          (the latest 4 actions condition it, as in v3; older frames start with zero weight). Cache rebuilt with positions. Final eval at the end. 7 h ceiling.
#          ALWAYS releases the GPU.
import threading, json, time
from google.colab import runtime
for name in [m for m in sys.modules if m.startswith("dreamcrafter")]:
    del sys.modules[name]
gpu = torch.cuda.get_device_name(0); amp = "bf16" if ("L4" in gpu or "A100" in gpu) else "fp16"
print("GPU", gpu, "amp", amp, flush=True)
ceiling = threading.Timer(7 * 3600, lambda: (print("7 h ceiling reached: releasing the GPU", flush=True), runtime.unassign()))
ceiling.daemon = True; ceiling.start()
try:
    from dreamcrafter.world_model.step4 import prepare_cache, load_referee_and_eval, train, final_eval
    from dreamcrafter.world_model.model import DreamConfig
    cache = prepare_cache(out=pathlib.Path("/content/cache/v0pos"))
    referee, shards_eval = load_referee_and_eval()
    den, sb = train("ctx16_v1", 10_000, cache, referee, shards_eval, ar_steps=8, init_from=("dream_v3", 10_000),
                    event_frac=0.25, lr=5e-5, warmup=200, amp=amp, prefix=0, area="06_memory",
                    dcfg=DreamConfig(residual=True, sigma_offset_noise=0.0, context=16, act_context=4))
    final_eval("06_memory/ctx16_v1", den, sb, referee, shards_eval, weights_step=10_000)
    print("DONE ctx16_v1", flush=True)
except Exception as e:
    import traceback; traceback.print_exc()
finally:
    ceiling.cancel(); print("releasing the GPU", flush=True); runtime.unassign()


# ---- 22. STEP 6 chain: nomem_v1 -> ctx16_v1 -> mem_v2 back to back on ONE runtime (GPUs were scarce on 2026-11-24).
#          Each run saves to HF as it goes and resumes from its HF checkpoint; a run with final_eval.json is skipped.
#          One failing run does not stop the next. 17 h ceiling. Releases the GPU only at the very end.
import threading, json, time, gc
from google.colab import runtime
from huggingface_hub import file_exists
for name in [m for m in sys.modules if m.startswith("dreamcrafter")]:
    del sys.modules[name]
gpu = torch.cuda.get_device_name(0); amp = "bf16" if ("L4" in gpu or "A100" in gpu) else "fp16"
print("GPU", gpu, "amp", amp, flush=True)
ceiling = threading.Timer(17 * 3600, lambda: (print("17 h ceiling reached: releasing the GPU", flush=True), runtime.unassign()))
ceiling.daemon = True; ceiling.start()
try:
    from dreamcrafter.world_model.step4 import prepare_cache, load_referee_and_eval, train, final_eval
    from dreamcrafter.world_model.model import DreamConfig
    cache = prepare_cache(out=pathlib.Path("/content/cache/v0pos"))
    referee, shards_eval = load_referee_and_eval()
    RUNS = [
        ("nomem_v1", 10_000, ("dream_v3", 10_000), 0, DreamConfig(residual=True, sigma_offset_noise=0.0)),
        ("ctx16_v1", 10_000, ("dream_v3", 10_000), 0, DreamConfig(residual=True, sigma_offset_noise=0.0, context=16, act_context=4)),
        ("mem_v2", 5_000, ("06_memory/mem_v1", 10_000), 32,
         DreamConfig(residual=True, sigma_offset_noise=0.0, memory=True, mem_mode="keep")),
    ]
    for run, steps, init, prefix, dcfg in RUNS:
        if file_exists("Divi19/dream-crafter-runs", f"06_memory/{run}/final_eval.json", repo_type="dataset",
                       token=os.environ["HF_WRITE_TOKEN"]):
            print("SKIP", run, "(already done)", flush=True); continue
        try:
            print("START", run, time.strftime("%H:%M:%S"), flush=True)
            den, sb = train(run, steps, cache, referee, shards_eval, ar_steps=8, init_from=init,
                            event_frac=0.25, lr=5e-5, warmup=200, amp=amp, prefix=prefix, area="06_memory", dcfg=dcfg)
            final_eval(f"06_memory/{run}", den, sb, referee, shards_eval, weights_step=steps)
            print("DONE", run, time.strftime("%H:%M:%S"), flush=True)
        except Exception:
            import traceback; traceback.print_exc(); print("FAILED", run, "- moving on", flush=True)
        finally:
            den = sb = None; gc.collect(); torch.cuda.empty_cache()
    print("DONE chain", flush=True)
except Exception as e:
    import traceback; traceback.print_exc()
finally:
    ceiling.cancel(); print("releasing the GPU", flush=True); runtime.unassign()


# 23. UPDATE THE PRIVATE HF SPACE TO mem_v2 (CPU runtime, no GPU units, ~10 min): code from step6/memory, mem_v2 weights
#     -> ONNX (parity check incl. the memory channels and move output), 3 replay recordings (now with map positions),
#     then upload to the PRIVATE static Space. Making it public is the user's call.
import os, sys, subprocess, pathlib
from google.colab import userdata
GITHUB_TOKEN = userdata.get("GITHUB_TOKEN"); os.environ["HF_WRITE_TOKEN"] = HF = userdata.get("HF_WRITE_TOKEN")
REPO, REF = "Divi19/dream-crafter", "step6/memory"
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
w = hf_hub_download("Divi19/dream-crafter-runs", "06_memory/mem_v2/weights_5000.pt", repo_type="dataset", token=HF)
shard = hf_hub_download("Divi19/dream-crafter-data", "eval-v0/shards/shard_00000.npz", repo_type="dataset", token=HF)
run([sys.executable, "scripts/export_dream_onnx.py", "--weights", w], cwd=ROOT, env=env)
run([sys.executable, "scripts/make_replay_assets.py", "--shard", shard], cwd=ROOT, env=env)
run([sys.executable, "scripts/build_space.py", "--out", "/content/space"], cwd=ROOT, env=env)
import json; print(json.loads(pathlib.Path("/content/space/model/model.json").read_text()), flush=True)
api = HfApi(token=HF)
SPACE = api.whoami()["name"] + "/dream-crafter"
api.create_repo(SPACE, repo_type="space", space_sdk="static", private=True, exist_ok=True)
assert api.space_info(SPACE).private, "Space is not private: stopping before upload"
api.upload_folder(repo_id=SPACE, repo_type="space", folder_path="/content/space", commit_message="Dream Crafter: mem_v2 (map memory), replay mode, dream controls")
print("SPACE", SPACE, "private:", api.space_info(SPACE).private, flush=True)
