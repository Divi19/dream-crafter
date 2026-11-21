# The visible Colab runner notebook (2026-11-21 onwards). Paste each block into its own cell and
# run them in order; every cell runs in the foreground and prints its progress (no hidden
# background processes, so Colab sees the session as active while a cell runs).

# ---- 1. SETUP: secrets, code from GitHub, packages, GPU check (re-run first after any disconnect)
import os, sys, subprocess, pathlib
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"   # JAX and PyTorch share the GPU
from google.colab import userdata
GITHUB_TOKEN = userdata.get("GITHUB_TOKEN"); os.environ["HF_WRITE_TOKEN"] = userdata.get("HF_WRITE_TOKEN")
REPO, REF = "Divi19/dream-crafter", "step2/recorder"
ROOT = pathlib.Path("/content/dream-crafter")
auth = f"https://x-access-token:{GITHUB_TOKEN}@github.com/{REPO}.git"
def git(*a):
    r = subprocess.run(["git", *a], cwd=ROOT if ROOT.exists() else None, capture_output=True, text=True)
    if r.returncode: raise RuntimeError(r.stderr.replace(GITHUB_TOKEN, "***")[-300:])
    return r.stdout.strip()
if not ROOT.exists():
    git("clone", "-q", auth, str(ROOT))
git("fetch", "-q", auth, f"+refs/heads/{REF}:refs/remotes/origin/{REF}")
git("remote", "set-url", "origin", f"https://github.com/{REPO}.git")   # never keep the token in .git/config
git("checkout", "-q", "--detach", f"origin/{REF}")
COMMIT = git("rev-parse", "HEAD")
if str(ROOT / "src") not in sys.path: sys.path.insert(0, str(ROOT / "src"))
print("code:", REF, COMMIT[:8])
subprocess.run("pip install -q craftax==1.7.0 flax==0.12.12 distrax==0.1.9", shell=True, check=True)
import jax, importlib.metadata as md
print({p: md.version(p) for p in ["jax", "flax", "craftax"]})
print("GPU:", jax.devices()); assert jax.default_backend() == "gpu", "no GPU: Runtime > Change runtime type > L4 or T4"

# ---- 2. TRAIN THE EXPERT: PPO on Craftax-Classic, 1B steps. Resumes from the last checkpoint on Hugging Face.
from dreamcrafter.expert.run import run
expert_result = run("ppo_1B_s0", total_timesteps=int(1e9), seed=0, eval_every_steps=int(1e8))
print("expert done:", expert_result)

# ---- 3. RECORD THE DATASET (v0): 5M steps, every episode replay-verified before upload. Resumable.
git("fetch", "-q", auth, f"+refs/heads/{REF}:refs/remotes/origin/{REF}"); git("checkout", "-q", "--detach", f"origin/{REF}")
COMMIT = git("rev-parse", "HEAD"); print("code:", COMMIT[:8])
from dreamcrafter.data.build import record_dataset
dataset_stats = record_dataset("v0", expert_run="ppo_1B_s0", target_steps=5_000_000, episodes_per_shard=1024,
                               git_commit=COMMIT)

# ---- 4. SAVE + RELEASE: upload a copy of this notebook (with all outputs) to Hugging Face, then ALWAYS release
#         the GPU (the release is in `finally`: a failed save must never leave a GPU attached and billing).
import json, datetime
from google.colab import _message, runtime
from huggingface_hub import HfApi
try:
    stamp = datetime.datetime.now(datetime.UTC).strftime("%Y%m%d-%H%M%S")
    path = f"/content/colab_runner_{stamp}.ipynb"
    nb = (_message.blocking_request("get_ipynb", timeout_sec=60) or {}).get("ipynb")   # None when no browser answers
    if nb is None:
        print("could not read the notebook from the browser (not saved); outputs stay visible in this tab")
    else:
        json.dump(nb, open(path, "w"))
        HfApi(token=os.environ["HF_WRITE_TOKEN"]).upload_file(path_or_fileobj=path, path_in_repo=f"notebook_runs/colab_runner_{stamp}.ipynb",
                                                              repo_id="Divi19/dream-crafter-runs", repo_type="dataset")
        print("saved notebook ->", f"notebook_runs/colab_runner_{stamp}.ipynb")
finally:
    print("releasing the GPU"); runtime.unassign()
