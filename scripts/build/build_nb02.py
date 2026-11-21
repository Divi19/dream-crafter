"""Builds a notebook file from Python cell definitions: python scripts/build/<this>.py <output.ipynb>"""
import sys
import nbformat as nbf

M, C = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
nb = nbf.v4.new_notebook()
nb.cells = [
M("""# Step 2: record the gameplay dataset

Records Craftax-Classic episodes with a mix of policies (noisy PPO expert, random, human-like), rare-event scenarios and dream-control events, then **replays every episode and checks it reproduces exactly** (rolling fingerprint of the player state at every step + end-of-episode values).

Stored per episode: world key, episode key, scenario, policy settings, actions, and a few summaries. Frames are regenerated from these on the GPU (see `dreamcrafter.data.replay`). Output: private HF dataset `Divi19/dream-crafter-data`, folder `<DATASET_VERSION>/`."""),
C("""import os
DATASET_VERSION = os.environ.get("DC_DATASET_VERSION", "v0")
TARGET_STEPS = int(float(os.environ.get("DC_TARGET_STEPS", "5e6")))
EPISODES_PER_SHARD = int(os.environ.get("DC_EPISODES_PER_SHARD", "1024"))
MAX_STEPS = int(os.environ.get("DC_MAX_STEPS", "10000"))   # Craftax-Classic's own episode limit
EXPERT_RUN = os.environ.get("DC_EXPERT_RUN", "ppo_1B_s0")
REPO = "Divi19/dream-crafter"
REPO_REF = os.environ.get("DC_REPO_REF", "step2/recorder")
HF_RUNS, HF_DATA = "Divi19/dream-crafter-runs", "Divi19/dream-crafter-data"
CRAFTAX_VERSION, FLAX_VERSION, DISTRAX_VERSION = "1.7.0", "0.12.12", "0.1.9"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
!nvidia-smi --query-gpu=name,memory.total --format=csv,noheader"""),
C("""HEADLESS = os.environ.get("DC_HEADLESS") == "1"
if HEADLESS:
    GITHUB_TOKEN, HF_TOKEN = os.environ.get("GITHUB_TOKEN"), os.environ.get("HF_WRITE_TOKEN")
else:
    from google.colab import userdata
    GITHUB_TOKEN, HF_TOKEN = userdata.get("GITHUB_TOKEN"), userdata.get("HF_WRITE_TOKEN")
print("headless:", HEADLESS, "| secrets loaded:", bool(GITHUB_TOKEN), bool(HF_TOKEN))"""),
C("""import subprocess, pathlib, sys
ROOT = pathlib.Path(os.environ.get("DC_ROOT", "/content/dream-crafter"))
def git(*a):
    r = subprocess.run(["git", *a], cwd=ROOT if ROOT.exists() else None, capture_output=True, text=True)
    if r.returncode: raise RuntimeError(r.stderr.replace(GITHUB_TOKEN or "-", "***")[-300:])
    return r.stdout.strip()
auth = f"https://x-access-token:{GITHUB_TOKEN}@github.com/{REPO}.git"
if not ROOT.exists():
    git("clone", "-q", auth, str(ROOT))
elif not HEADLESS:
    git("fetch", "-q", auth, f"+refs/heads/{REPO_REF}:refs/remotes/origin/{REPO_REF}")
    git("checkout", "-q", "--detach", f"origin/{REPO_REF}")
git("remote", "set-url", "origin", f"https://github.com/{REPO}.git")
COMMIT = git("rev-parse", "HEAD")
sys.path.insert(0, str(ROOT / "src"))
print("commit:", COMMIT)"""),
C("""!pip install -q craftax=={CRAFTAX_VERSION} flax=={FLAX_VERSION} distrax=={DISTRAX_VERSION}
import jax, jax.numpy as jnp, numpy as np, json, time, importlib.metadata as md
VERSIONS = {p: md.version(p) for p in ["jax", "flax", "craftax", "numpy"]}
print(VERSIONS, jax.devices()); assert jax.default_backend() == "gpu\""""),
C("""# --- Record, verify every episode by replay, upload, statistics, samples, dataset card (resumable) ---
from dreamcrafter.data.build import record_dataset
stats = record_dataset(DATASET_VERSION, expert_run=EXPERT_RUN, target_steps=TARGET_STEPS,
                       episodes_per_shard=EPISODES_PER_SHARD, max_steps=MAX_STEPS, git_commit=COMMIT, token=HF_TOKEN)"""),
]
nb.metadata = {"accelerator": "GPU", "colab": {"provenance": []}, "kernelspec": {"name": "python3", "display_name": "Python 3"}}
nbf.write(nb, sys.argv[1])
