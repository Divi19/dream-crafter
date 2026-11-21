"""Builds a notebook file from Python cell definitions: python scripts/build/<this>.py <output.ipynb>"""
import sys
import nbformat as nbf

M, C = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
nb = nbf.v4.new_notebook()
nb.cells = [
M("""# Step 1: PPO expert on Craftax-Classic

Trains the expert player (PPO, symbolic observations) with our resumable trainer (`dreamcrafter.expert`).
Every ~10 min it saves a full checkpoint + a policy file to the private HF dataset `Divi19/dream-crafter-runs` under `01_expert/<RUN_NAME>/`, and every 50M steps it evaluates on 256 held-out worlds (full 10,000-step episodes) and logs per-achievement success rates.

**If Colab disconnects:** rerun with the same `RUN_NAME`; it resumes from the newest checkpoint on the Hub.

Set `RUN_NAME` / `TOTAL_TIMESTEPS` below (or via the `DC_RUN_NAME` / `DC_TOTAL_TIMESTEPS` env vars from the launcher)."""),
C("""import os
RUN_NAME = os.environ.get("DC_RUN_NAME", "ppo_100M_s0")
TOTAL_TIMESTEPS = int(float(os.environ.get("DC_TOTAL_TIMESTEPS", "1e8")))
SEED = int(os.environ.get("DC_SEED", "0"))
REPO = "Divi19/dream-crafter"
REPO_REF = os.environ.get("DC_REPO_REF", "step1/expert-ppo")
CRAFTAX_VERSION, FLAX_VERSION, DISTRAX_VERSION = "1.7.0", "0.12.12", "0.1.9"
RELEASE_GPU_AT_END = True
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
!nvidia-smi --query-gpu=name,memory.total --format=csv,noheader"""),
C("""# --- Secrets (never printed): from the launcher's env when headless, else Colab Secrets ---
HEADLESS = os.environ.get("DC_HEADLESS") == "1"
if HEADLESS:
    GITHUB_TOKEN, HF_TOKEN = os.environ.get("GITHUB_TOKEN"), os.environ.get("HF_WRITE_TOKEN")
else:
    from google.colab import userdata
    GITHUB_TOKEN, HF_TOKEN = userdata.get("GITHUB_TOKEN"), userdata.get("HF_WRITE_TOKEN")
    os.environ["HF_WRITE_TOKEN"] = HF_TOKEN
print("headless:", HEADLESS, "| secrets loaded:", bool(GITHUB_TOKEN), bool(HF_TOKEN))"""),
C("""# --- Repo at REPO_REF (the launcher has usually cloned it already) ---
import subprocess, pathlib, sys
ROOT = pathlib.Path("/content/dream-crafter")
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
C("""# --- Install (keep Colab's CUDA JAX; pin flax because Colab's preinstalled one is broken with JAX 0.11) ---
!pip install -q craftax=={CRAFTAX_VERSION} flax=={FLAX_VERSION} distrax=={DISTRAX_VERSION}
import jax, importlib.metadata as md
print({p: md.version(p) for p in ["jax", "flax", "optax", "distrax", "craftax"]})
print(jax.devices()); assert jax.default_backend() == "gpu\""""),
C("""# --- Train (resumes automatically from the Hub) ---
from dreamcrafter.expert.run import run
result = run(RUN_NAME, total_timesteps=TOTAL_TIMESTEPS, seed=SEED)
print(result)"""),
C("""# --- Learning curves ---
import json, pandas as pd, matplotlib.pyplot as plt
run_dir = pathlib.Path("/content/runs/01_expert") / RUN_NAME
m = pd.DataFrame([json.loads(l) for l in open(run_dir / "metrics.jsonl")])
fig, ax = plt.subplots(1, 3, figsize=(14, 3.2))
ax[0].plot(m.timesteps / 1e6, m.returned_episode_returns); ax[0].set_title("episode return (train)")
ax[1].plot(m.timesteps / 1e6, m.score); ax[1].set_title("Crafter score % (train episodes)")
ax[2].plot(m.timesteps / 1e6, m.sps); ax[2].set_title("steps / s")
for a in ax: a.set_xlabel("M steps")
plt.tight_layout(); plt.show()"""),
C("""# --- Held-out evaluations (256 worlds, full episodes) ---
evals = sorted((json.loads(p.read_text()) for p in (run_dir / "evals").glob("eval_*.json")), key=lambda e: e["update"])
table = pd.DataFrame({f"{e['timesteps']/1e6:.0f}M": e["success_rates"] for e in evals}).round(1)
table.loc["SCORE"] = [round(e["score"], 2) for e in evals]
table"""),
C("""# --- Release the GPU (headless runs: the launcher releases it) ---
if RELEASE_GPU_AT_END and not HEADLESS:
    from google.colab import runtime
    runtime.unassign()"""),
]
nb.metadata = {"accelerator": "GPU", "colab": {"provenance": []}, "kernelspec": {"name": "python3", "display_name": "Python 3"}}
nbf.write(nb, sys.argv[1])
