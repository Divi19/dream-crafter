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
C("""# --- Expert policy: newest policy file of the expert run on the Hub ---
from huggingface_hub import HfApi, hf_hub_download
api = HfApi(token=HF_TOKEN)
pols = sorted((f for f in api.list_repo_files(HF_RUNS, repo_type="dataset")
               if f.startswith(f"01_expert/{EXPERT_RUN}/policy/") and f.endswith(".msgpack")),
              key=lambda f: int(f.rsplit("_", 1)[1].split(".")[0]))
POLICY = pols[-1]
local = {}
for f in [POLICY, POLICY.replace(".msgpack", ".json")]:
    local[f] = hf_hub_download(HF_RUNS, f, repo_type="dataset", token=HF_TOKEN)
pol_dir = pathlib.Path("/content/policy"); pol_dir.mkdir(exist_ok=True)
for f, p in local.items():
    (pol_dir / pathlib.Path(f).name).write_bytes(pathlib.Path(p).read_bytes())
from dreamcrafter.env.policies import load_expert
expert_apply, expert_params = load_expert(pol_dir / pathlib.Path(POLICY).name)
print("expert policy:", POLICY, json.loads((pol_dir / pathlib.Path(POLICY).name).with_suffix(".json").read_text())["timesteps"])"""),
C("""# --- Record, verify every episode, save + upload shards ---
from dreamcrafter.data.dataset import Mix, make_specs, to_shard, save_shard, mix_dict
from dreamcrafter.data.record import make_recorder, make_batch_verifier
MIX = Mix()
api.create_repo(HF_DATA, repo_type="dataset", private=True, exist_ok=True)
out_dir = pathlib.Path("/content/data") / DATASET_VERSION / "shards"; out_dir.mkdir(parents=True, exist_ok=True)
record = make_recorder(MAX_STEPS, expert_apply)
verify = make_batch_verifier(MAX_STEPS)
meta_common = dict(dataset_version=DATASET_VERSION, git_commit=COMMIT, expert_policy=POLICY, versions=VERSIONS,
                   device=str(jax.devices()[0]), max_steps=MAX_STEPS, mix=mix_dict(MIX))
existing = {f for f in api.list_repo_files(HF_DATA, repo_type="dataset") if f.startswith(f"{DATASET_VERSION}/shards/")}
total, shard, failures, t_start = 0, 0, 0, time.time()
while total < TARGET_STEPS:
    name = f"shard_{shard:05d}.npz"
    if f"{DATASET_VERSION}/shards/{name}" in existing:   # resume: skip shards already uploaded
        total += int(np.load(hf_hub_download(HF_DATA, f"{DATASET_VERSION}/shards/{name}", repo_type="dataset", token=HF_TOKEN))["length"].sum())
        shard += 1; continue
    t0 = time.time()
    spec = make_specs(EPISODES_PER_SHARD, shard, MIX)
    out = record(spec, expert_params); jax.block_until_ready(out)
    t1 = time.time()
    ok = np.asarray(verify(spec.world_keys, spec.episode_keys, spec.scenario, out["actions"], out["length"], out["terminated"],
                           out["return_"], out["achievements"], out["final_position"], out["fingerprint"]))
    failures += int((~ok).sum())
    assert ok.all(), f"shard {shard}: {int((~ok).sum())} episodes failed replay verification"
    sh = to_shard(spec, out)
    p = save_shard(out_dir / name, sh, dict(meta_common, shard=shard, episodes=EPISODES_PER_SHARD, steps=int(sh["length"].sum()),
                                           replay_verified=int(ok.sum())))
    for f in [p, p.with_suffix(".json")]:
        api.upload_file(path_or_fileobj=str(f), path_in_repo=f"{DATASET_VERSION}/shards/{f.name}", repo_id=HF_DATA, repo_type="dataset")
    total += int(sh["length"].sum())
    print(f"shard {shard}: {int(sh['length'].sum()):,} steps (total {total:,}) | record {t1-t0:.0f}s verify {time.time()-t1:.0f}s | "
          f"verified {int(ok.sum())}/{ok.size}", flush=True)
    shard += 1
print(f"done: {total:,} steps in {shard} shards, {failures} verification failures, {(time.time()-t_start)/60:.1f} min")"""),
C("""# --- Statistics ---
import pandas as pd
from dreamcrafter.data.dataset import load_shard
from dreamcrafter.env.policies import POLICY_NAMES
from dreamcrafter.env.scenarios import SCENARIOS
from dreamcrafter.expert.evaluate import achievement_names
shards = [load_shard(hf_hub_download(HF_DATA, f"{DATASET_VERSION}/shards/shard_{i:05d}.npz", repo_type="dataset", token=HF_TOKEN))
          for i in range(shard)]
cat = lambda k: np.concatenate([s[k] for s in shards])
ep = pd.DataFrame({"policy": [POLICY_NAMES[int(p)] for p in cat("policy")], "scenario": [SCENARIOS[int(x)] for x in cat("scenario")],
                   "eps": cat("eps"), "length": cat("length"), "terminated": cat("terminated"), "return": cat("return_")})
acts = cat("actions_flat").astype(int)
stats = {
    "episodes": len(ep), "steps": int(ep.length.sum()),
    "steps_by_policy": ep.groupby("policy").length.sum().to_dict(),
    "steps_by_scenario": ep.groupby("scenario").length.sum().to_dict(),
    "episodes_by_scenario": ep.scenario.value_counts().to_dict(),
    "action_counts": {int(a): int(c) for a, c in zip(*np.unique(acts, return_counts=True))},
    "noop_frac": float((acts == 0).mean()), "control_events": int((acts >= 17).sum()),
    "length_quantiles": ep.length.quantile([0.1, 0.5, 0.9, 0.99]).to_dict(), "terminated_frac": float(ep.terminated.mean()),
}
ach = cat("achievements"); mask = (ep.policy == "expert").values & (ep.scenario == "none").values & (ep.eps == 0).values
stats["expert_eps0_achievement_rates"] = dict(zip(achievement_names(), (100 * ach[mask].mean(0)).round(1).tolist()))
print(json.dumps(stats, indent=1))
stats_path = out_dir.parent / "stats.json"; stats_path.write_text(json.dumps(stats, indent=1))
api.upload_file(path_or_fileobj=str(stats_path), path_in_repo=f"{DATASET_VERSION}/stats.json", repo_id=HF_DATA, repo_type="dataset")
ep.groupby(["policy", "scenario"]).length.agg(["count", "sum", "mean"])"""),
C("""# --- Sample clips: re-render a few episodes (frames regenerated from keys + actions) ---
import imageio.v2 as imageio, matplotlib.pyplot as plt
from dreamcrafter.data.dataset import episode
from dreamcrafter.data.replay import replay_jit
clips_dir = out_dir.parent / "samples"; clips_dir.mkdir(exist_ok=True)
picks = {}
for i in range(len(shards[0]["length"])):
    e = episode(shards[0], i); key = (POLICY_NAMES[int(e["policy"])], SCENARIOS[int(e["scenario"])])
    if key not in picks and e["length"] >= 60: picks[key] = e
fig, axes = plt.subplots(1, min(8, len(picks)), figsize=(2.2 * min(8, len(picks)), 2.6))
for ax, ((pol, sc), e) in zip(np.atleast_1d(axes), list(picks.items())[:8]):
    T = int(min(e["length"], 300))
    padded = np.zeros(300, np.int32); padded[:T] = e["actions"][:T]   # fixed length: compile once
    fr = np.asarray(jax.device_get(replay_jit(e["world_keys"], e["episode_keys"], jnp.asarray(padded), int(e["scenario"]))["frame"]))[:T + 1]
    big = fr.repeat(4, 1).repeat(4, 2)
    gif = clips_dir / f"{pol}_{sc}.gif"; imageio.mimsave(gif, list(big), duration=0.08, loop=0)
    api.upload_file(path_or_fileobj=str(gif), path_in_repo=f"{DATASET_VERSION}/samples/{gif.name}", repo_id=HF_DATA, repo_type="dataset")
    ax.imshow(fr[min(50, T)]); ax.set_title(f"{pol}\\n{sc}", fontsize=8); ax.axis("off")
plt.tight_layout(); plt.show()"""),
C("""# --- Dataset card ---
card = f'''---
license: mit
pretty_name: Dream Crafter gameplay ({DATASET_VERSION})
tags: [craftax, crafter, world-model, reinforcement-learning]
---
# Dream Crafter gameplay dataset ({DATASET_VERSION})

Craftax-Classic (craftax {VERSIONS["craftax"]}) episodes for training a pixel world model.
**Stored compactly:** per episode the world key, episode key, scenario id, policy settings and the action sequence.
Frames (63x63 RGB) and labels are regenerated exactly with `dreamcrafter.data.replay` (step t uses
`fold_in(episode_key, t)`; scenario edits use `fold_in(episode_key, 2**31-1)`). Rendering is bit-exact on the same
device type; CPU vs GPU agree exactly on game state but differ at float rounding in light level and night shading,
so training frames are rendered on GPU.

- Episodes: {stats["episodes"]:,} | steps: {stats["steps"]:,} | shards: {shard} x {EPISODES_PER_SHARD} episodes
- Every episode was replayed after recording and matched exactly (rolling fingerprint of player position, facing,
  inventory and vitals at every step, plus length, termination, return, achievements, final position).
- Policies: PPO expert `{POLICY}` with eps-random noise {list(MIX.expert_eps)}, uniform random, human-like (sticky + idle).
- Steps by policy: {stats["steps_by_policy"]}
- Scenarios (rare-event starts): {stats["episodes_by_scenario"]}
- Dream controls (actions 17 make_night, 18 spawn_zombie, 19 drop_diamond): {stats["control_events"]:,} events.
- Max episode length {MAX_STEPS} (the game's own limit). World keys come from a family disjoint from the evaluation worlds.
- Recorded with dream-crafter commit `{COMMIT}` on {meta_common["device"]}.

Shard format: see `dreamcrafter/data/dataset.py`. Statistics: `stats.json`. Samples: `samples/`.
'''
(out_dir.parent / "README.md").write_text(card)
api.upload_file(path_or_fileobj=str(out_dir.parent / "README.md"), path_in_repo="README.md", repo_id=HF_DATA, repo_type="dataset")
print(card)"""),
]
nb.metadata = {"accelerator": "GPU", "colab": {"provenance": []}, "kernelspec": {"name": "python3", "display_name": "Python 3"}}
nbf.write(nb, sys.argv[1])
