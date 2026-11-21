"""Builds reports/02_dataset.ipynb from results/02_dataset/v0_summary.json: python scripts/build/build_report02.py <output.ipynb>"""
import sys

import nbformat as nbf

M, C = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
nb = nbf.v4.new_notebook()
nb.cells = [
M("""# Step 2 report: gameplay dataset v0

**What:** Craftax-Classic episodes recorded with a mix of policies (noisy 1B PPO expert, random, human-like), rare-event start scenarios and dream-control events. Each episode is stored as keys + actions and regenerated exactly by `dreamcrafter.data.replay`.
**Data:** private HF dataset `Divi19/dream-crafter-data` (`v0/`); summary `results/02_dataset/v0_summary.json`; recording notebook `notebooks/02_record_dataset.ipynb` (executed copy in the HF runs repo, `02_dataset/notebook_runs/`)."""),
C("""import json, pandas as pd, numpy as np, matplotlib.pyplot as plt, sys
from pathlib import Path
sys.path.insert(0, "../src")
s = json.loads(Path("../results/02_dataset/v0_summary.json").read_text())
st = s["dataset_stats"]
print(f"episodes {s['dataset_episodes']:,} | steps {st['steps']:,} | shards {s['dataset_shards']} | replay-verified episodes {s['dataset_verified']:,}")
print("recording errors:", s.get("recording_errors", []))
print(json.dumps(s["dataset_meta"], indent=1))"""),
M("## Exact replay\\n\\nEvery episode was replayed right after recording and compared with a rolling fingerprint of the player state (position, facing, inventory, vitals) at **every step**, plus length, termination, return, achievements and final position. A deliberately changed action is always caught (10/10 in the unit test). Across devices: CPU and GPU agree exactly on game state; frames differ at float rounding (light level and night shading), so training frames are rendered on the GPU."),
C("""assert s["dataset_verified"] == s["dataset_episodes"], "not every episode verified"
print("all", s["dataset_verified"], "episodes replay exactly")"""),
M("## Composition"),
C("""steps = pd.Series(st["steps_by_policy"]).rename("steps"); print((100 * steps / steps.sum()).round(1).rename("% of steps"))
sc = pd.DataFrame({"episodes": pd.Series(st["episodes_by_scenario"]), "steps": pd.Series(st["steps_by_scenario"])}).fillna(0).astype(int)
sc["% steps"] = (100 * sc.steps / sc.steps.sum()).round(1); sc"""),
C("""from dreamcrafter.env.dream_controls import CONTROL_NAMES
names = ["noop","left","right","up","down","do","sleep","place_stone","place_table","place_furnace","place_plant",
         "wood_pickaxe","stone_pickaxe","iron_pickaxe","wood_sword","stone_sword","iron_sword"] + [CONTROL_NAMES[k] for k in (17, 18, 19)]
ac = pd.Series({names[int(k)]: v for k, v in st["action_counts"].items()})
fig, ax = plt.subplots(figsize=(12, 3)); (100 * ac / ac.sum()).plot.bar(ax=ax, color=["#3b6fb6"] * 17 + ["#c0504d"] * 3)
ax.set_ylabel("% of steps"); ax.set_title("action distribution (red: dream controls)"); plt.tight_layout(); plt.show()
print(f"noop share {100*st['noop_frac']:.1f}% | dream-control events {st['control_events']:,} | episode length quantiles {st['length_quantiles']} | ended by death {100*st['terminated_frac']:.1f}%")"""),
M("## How good is the recording expert (eps = 0, normal starts)?"),
C("""pd.Series(st["expert_eps0_achievement_rates"]).rename("% of episodes").to_frame()"""),
M("## Sample frames (re-rendered here from keys + actions, on CPU)"),
C("""import jax, jax.numpy as jnp
from dreamcrafter.data.replay import replay_jit
from dreamcrafter.env.policies import POLICY_NAMES
from dreamcrafter.env.scenarios import SCENARIOS
eps = s["sample_episodes"][:8]
fig, axes = plt.subplots(1, len(eps), figsize=(2.2 * len(eps), 2.6))
for ax, e in zip(np.atleast_1d(axes), eps):
    acts = np.zeros(200, np.int32); acts[:len(e["actions"])] = e["actions"]
    fr = np.asarray(replay_jit(jnp.asarray(e["world_key"], jnp.uint32), jnp.asarray(e["episode_key"], jnp.uint32), jnp.asarray(acts), e["scenario"])["frame"])
    ax.imshow(fr[min(60, len(e["actions"]))]); ax.set_title(f"{POLICY_NAMES[e['policy']]}\\n{SCENARIOS[e['scenario']]}", fontsize=8); ax.axis("off")
plt.tight_layout(); plt.show()"""),
M("""## Findings

1. **Dataset v0: 5.02M steps, 19,456 episodes, 19 shards; every episode replays exactly** (checked right after recording with a per-step fingerprint). Stored as keys + actions, the whole dataset is ~3 MB; frames are regenerated on the GPU at training time.
2. **Composition (steps):** expert 66%, human-like 22%, random 13%; rare-event scenarios 24% of steps (night, cave, near diamond, near lava, stone/iron tools, zombie fights, 528-609 episodes each). The expert share is above the plan's ~50% because the 1B expert lives much longer than random or human-like play; the episode mix can be shifted for v1 if the world model needs more variety.
3. **Dream controls:** 32,662 events (~0.65% of steps, ~10.9k each of make night / spawn zombie / drop diamond). Idle (NOOP) is 11.6% of steps.
4. **Episode lengths:** median 162 steps, 90% under 505, 99% under ~1,850; every episode ended in death (none hit the 10,000-step limit). Day length is 300 steps, so day/night cycles are covered (plus the night scenario and make-night control), but very long games are rare.
5. **Expert quality in the data** (eps = 0, normal starts, 961 episodes): iron pickaxe 79%, iron sword 90%, diamond 56%. The diamond rate is inflated by the drop-diamond dream control, so use the held-out evaluation in the Step 1 report as the expert's real skill.
6. **Human play** is not in v0 yet; the recorder (`scripts/play_and_record.py`) is ready, and human games will go into a later version."""),
]
nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3"}}
nbf.write(nb, sys.argv[1])
