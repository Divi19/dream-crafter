"""Builds a notebook file from Python cell definitions: python scripts/build/<this>.py <output.ipynb>"""
import sys
import nbformat as nbf

M, C = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
nb = nbf.v4.new_notebook()
nb.cells = [
M("""# Step 1 report: PPO expert, 100M-step test run

**What:** our resumable PPO (`dreamcrafter.expert`, adapted from Craftax_Baselines) on Craftax-Classic, symbolic obs, baseline hyperparameters, 1024 envs, Colab **T4**.
**Why a short run first:** check checkpoint/resume, held-out evaluation and uploads work end to end before a long run.
**Data:** `results/01_expert/ppo_100M_s0_summary.json`; full raw files in the private HF dataset `Divi19/dream-crafter-runs` under `01_expert/ppo_100M_s0/`.
**Evaluation:** 256 held-out worlds (`dreamcrafter.env.seeds.eval_world_keys`), one full episode each, stochastic policy. Crafter score = geometric mean of the 22 success rates (+1% offset)."""),
C("""import json, pandas as pd, matplotlib.pyplot as plt
from pathlib import Path
s = json.loads(Path("../results/01_expert/ppo_100M_s0_summary.json").read_text())
m = pd.DataFrame(s["metrics"]); m["M"] = m.timesteps / 1e6
print(s["note"])"""),
M("## Training curves"),
C("""fig, ax = plt.subplots(1, 4, figsize=(16, 3.2))
for a, col, title in zip(ax, ["return", "train_score", "episode_length", "sps"],
                         ["episode return", "train score %", "episode length", "steps / s"]):
    a.plot(m.M, m[col], color="#3b6fb6"); a.set_title(title); a.set_xlabel("M steps")
for a in ax: a.axvline(26.2, color="#aaa", ls="--", lw=1)
ax[0].text(27, m["return"].min(), "resumed", color="#888", fontsize=8)
plt.tight_layout(); plt.show()"""),
M("## Held-out evaluation (256 worlds)"),
C("""tiers = {
 "basic": ["collect_wood", "place_table", "collect_sapling", "place_plant", "collect_drink", "eat_cow", "wake_up", "defeat_zombie"],
 "wood tools": ["make_wood_pickaxe", "make_wood_sword"],
 "stone": ["collect_stone", "place_stone", "make_stone_pickaxe", "make_stone_sword", "place_furnace", "collect_coal", "defeat_skeleton"],
 "iron": ["collect_iron", "make_iron_pickaxe", "make_iron_sword"],
 "hard": ["collect_diamond", "eat_plant"],
}
rows = []
for tier, names in tiers.items():
    for n in names:
        rows.append({"tier": tier, "achievement": n, **{f"{e['timesteps']/1e6:.0f}M": round(e["success_rates"][n], 1) for e in s["evals"]}})
t = pd.DataFrame(rows).set_index(["tier", "achievement"])
t.loc[("", "CRAFTER SCORE"), :] = [round(e["score"], 1) for e in s["evals"]]
t"""),
C("""last = s["evals"][-1]["success_rates"]
fig, ax = plt.subplots(figsize=(12, 3.4))
names = [n for ns in tiers.values() for n in ns]
ax.bar(range(len(names)), [last[n] for n in names], color="#3b6fb6")
ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=70, ha="right", fontsize=8)
ax.set_ylabel("% of episodes"); ax.set_title("success rate per achievement at 98M steps (held-out worlds)")
plt.tight_layout(); plt.show()"""),
M("""## Findings

1. **The pipeline works end to end on Colab:** chunked training, checkpoints every ~10 min to the Hub, evaluation, executed notebook upload, and **resume**: the first session died at ~26–36M steps (cause unknown, see below) and the run resumed cleanly from the 26.2M checkpoint, with curves continuing smoothly.
2. **The expert is already strong at 100M steps:** Crafter score ~60% on held-out worlds; wood/stone tools ~90–99%, **collect iron ~76–79%, iron pickaxe ~42–47%, iron sword ~40%**. The plan's bar ("regularly reaches iron tools") is roughly met already.
3. **What it still can't do:** diamonds (~0–1%) and eating plants (~2%, needs planting a sapling and waiting for it to ripen). Episodes are short (~450–490 steps of a 10,000 limit), so the agent usually **dies** within ~500 steps; that also caps what it can reach.
4. **79M vs 98M:** the score dipped slightly (62.0 → 59.5). With 256 episodes the difference is within noise (one achievement at 45% has a standard error of ~3 points), and the learning rate anneals to zero by the end of a 100M run.
5. **Speed:** ~44–49k steps/s on a T4 (first chunk after a (re)start ~30k because of compiling). 1B steps ≈ 5.7–6.3 h on a T4.
6. **Unexplained stop in session 1:** the log was only uploaded at checkpoints, so we only know it died between 15:41 and 15:51 UTC. Logs now upload every ~3 minutes, and the launcher releases the GPU itself when a run ends."""),
]
nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3"}}
nbf.write(nb, sys.argv[1])
