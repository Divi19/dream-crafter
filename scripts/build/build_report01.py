"""Builds reports/01_expert.ipynb from results/01_expert/*_summary.json: python scripts/build/build_report01.py <output.ipynb>"""
import sys

import nbformat as nbf

M, C = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
nb = nbf.v4.new_notebook()
nb.cells = [
M("""# Step 1 report: PPO expert

**What:** our resumable PPO (`dreamcrafter.expert`, adapted from Craftax_Baselines) on Craftax-Classic, symbolic observations, baseline hyperparameters, 1024 envs.
**Runs:** `ppo_100M_s0` (test run, Colab T4) and `ppo_1B_s0` (full run, Colab L4).
**Evaluation:** 256 held-out worlds (`dreamcrafter.env.seeds.eval_world_keys`), one full episode each, stochastic policy. Crafter score = geometric mean of the 22 success rates (+1% offset).
**Data:** `results/01_expert/*_summary.json`; raw files in the private HF dataset `Divi19/dream-crafter-runs` under `01_expert/<run>/`."""),
C("""import json, pandas as pd, matplotlib.pyplot as plt
from pathlib import Path
runs = {p.stem.replace("_summary", ""): json.loads(p.read_text()) for p in sorted(Path("../results/01_expert").glob("*_summary.json"))}
for name, s in runs.items():
    print(f"{name}: {s['note']}\\n")"""),
M("## Training curves"),
C("""fig, ax = plt.subplots(1, 4, figsize=(16, 3.2))
for name, s in runs.items():
    m = pd.DataFrame(s["metrics"]); m["M"] = m.timesteps / 1e6
    for a, col, title in zip(ax, ["return", "train_score", "episode_length", "sps"],
                             ["episode return", "train score %", "episode length", "steps / s"]):
        a.plot(m.M, m[col], label=name); a.set_title(title); a.set_xlabel("M steps")
ax[0].legend(); plt.tight_layout(); plt.show()"""),
M("## Held-out evaluations"),
C("""fig, ax = plt.subplots(1, 2, figsize=(12, 3.4))
for name, s in runs.items():
    ev = pd.DataFrame([{"M": e["timesteps"] / 1e6, "score": e["score"], **e["success_rates"]} for e in s["evals"]])
    ax[0].plot(ev.M, ev.score, marker="o", label=name)
    for k, ls in [("make_iron_pickaxe", "-"), ("collect_diamond", "--")]:
        ax[1].plot(ev.M, ev[k], ls, marker=".", label=f"{name} {k}")
ax[0].set_title("Crafter score % (held-out)"); ax[1].set_title("iron pickaxe / diamond %")
for a in ax: a.set_xlabel("M steps"); a.legend(fontsize=7)
plt.tight_layout(); plt.show()"""),
C("""tiers = {
 "basic": ["collect_wood", "place_table", "collect_sapling", "place_plant", "collect_drink", "eat_cow", "wake_up", "defeat_zombie"],
 "wood tools": ["make_wood_pickaxe", "make_wood_sword"],
 "stone": ["collect_stone", "place_stone", "make_stone_pickaxe", "make_stone_sword", "place_furnace", "collect_coal", "defeat_skeleton"],
 "iron": ["collect_iron", "make_iron_pickaxe", "make_iron_sword"],
 "hard": ["collect_diamond", "eat_plant"],
}
cols = {f"{n} @{s['evals'][-1]['timesteps']/1e6:.0f}M": s["evals"][-1] for n, s in runs.items()}
rows = [{"tier": t, "achievement": a, **{c: round(e["success_rates"][a], 1) for c, e in cols.items()}} for t, ns in tiers.items() for a in ns]
t = pd.DataFrame(rows).set_index(["tier", "achievement"])
t.loc[("", "CRAFTER SCORE"), :] = [round(e["score"], 1) for e in cols.values()]
t.loc[("", "mean episode length"), :] = [round(e["length_mean"], 0) for e in cols.values()]
t"""),
M("""## Findings

1. **The pipeline works end to end:** chunked training with checkpoints to the Hub every ~10 min, held-out evaluation, and resume (the 100M test resumed cleanly after a dead session; the 1B run resumed from its final checkpoint without retraining).
2. **The 1B expert is strong:** held-out Crafter score 63% at 100M, 77% at 400M, 85% at 700M, **88% at 914M** and 87.5% at the end (the last two differ by less than the noise of 256 episodes). At the end: stone pickaxe 99%, collect iron 97%, **iron pickaxe 82-86%, iron sword 94%, diamond 33-35%**, eat plant 27-30%.
3. **The plan's bar ("regularly reaches iron tools") is met** by a wide margin.
4. **It survives longer as it learns:** mean episode length grew from ~520 to ~1,160 steps (of a 10,000 limit), but it still usually dies before the time limit. That limits how much very-long-horizon play the dataset can contain.
5. **Speed:** L4 ~141k steps/s vs T4 ~44-49k. 1B steps took ~2.3 h on an L4 (~4 units), cheaper in units than a T4 (~7).
6. **Operational lesson:** the first runs used a hidden background process; Colab's idle timeout killed the runtime after training finished. All runs now go through visible notebook cells (`notebooks/colab/runner_cells.py`)."""),
]
nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3"}}
nbf.write(nb, sys.argv[1])
