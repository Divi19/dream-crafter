"""Builds reports/03_referee.ipynb from results/03_referee/referee_v0_summary.json: python scripts/build/build_report03.py <output.ipynb>"""
import sys

import nbformat as nbf

M, C = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
nb = nbf.v4.new_notebook()
nb.cells = [
M("""# Step 3 report: referee + evaluation tests

**Referee:** a 2.7M-parameter PyTorch network (`dreamcrafter.referee`) that reads a 63x63 frame and returns the block and creature on each of the 7x9 map tiles, the inventory, health/food/drink/energy, facing, sleeping and light level. Trained only on real frames from dataset v0 (training worlds), tested on real frames from **held-out evaluation worlds** (`eval-v0`).
**Tests** (`dreamcrafter.evals`): out-and-back, long dreams (10/100/1000 steps), action response, inventory accuracy, made-up diamonds. With no dream model yet, they are validated on reference models: the real game (oracle), a frozen world (copy-last), and four deliberate defects.
**Data:** `results/03_referee/referee_v0_summary.json`; raw files in the private HF dataset `Divi19/dream-crafter-runs` under `03_referee/referee_v0/`."""),
C("""import json, pandas as pd, matplotlib.pyplot as plt
from pathlib import Path
s = json.loads(Path("../results/03_referee/referee_v0_summary.json").read_text())
m, hist, val = s["metrics"], pd.DataFrame(s["history"]), s["validation"]
print(s["note"])"""),
M("## Referee training"),
C("""fig, ax = plt.subplots(1, 2, figsize=(11, 3))
ax[0].plot(hist.step, hist.loss); ax[0].set_yscale("log"); ax[0].set_title("training loss")
ax[1].plot(hist.step, hist.tile_acc); ax[1].set_title("tile accuracy (training batches)"); ax[1].set_ylim(0.95, 1.0)
for a in ax: a.set_xlabel("step")
plt.tight_layout(); plt.show()"""),
M("## Referee on held-out evaluation-world frames"),
C("""keys = ["tiles", "tiles_day", "tiles_awake_day", "tiles_night", "mob_present_recall", "mob_false_positive",
        "inventory_slot", "inventory_frame_exact", "vitals_slot", "direction", "sleeping", "light_mae", "wrong_tiles_mean_confidence"]
pd.Series({k: m[k] for k in keys}).round(4).rename("held-out").to_frame()"""),
C("""rings = pd.DataFrame({"day": m["tile_acc_by_ring_day"], "night": m["tile_acc_by_ring_night"]})
rings.index.name = "distance from player (tiles)"
ax = rings.plot.bar(figsize=(7, 3), ylim=(min(0.5, rings.min().min() - 0.02), 1.0), title="tile accuracy by distance from the player")
plt.tight_layout(); plt.show(); rings.round(4)"""),
M("## Validating the tests on reference models"),
C("""rows = []
for name, r in val.items():
    row = {"model": name, "out_and_back": r["out_and_back"]["static_tile_acc"]}
    for h, v in r["long_dream"]["horizon"].items():
        row[f"tiles@{h}"] = v["static_tile_acc"]; row[f"inventory@{h}"] = v["inventory_exact"]
    row["fake_diamonds_per_1k"] = r["long_dream"]["made_up_diamond_tiles_per_1k"]
    row["action_response"] = r["action_response"]["all_correct"]
    rows.append(row)
pd.DataFrame(rows).set_index("model").round(3)"""),
C("""names = {0: "noop", 1: "left", 2: "right", 3: "up", 4: "down", 5: "do", 6: "sleep", 7: "place_stone", 8: "place_table",
         9: "place_furnace", 10: "place_plant", 11: "wood_pickaxe", 12: "stone_pickaxe", 13: "iron_pickaxe", 14: "wood_sword",
         15: "stone_sword", 16: "iron_sword", 17: "make_night", 18: "spawn_zombie", 19: "drop_diamond"}
pd.DataFrame({n: {names[int(k)]: v for k, v in r["action_response"]["per_action"].items()} for n, r in val.items()
              if n in ("oracle", "copy_last")}).round(3)"""),
M("## Findings\\n\\n_Filled in after the run._"),
]
nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3"}}
nbf.write(nb, sys.argv[1])
