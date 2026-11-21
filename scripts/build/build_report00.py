import sys
import nbformat as nbf

nb = nbf.v4.new_notebook()
M, C = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
nb.cells = [
M("""# Step 0 report: setup + benchmark

**Goal:** check Craftax-Classic (JAX) and DIAMOND (PyTorch) both run on Colab GPUs, and measure speeds so we can size the dataset and training budgets.

**Where the numbers come from:** `notebooks/00_setup_benchmark.ipynb`, run headless on a Colab **Tesla T4** on 2026-11-20. Raw JSON, the executed notebooks and logs for each run are in the private HF dataset `Divi19/dream-crafter-runs` (`00_setup/`). The summary used here is `results/00_setup/summary.json`.

**Not measured:** L4 (Colab had no L4 capacity). We'll measure it on the first real training run."""),
C("""import json, pandas as pd, matplotlib.pyplot as plt
from pathlib import Path
s = json.loads(Path("../results/00_setup/summary.json").read_text())
print(s["gpu"]); print(json.dumps(s["versions"]))"""),
M("## 1. Craftax-Classic environment (random actions)"),
C("""pd.DataFrame(s["craftax_env"])"""),
M("## 2. PPO expert training (Craftax_Baselines `ppo.py`, symbolic obs)"),
C("""p = s["ppo"]; sps = p["sps_incl_compile"]
print(f"{p['timesteps']/1e6:.0f}M steps in {p['wall_s']/60:.1f} min -> {sps:,} steps/s (incl. compile)")
for n in [1e8, 3e8, 1e9]:
    h = n / sps / 3600
    print(f"  {n/1e9:.1f}B steps: ~{h:.1f} h on T4 (~{h*1.19:.1f} units)")"""),
M("## 3. DIAMOND denoiser (4.4M params, 64×64, 4-frame context, synthetic data)"),
C("""dt = pd.DataFrame(s["diamond_train"]); dt"""),
C("""pd.DataFrame(s["diamond_sample"])"""),
C("""fig, ax = plt.subplots(figsize=(7, 3))
lab = [f"bs{r.batch_size} ar{r.autoregressive_steps}\\n{r.amp}" for r in dt.itertuples()]
ax.bar(lab, dt.frames_per_s, color=["#8a8a8a" if a == "fp32" else "#3b6fb6" for a in dt.amp])
ax.set_ylabel("training frames / s"); ax.set_title("DIAMOND training throughput, T4")
plt.tight_layout(); plt.show()"""),
C("""best = dt.frames_per_s.max()
print(f"best T4 throughput: {best} frames/s (fp16)")
for frames in [5e6, 10e6, 20e6]:
    h = frames / best / 3600
    print(f"  one pass over {frames/1e6:.0f}M frames: ~{h:.1f} h on T4 (~{h*1.19:.1f} units)")"""),
M("## 4. Browser (local, ONNX Runtime Web)"),
C("""s["browser_local"]"""),
M("""## Findings

1. **Everything runs on Colab.** Colab ships JAX 0.11.1 with CUDA (no JAX install needed) and PyTorch 2.14.1 (CUDA 13), Python 3.13. Both see the GPU in one process with `XLA_PYTHON_CLIENT_PREALLOCATE=false`.
2. **Colab bug we hit:** its preinstalled flax 0.11.2 calls a JAX function removed in 0.11, so PPO crashed. Fixed by pinning `flax==0.12.12`.
3. **Data is cheap:** pixel env runs at ~27–29k steps/s, so rendering 10M frames is minutes. Dataset size is limited by storage and the expert, not by the env.
4. **The PPO expert is slow on a T4:** ~37k steps/s, so 1B steps ≈ 7.5 h (~9 units). An A100 is reportedly ~6× faster at ~4.5× the price, which is similar in units but much less wall-clock time.
5. **DIAMOND training is the main cost:** ~190 frames/s with fp16 on a T4 (fp16 is +40% over fp32). A pass over 5M frames ≈ 7 h on a T4. Units are fine (1,200 available); wall-clock time is the constraint, so the world-model runs are where an L4/A100 pays off.
6. **Long-rollout training costs memory:** 4 autoregressive steps at batch 32 uses ~10 GB on the 15 GB T4.
7. **Browser speed is OK at this model size:** WebGPU ~23–26 frames/s on the user's Mac with all 3 denoising steps; threaded WASM ~7 frames/s (needs cross-origin isolation headers on the host)."""),
]
nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3"}}
nbf.write(nb, sys.argv[1])
