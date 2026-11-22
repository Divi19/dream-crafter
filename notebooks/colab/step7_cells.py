# Step 7 cells (copier vs. practicer) for the visible Colab runner. PLANNED, NOT RUN YET: no GPU time is
# approved for Step 7. Start only once a good dream checkpoint exists (dream_v1 or later) and the user says go.
#
# Code: dreamcrafter.agents (policy.py, copier.py, dream_env.py, practicer.py, real_eval.py, step7.py).
# CPU tests: DIAMOND_SRC=<diamond>/src PYTHONPATH=src python -m pytest tests/test_step7_agents.py -q   (9 pass)
#
# ---- UNITS ESTIMATE (from measured numbers only) ---------------------------------------------------------
# Measured: bulk dream speed 230 frames/s at batch 512 on an L4 (2026-11-22 check run, compute ledger);
#           frame cache 1.5M frames in 11.7 min on an L4 (Step 4); L4 = 1.94 units/h.
#   dream frames per hour        230 x 3600 = 828,000
#   practicer, 1M dream frames   1.21 h  = 2.3 units
#   practicer, 2M (default)      2.42 h  = 4.7 units per seed;  3 seeds = 7.3 h = 14.1 units
#   practicer, 5M                6.04 h  = 11.7 units per seed
#   frame cache, once per session 0.20 h = 0.4 units
# These are the dream's share only, a floor. NOT measured yet: the policy forward passes and PPO updates
# (small next to the 3-step denoiser, but unknown), the real-game evaluations during training, and the
# copier's training speed. Cell 3 measures all of them in a few minutes (~0.2 units) before any long run;
# redo this estimate from its output.
#
# ---- 1. SETUP: same as Step 4 cell 1 (REF = this branch, DIAMOND clone, DIAMOND_SRC, JAX memory settings,
#         which matter more here: JAX (real-game eval) and PyTorch (dream + policy) share the GPU).
os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# ---- 2. FRAME CACHE (dataset v0, once per session) and the dream checkpoint
from dreamcrafter.world_model.step4 import prepare_cache
cache = prepare_cache(max_frames=1_500_000)
from huggingface_hub import hf_hub_download
weights = hf_hub_download("Divi19/dream-crafter-runs", "04_dream/dream_v1/weights_<STEP>.pt", repo_type="dataset",
                          token=os.environ["HF_WRITE_TOKEN"])   # <STEP>: the checkpoint chosen from the Step 4 evals

# ---- 3. SPEED CHECK (a few minutes): dream env frames/s at 256 and 512 envs, copier steps/s, PPO update
#         time, real-game eval steps/s. Update the units estimate above from these numbers before cell 5/6.
from dreamcrafter.agents.step7 import speed_check
speed = speed_check(weights, cache)

# ---- 4. BASELINE: random policy in the real game (256 held-out worlds). The expert's numbers are from Step 1.
from dreamcrafter.agents.step7 import baselines
base = baselines()

# ---- 5. COPIER: behaviour cloning on dataset v0, real-game eval every 5k steps. One cell per seed (0, 1, 2).
from dreamcrafter.agents.step7 import copier
pol = copier("copier_s0", cache, seed=0, steps=20_000)

# ---- 6. PRACTICER: PPO only inside the dream, real-game eval every 20 updates (~330k dream frames), evaluation
#         only (it never learns from the real game). Resumes from the Hub if interrupted. One cell per seed.
#         Watch the real-game score, not the dream return: agents exploit dream glitches.
from dreamcrafter.agents.step7 import practicer
pol = practicer("practicer_s0", weights, cache, seed=0, total_frames=2_000_000)

# ---- 7. RESULTS: per-achievement success rates over 256 episodes x 3 seeds for random / copier / practicer
#         (+ the expert as the data-collection reference), Crafter score, stone-tier+ rates; report notebook.
# Release cells must call runtime.unassign() in a `finally:` block (see runner_cells.py cell 4).
