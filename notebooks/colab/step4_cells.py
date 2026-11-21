# Step 4 cells for the visible Colab runner (cell 1 SETUP with REF = "step4/dream", plus the DIAMOND clone).

# ---- 1. SETUP additions. Memory: set these BEFORE jax is imported, or JAX keeps the ~16 GB it used
#         to build the frame cache and the dream training runs out of GPU memory (seen on an L4):
os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
#         DIAMOND at the pinned commit (its network blocks are reused):
DIAMOND = pathlib.Path("/content/third_party/diamond")
if not DIAMOND.exists():
    subprocess.run(["git", "clone", "-q", "https://github.com/eloialonso/diamond", str(DIAMOND)], check=True)
subprocess.run(["git", "checkout", "-q", "5bcd1599755b4f2fae8e5e079e02f0728e174965"], cwd=DIAMOND, check=True)
os.environ["DIAMOND_SRC"] = str(DIAMOND / "src")

# ---- 2. FRAME CACHE: re-render 1.5M frames of dataset v0 to this machine's disk (once per session)
from dreamcrafter.world_model.step4 import prepare_cache, load_referee_and_eval
cache = prepare_cache(max_frames=1_500_000)
referee, shards_eval = load_referee_and_eval()

# ---- 3. SHORT CHECK RUN: 1,500 steps, one evaluation (speed + everything wired up)
from dreamcrafter.world_model.step4 import train
den, sb = train("dream_check", steps=1500, cache=cache, referee=referee, shards_eval=shards_eval, eval_every=1500)

# ---- 4. MAIN RUN: resumes from the Hub if interrupted (rerun cells 1-2, then this one)
den, sb = train("dream_v0", steps=40_000, cache=cache, referee=referee, shards_eval=shards_eval, eval_every=5000)

# ---- 5. FINAL EVALUATION: full suite with 1000-step dreams + side-by-side clips
from dreamcrafter.world_model.step4 import final_eval
final = final_eval("dream_v0", den, sb, referee, shards_eval)
