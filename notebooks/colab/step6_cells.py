"""Colab cells for Step 6 (memory). Each runs after the setup cell (cell 1 of step4_cells.py with REF = "step6/memory").
Run in a notebook that has access to the GITHUB_TOKEN and HF_WRITE_TOKEN secrets. Every cell releases the GPU itself."""


# ---- 17. STEP 6 mem_v1: map-memory fine-tune of dream_v3 (10k steps, 8 dream steps per clip, 32 prefix frames feed
#          the memory, 25% event clips, lr 5e-5). Cache rebuilt with positions. Final eval at the end. 7 h ceiling.
#          ALWAYS releases the GPU.
import threading, json, time
from google.colab import runtime
for name in [m for m in sys.modules if m.startswith("dreamcrafter")]:
    del sys.modules[name]
gpu = torch.cuda.get_device_name(0); amp = "bf16" if ("L4" in gpu or "A100" in gpu) else "fp16"
print("GPU", gpu, "amp", amp, flush=True)
ceiling = threading.Timer(7 * 3600, lambda: (print("7 h ceiling reached: releasing the GPU", flush=True), runtime.unassign()))
ceiling.daemon = True; ceiling.start()
try:
    from dreamcrafter.world_model.step4 import prepare_cache, load_referee_and_eval, train, final_eval
    from dreamcrafter.world_model.model import DreamConfig
    cache = prepare_cache(out=pathlib.Path("/content/cache/v0pos"))
    referee, shards_eval = load_referee_and_eval()
    den, sb = train("mem_v1", 10_000, cache, referee, shards_eval, ar_steps=8, init_from=("dream_v3", 10_000),
                    event_frac=0.25, lr=5e-5, warmup=200, amp=amp, prefix=32, area="06_memory",
                    dcfg=DreamConfig(residual=True, sigma_offset_noise=0.0, memory=True))
    final_eval("06_memory/mem_v1", den, sb, referee, shards_eval, weights_step=10_000)
    print("DONE mem_v1", flush=True)
except Exception as e:
    import traceback; traceback.print_exc()
finally:
    ceiling.cancel(); print("releasing the GPU", flush=True); runtime.unassign()


# ---- 18. STEP 6 baseline nomem_v1: the SAME fine-tune of dream_v3 without memory (10k steps, 8 dream steps per clip,
#          25% event clips, lr 5e-5), so mem_v1 is compared at equal training. Cache rebuilt with positions. Final eval at the end. 7 h ceiling.
#          ALWAYS releases the GPU.
import threading, json, time
from google.colab import runtime
for name in [m for m in sys.modules if m.startswith("dreamcrafter")]:
    del sys.modules[name]
gpu = torch.cuda.get_device_name(0); amp = "bf16" if ("L4" in gpu or "A100" in gpu) else "fp16"
print("GPU", gpu, "amp", amp, flush=True)
ceiling = threading.Timer(7 * 3600, lambda: (print("7 h ceiling reached: releasing the GPU", flush=True), runtime.unassign()))
ceiling.daemon = True; ceiling.start()
try:
    from dreamcrafter.world_model.step4 import prepare_cache, load_referee_and_eval, train, final_eval
    from dreamcrafter.world_model.model import DreamConfig
    cache = prepare_cache(out=pathlib.Path("/content/cache/v0pos"))
    referee, shards_eval = load_referee_and_eval()
    den, sb = train("nomem_v1", 10_000, cache, referee, shards_eval, ar_steps=8, init_from=("dream_v3", 10_000),
                    event_frac=0.25, lr=5e-5, warmup=200, amp=amp, prefix=0, area="06_memory",
                    dcfg=DreamConfig(residual=True, sigma_offset_noise=0.0))
    final_eval("06_memory/nomem_v1", den, sb, referee, shards_eval, weights_step=10_000)
    print("DONE nomem_v1", flush=True)
except Exception as e:
    import traceback; traceback.print_exc()
finally:
    ceiling.cancel(); print("releasing the GPU", flush=True); runtime.unassign()


# ---- 19. STEP 6 baseline ctx16_v1: the same fine-tune of dream_v3 with a 16-frame context instead of a map memory
#          (the latest 4 actions condition it, as in v3; older frames start with zero weight). Cache rebuilt with positions. Final eval at the end. 7 h ceiling.
#          ALWAYS releases the GPU.
import threading, json, time
from google.colab import runtime
for name in [m for m in sys.modules if m.startswith("dreamcrafter")]:
    del sys.modules[name]
gpu = torch.cuda.get_device_name(0); amp = "bf16" if ("L4" in gpu or "A100" in gpu) else "fp16"
print("GPU", gpu, "amp", amp, flush=True)
ceiling = threading.Timer(7 * 3600, lambda: (print("7 h ceiling reached: releasing the GPU", flush=True), runtime.unassign()))
ceiling.daemon = True; ceiling.start()
try:
    from dreamcrafter.world_model.step4 import prepare_cache, load_referee_and_eval, train, final_eval
    from dreamcrafter.world_model.model import DreamConfig
    cache = prepare_cache(out=pathlib.Path("/content/cache/v0pos"))
    referee, shards_eval = load_referee_and_eval()
    den, sb = train("ctx16_v1", 10_000, cache, referee, shards_eval, ar_steps=8, init_from=("dream_v3", 10_000),
                    event_frac=0.25, lr=5e-5, warmup=200, amp=amp, prefix=0, area="06_memory",
                    dcfg=DreamConfig(residual=True, sigma_offset_noise=0.0, context=16, act_context=4))
    final_eval("06_memory/ctx16_v1", den, sb, referee, shards_eval, weights_step=10_000)
    print("DONE ctx16_v1", flush=True)
except Exception as e:
    import traceback; traceback.print_exc()
finally:
    ceiling.cancel(); print("releasing the GPU", flush=True); runtime.unassign()
