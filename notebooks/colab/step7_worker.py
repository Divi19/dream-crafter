# ---- 24. STEP 7 GPU WORKER (set JOBDIR below): keeps one runtime and runs queued job scripts one after another.
#          GPUs were scarce on 2026-11-24/25, so instead of one cell per run, this cell holds the GPU and polls the
#          branch step7/proof for job files jobs/step7/NN_name.py. Each new job runs in its own Python process (so RAM is
#          freed between jobs), with its output streamed here; a job is "done" once jobs/step7/_done/<name> is on HF
#          (the job writes it at its end) or it has run once in this session. Push jobs/step7/STOP to release the GPU.
#          Releases the GPU: on STOP, after 3 h with nothing to run, at a 22 h ceiling, or on an error. Never prints secrets.
import os, sys, subprocess, pathlib, time, threading
from google.colab import userdata, runtime
GITHUB_TOKEN = userdata.get("GITHUB_TOKEN"); HF = userdata.get("HF_WRITE_TOKEN")
REPO, REF = "Divi19/dream-crafter", "step7/proof"
JOBDIR = "step7"                     # a second worker in another notebook uses "step7b" (jobs/step7b/), so the two never share a job
ROOT = pathlib.Path("/content/dream-crafter")
auth = f"https://x-access-token:{GITHUB_TOKEN}@github.com/{REPO}.git"
def git(*a):
    r = subprocess.run(["git", *a], cwd=ROOT if ROOT.exists() else None, capture_output=True, text=True)
    if r.returncode: raise RuntimeError(r.stderr.replace(GITHUB_TOKEN, "***")[-300:])
    return r.stdout.strip()
def sync():
    git("fetch", "-q", auth, f"+refs/heads/{REF}:refs/remotes/origin/{REF}")
    git("checkout", "-q", "--detach", f"origin/{REF}")
    return git("rev-parse", "--short", "HEAD")
if not ROOT.exists():
    git("clone", "-q", auth, str(ROOT))
git("remote", "set-url", "origin", f"https://github.com/{REPO}.git")    # never keep the token in .git/config
print("code:", sync(), flush=True)
DIAMOND = pathlib.Path("/content/third_party/diamond")
if not DIAMOND.exists():
    subprocess.run(["git", "clone", "-q", "https://github.com/eloialonso/diamond", str(DIAMOND)], check=True)
subprocess.run(["git", "checkout", "-q", "5bcd1599755b4f2fae8e5e079e02f0728e174965"], cwd=DIAMOND, check=True)
subprocess.run("pip install -q craftax==1.7.0 flax==0.12.12 distrax==0.1.9 imageio", shell=True, check=True)
import torch
print("GPU:", torch.cuda.get_device_name(0), flush=True)
ENV = {**os.environ, "DIAMOND_SRC": str(DIAMOND / "src"), "PYTHONPATH": str(ROOT / "src"), "HF_WRITE_TOKEN": HF,
       "XLA_PYTHON_CLIENT_PREALLOCATE": "false", "XLA_PYTHON_CLIENT_ALLOCATOR": "platform",
       "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "PYTHONUNBUFFERED": "1"}
from huggingface_hub import file_exists
def done_on_hub(name):
    return file_exists("Divi19/dream-crafter-runs", f"07_proof/_done/{name}", repo_type="dataset", token=HF)
ceiling = threading.Timer(22 * 3600, lambda: (print("22 h ceiling: releasing the GPU", flush=True), runtime.unassign()))
ceiling.daemon = True; ceiling.start()
ran, last_work = set(), time.time()
try:
    while True:
        head = sync()
        jobs = ROOT / "jobs" / JOBDIR
        if (jobs / "STOP").exists():
            print(time.strftime("%H:%M:%S"), "STOP file found", flush=True); break
        todo = [p for p in sorted(jobs.glob("[0-9]*.py")) if p.stem not in ran and not done_on_hub(p.stem)] if jobs.exists() else []
        if not todo:
            if time.time() - last_work > 3 * 3600:
                print(time.strftime("%H:%M:%S"), "nothing to run for 3 h", flush=True); break
            time.sleep(60); continue
        job = todo[0]; ran.add(job.stem)
        print(f"\n===== {time.strftime('%H:%M:%S')} START {job.stem} (code {head}) =====", flush=True)
        p = subprocess.Popen([sys.executable, str(job)], cwd=ROOT, env=ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            print(line.replace(HF, "***").replace(GITHUB_TOKEN, "***"), end="", flush=True)
        p.wait()
        print(f"===== {time.strftime('%H:%M:%S')} END {job.stem} exit {p.returncode} =====", flush=True)
        last_work = time.time()
except Exception:
    import traceback; traceback.print_exc()
finally:
    ceiling.cancel(); print("releasing the GPU", flush=True); runtime.unassign()
