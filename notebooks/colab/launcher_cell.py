# Colab launcher cell (pasted into the reusable Drive "runner" notebook and run via the Colab MCP).
# Gets the repo at REF, runs a step notebook headless in the background with nbconvert, and when it
# finishes uploads the executed notebook + log (unique timestamped names, never overwritten) to the
# private HF runs repo and releases the GPU. Secrets are read from Colab Secrets and passed to the
# headless kernel as environment variables (google.colab.userdata only works in the main kernel).
# Edit REF / NB / EXTRA_ENV / HF_PREFIX per run.
import os, subprocess, pathlib, datetime, warnings, threading
warnings.filterwarnings("ignore", category=DeprecationWarning)
subprocess.run("pip -q install py-spy", shell=True)  # used by the status cell
from google.colab import userdata
REPO, REF, NB = "Divi19/dream-crafter", "step1/expert-ppo", "notebooks/01_expert_ppo.ipynb"
EXTRA_ENV = {"DC_RUN_NAME": "ppo_100M_s0", "DC_TOTAL_TIMESTEPS": "1e8", "DC_SEED": "0", "DC_REPO_REF": REF}
HF_RUNS, HF_PREFIX = "Divi19/dream-crafter-runs", "01_expert/notebook_runs"
RELEASE_GPU_WHEN_DONE = True
STAMP = datetime.datetime.now(datetime.UTC).strftime("%Y%m%d-%H%M%S")
env = {**os.environ, **EXTRA_ENV, "DC_HEADLESS": "1", "DC_RUN_STAMP": STAMP,
       "GITHUB_TOKEN": userdata.get("GITHUB_TOKEN"), "HF_WRITE_TOKEN": userdata.get("HF_WRITE_TOKEN")}
ROOT = pathlib.Path("/content/dream-crafter")
auth = f"https://x-access-token:{env['GITHUB_TOKEN']}@github.com/{REPO}.git"
def git(*a):
    r = subprocess.run(["git", *a], cwd=ROOT if ROOT.exists() else None, capture_output=True, text=True)
    if r.returncode: print("git error:", r.stderr.replace(env["GITHUB_TOKEN"], "***")[-300:])
    return r.stdout.strip()
if not ROOT.exists():
    git("clone", "-q", auth, str(ROOT))
git("fetch", "-q", auth, f"+refs/heads/{REF}:refs/remotes/origin/{REF}")
git("remote", "set-url", "origin", f"https://github.com/{REPO}.git")  # never leave the token in .git/config
git("checkout", "-q", "--detach", f"origin/{REF}")
print("commit:", git("rev-parse", "HEAD"))
os.makedirs("/content/runs", exist_ok=True)
base = f"/content/runs/{pathlib.Path(NB).stem}_{STAMP}"
OUT, LOG = base + ".ipynb", open(base + ".log", "w")
PROC = subprocess.Popen(["jupyter", "nbconvert", "--to", "notebook", "--execute", "--allow-errors",
                         "--ExecutePreprocessor.timeout=-1", f"--output={OUT}", str(ROOT / NB)],
                        stdout=LOG, stderr=subprocess.STDOUT, env=env, start_new_session=True)
T0 = datetime.datetime.utcnow()

def _finish():
    PROC.wait()
    LOG.flush()
    try:
        from huggingface_hub import HfApi
        api = HfApi(token=env["HF_WRITE_TOKEN"])
        for f in [OUT, LOG.name]:
            if os.path.exists(f):
                api.upload_file(path_or_fileobj=f, path_in_repo=f"{HF_PREFIX}/{os.path.basename(f)}",
                                repo_id=HF_RUNS, repo_type="dataset")
        open(base + ".uploaded", "w").write("ok")
    except Exception as e:
        open(base + ".uploaded", "w").write(f"failed: {e}")
    if RELEASE_GPU_WHEN_DONE:
        from google.colab import runtime
        runtime.unassign()
WATCHER = threading.Thread(target=_finish, daemon=True); WATCHER.start()
print("started pid", PROC.pid, "->", OUT, "| auto-upload + GPU release when done:", RELEASE_GPU_WHEN_DONE)
