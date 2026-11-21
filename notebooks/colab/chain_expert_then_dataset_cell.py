# Colab cell run after launcher_cell.py (2026-11-21): when the 1B expert run ends cleanly, record the v0
# dataset with its final policy (notebooks/02_record_dataset.ipynb, headless), upload both executed
# notebooks + logs to the HF runs repo, then release the GPU. If the expert run failed, just release.
# Uses PROC / OUT / WATCHER / env / REPO / TOUT from the launcher and dry-run cells.
import threading, subprocess, os, datetime, json
RELEASE_GPU_WHEN_DONE = False   # the expert watcher no longer releases; this chain does
D = "/content/dc-step2"

def _chain():
    WATCHER.join()                                  # expert finished + its notebook uploaded
    log = open("/content/runs/chain.log", "a")
    ok = PROC.returncode == 0 and os.path.exists(OUT) and not any(
        o.get("output_type") == "error" for c in json.load(open(OUT))["cells"] for o in c.get("outputs", []))
    log.write(f"{datetime.datetime.now(datetime.UTC)} expert exit {PROC.returncode}, clean={ok}\n"); log.flush()
    if ok:
        a = f"https://x-access-token:{env['GITHUB_TOKEN']}@github.com/{REPO}.git"
        subprocess.run(["git", "fetch", "-q", a, "step2/recorder"], cwd=D, capture_output=True)
        subprocess.run(["git", "checkout", "-q", "FETCH_HEAD"], cwd=D)
        stamp = datetime.datetime.now(datetime.UTC).strftime("%Y%m%d-%H%M%S")
        out = f"/content/runs/02_record_dataset_{stamp}.ipynb"
        renv = {**env, "DC_ROOT": D, "DC_REPO_REF": "step2/recorder", "DC_EXPERT_RUN": "ppo_1B_s0",
                "DC_TARGET_STEPS": "5e6", "DC_DATASET_VERSION": "v0", "DC_EPISODES_PER_SHARD": "1024"}
        log.write(f"recording -> {out}\n"); log.flush()
        r = subprocess.run(["jupyter", "nbconvert", "--to", "notebook", "--execute", "--allow-errors",
                            "--ExecutePreprocessor.timeout=-1", f"--output={out}", f"{D}/notebooks/02_record_dataset.ipynb"],
                           stdout=open(out.replace(".ipynb", ".log"), "w"), stderr=subprocess.STDOUT, env=renv)
        log.write(f"recording exit {r.returncode}\n"); log.flush()
        try:
            from huggingface_hub import HfApi
            api = HfApi(token=env["HF_WRITE_TOKEN"])
            for f in [out, out.replace(".ipynb", ".log"), TOUT, TOUT.replace(".ipynb", ".log")]:
                if os.path.exists(f):
                    api.upload_file(path_or_fileobj=f, path_in_repo=f"02_dataset/notebook_runs/{os.path.basename(f)}",
                                    repo_id="Divi19/dream-crafter-runs", repo_type="dataset")
            log.write("uploaded recording notebooks\n")
        except Exception as e:
            log.write(f"upload failed: {e}\n")
    log.write(f"{datetime.datetime.now(datetime.UTC)} releasing GPU\n"); log.close()
    from google.colab import runtime
    runtime.unassign()

CHAIN = threading.Thread(target=_chain, daemon=True); CHAIN.start()
print("chain armed; expert watcher alive:", WATCHER.is_alive())
