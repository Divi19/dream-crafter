# Colab cell: after the chained expert + dataset run, collect results from the private HF repos on a
# cheap CPU runtime and print one compact JSON (pasted into results/ locally to build the reports).
import json, re
import numpy as np
from google.colab import userdata
from huggingface_hub import HfApi, hf_hub_download
HF = userdata.get("HF_WRITE_TOKEN"); api = HfApi(token=HF)
RUNS, DATA = "Divi19/dream-crafter-runs", "Divi19/dream-crafter-data"
get = lambda repo, f: hf_hub_download(repo, f, repo_type="dataset", token=HF)
rf = api.list_repo_files(RUNS, repo_type="dataset"); df = api.list_repo_files(DATA, repo_type="dataset")
R = {}
evals = sorted((f for f in rf if f.startswith("01_expert/ppo_1B_s0/evals/")), key=lambda f: int(re.findall(r"\d+", f.split("/")[-1])[0]))
R["evals"] = [{k: v for k, v in json.load(open(get(RUNS, f))).items() if k in ("timesteps", "score", "success_rates", "return_mean", "length_mean")} for f in evals]
m = [json.loads(l) for l in open(get(RUNS, "01_expert/ppo_1B_s0/metrics.jsonl"))]
R["metrics"] = [[r["timesteps"], round(r["sps"]), round(r["returned_episode_returns"], 3), round(r["score"], 3), round(r["returned_episode_lengths"], 1), round(r["entropy"], 3)] for r in m[::3] + m[-1:]]
R["policies"] = sorted(f for f in rf if f.startswith("01_expert/ppo_1B_s0/policy/") and f.endswith(".msgpack"))[-1:]
R["notebook_runs"] = [f for f in rf if "notebook_runs" in f]
R["train_log_tail"] = open(get(RUNS, "01_expert/ppo_1B_s0/train.log")).read().splitlines()[-4:]
if "v0/stats.json" in df:
    R["dataset_stats"] = json.load(open(get(DATA, "v0/stats.json")))
    metas = [json.load(open(get(DATA, f))) for f in df if f.startswith("v0/shards/") and f.endswith(".json")]
    R["dataset_shards"] = len(metas); R["dataset_verified"] = sum(x["replay_verified"] for x in metas)
    R["dataset_episodes"] = sum(x["episodes"] for x in metas); R["dataset_meta"] = {k: metas[0][k] for k in ("git_commit", "expert_policy", "versions", "device", "max_steps", "mix")}
    R["samples"] = [f for f in df if f.startswith("v0/samples/")]
    z = np.load(get(DATA, "v0/shards/shard_00000.npz")); seen, R["sample_episodes"] = set(), []
    for i in range(len(z["length"])):
        k = (int(z["policy"][i]), int(z["scenario"][i]))
        if k in seen or z["length"][i] < 60: continue
        seen.add(k); a, b = z["offsets"][i], z["offsets"][i + 1]
        R["sample_episodes"].append(dict(policy=k[0], scenario=k[1], world_key=z["world_keys"][i].tolist(), episode_key=z["episode_keys"][i].tolist(),
                                         length=int(z["length"][i]), actions=z["actions_flat"][a:min(b, a + 200)].tolist()))
for f in [x for x in rf if "02_dataset/notebook_runs/02_record_dataset_2" in x and x.endswith(".ipynb")]:
    nb = json.load(open(get(RUNS, f)))
    R.setdefault("recording_errors", []).extend(o["ename"] + ": " + o["evalue"][:200] for c in nb["cells"] for o in c.get("outputs", []) if o.get("output_type") == "error")
    R.setdefault("recording_shard_lines", []).extend(l for c in nb["cells"] for o in c.get("outputs", []) if "text" in o for l in "".join(o["text"]).splitlines() if l.startswith(("shard ", "done:")))
print(json.dumps(R))
