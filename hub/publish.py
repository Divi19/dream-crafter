"""Set up the public-facing Hub repos, all kept PRIVATE (making them public is a separate, manual step).

1. Checks that the code in both cards works (load the dream as the model card says; replay one episode as the
   dataset card says). Stops before uploading anything if either fails.
2. Creates the model repo Divi19/dream-crafter (private) and uploads the dream, ONNX export, referee, 5 model-free
   agents and the model card.
3. Replaces the dataset card of Divi19/dream-crafter-data (the repo stays private).
Needs HF_WRITE_TOKEN in the environment; never prints it. Runs on CPU.
"""
import json, os, shutil, sys
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

HF = os.environ["HF_WRITE_TOKEN"]
RUNS, DATA, SPACE, MODEL = "Divi19/dream-crafter-runs", "Divi19/dream-crafter-data", "Divi19/dream-crafter", "Divi19/dream-crafter"
HERE = Path(__file__).parent
STAGE = Path("/content/pub")
api = HfApi(token=HF)


def runs(path):
    return hf_hub_download(RUNS, path, repo_type="dataset", token=HF)


# ---- 1. checks
import torch
from dreamcrafter.world_model.model import DreamConfig, DreamDenoiser
from dreamcrafter.world_model.scoreboard import Scoreboard, load_scoreboard

dream_pt = runs("06_memory/mem_v2/weights_5000.pt")
st = torch.load(dream_pt, map_location="cpu")
cfg = DreamConfig(**st["config"]["dream"])
den = DreamDenoiser(cfg); den.load_state_dict(st["den"])
sb = Scoreboard(min(cfg.context, 4), cfg.num_actions); load_scoreboard(sb, st["sb"])
n = sum(p.numel() for p in den.parameters()) + sum(p.numel() for p in sb.parameters())
print(f"check 1 ok: dream loads as the model card says, {n / 1e6:.2f}M parameters", flush=True)

from dreamcrafter.data.dataset import episode, load_shard
from dreamcrafter.data.replay import replay

shard = load_shard(hf_hub_download(DATA, "v0/shards/shard_00000.npz", repo_type="dataset", token=HF))
ep = episode(shard, 0)
out = replay(ep["world_keys"], ep["episode_keys"], ep["actions"].astype("int32"), int(ep["scenario"]))
T = len(ep["actions"])
assert out["frame"].shape == (T + 1, 63, 63, 3), out["frame"].shape
print(f"check 2 ok: dataset example replays episode 0 ({T} steps), frames {tuple(out['frame'].shape)}", flush=True)

# ---- 2. model repo
if STAGE.exists():
    shutil.rmtree(STAGE)
files = {
    "dream/mem_v2.pt": dream_pt,
    "dream/config.json": runs("06_memory/mem_v2/config.json"),
    "dream/final_eval.json": runs("06_memory/mem_v2/final_eval.json"),
    "dream/sample.gif": runs("06_memory/mem_v2/final_clip_0.gif"),
    "referee/referee.pt": runs("03_referee/referee_v1/referee.pt"),
    "referee/referee.json": runs("03_referee/referee_v1/referee.json"),
}
for f in ("denoiser.onnx", "scoreboard.onnx", "model.json"):
    files[f"onnx/{f}"] = hf_hub_download(SPACE, f"model/{f}", repo_type="space", token=HF)
for s, run in enumerate(["mfrl_s0c", "mfrl_s1", "mfrl_s2", "mfrl_s3", "mfrl_s4"]):
    for f in ("policy.pt", "results.json"):
        files[f"agents/model_free_s{s}/{f}"] = runs(f"07_proof/07b/{run}/{f}")
for dst, src in files.items():
    (STAGE / dst).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(src, STAGE / dst)
shutil.copy(HERE / "model_card.md", STAGE / "README.md")
print(f"staged {len(files) + 1} files, {sum(p.stat().st_size for p in STAGE.rglob('*') if p.is_file()) / 1e9:.2f} GB", flush=True)

api.create_repo(MODEL, repo_type="model", private=True, exist_ok=True)
api.upload_folder(repo_id=MODEL, repo_type="model", folder_path=str(STAGE), commit_message="Dream Crafter: mem_v2, ONNX, referee, model-free agents, card")
info = api.model_info(MODEL, files_metadata=True)
print(f"model repo {MODEL}: private={info.private}, {len(info.siblings)} files", flush=True)
missing = set(files) | {"README.md"}
missing -= {s.rfilename for s in info.siblings}
assert not missing, f"missing on the Hub: {sorted(missing)}"

# ---- 3. dataset card
api.upload_file(path_or_fileobj=str(HERE / "dataset_card.md"), path_in_repo="README.md", repo_id=DATA,
                repo_type="dataset", commit_message="Dataset card: both splits, who plays, how to replay")
print(f"dataset card updated; {DATA} private={api.dataset_info(DATA).private}", flush=True)
print("ALL DONE (everything still private)", flush=True)
