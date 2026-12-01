"""Before deleting Divi19/dream-crafter-runs: save what matters, and update the public-facing repos (all stay PRIVATE).

1. Model repo Divi19/dream-crafter: add the 1M Dyna agent and the expert policy that played the dataset; new card.
2. Dataset repo: new card.
3. Space: the redesigned play page (index.html) and its README.
4. Copy every small file of the runs repo (logs, JSON results, configs, notebooks, GIFs under 1 MB; no checkpoints)
   into results/hub_runs/ of the local clone (same layout), and write results/hub_runs/MANIFEST.json listing every
   file of the runs repo with its size and whether it was copied. Committing and pushing happens in the Colab cell.
Deleting the runs repo is a separate script (hub/delete_runs.py), run only after the copy is checked.
Needs HF_WRITE_TOKEN in the environment; never prints it.
"""
import json, os, shutil
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

HF = os.environ["HF_WRITE_TOKEN"]
RUNS, DATA, NAME = "Divi19/dream-crafter-runs", "Divi19/dream-crafter-data", "Divi19/dream-crafter"
ROOT = Path(__file__).resolve().parents[1]
api = HfApi(token=HF)


def runs(path):
    return hf_hub_download(RUNS, path, repo_type="dataset", token=HF)


# ---- 1. model repo additions
adds = {
    "agents/dyna_1m_s0/policy.pt": "07_proof/07b/dyna6_1m_s0/policy.pt",
    "agents/dyna_1m_s0/results.json": "07_proof/07b/dyna6_1m_s0/results.json",
    "agents/expert/policy_15250.msgpack": "01_expert/ppo_1B_s0/policy/policy_15250.msgpack",
    "agents/expert/policy_15250.json": "01_expert/ppo_1B_s0/policy/policy_15250.json",
}
for dst, src in adds.items():
    api.upload_file(path_or_fileobj=runs(src), path_in_repo=dst, repo_id=NAME, repo_type="model",
                    commit_message=f"Add {dst}")
api.upload_file(path_or_fileobj=str(ROOT / "hub/model_card.md"), path_in_repo="README.md", repo_id=NAME,
                repo_type="model", commit_message="Card: Dyna agent, expert, links to the code")
have = {s.rfilename for s in api.model_info(NAME).siblings}
assert set(adds) <= have, sorted(set(adds) - have)
print(f"1 ok: model repo has {len(have)} files incl. the Dyna agent and the expert; private={api.model_info(NAME).private}", flush=True)

# ---- 2. dataset card
api.upload_file(path_or_fileobj=str(ROOT / "hub/dataset_card.md"), path_in_repo="README.md", repo_id=DATA,
                repo_type="dataset", commit_message="Card: link to the code")
print(f"2 ok: dataset card updated; private={api.dataset_info(DATA).private}", flush=True)

# ---- 3. Space: new page + README (the model and recordings there are unchanged)
SPACE_README = """---
title: Dream Crafter
emoji: 🌙
colorFrom: green
colorTo: blue
sdk: static
pinned: false
custom_headers:
  cross-origin-embedder-policy: require-corp
  cross-origin-opener-policy: same-origin
  cross-origin-resource-policy: cross-origin
---

# Dream Crafter

A neural network that has learned to imitate the game Craftax, drawing every frame live in your browser (ONNX Runtime
Web, WebGPU with a WASM fallback). Watch it copy a recording of the real game side by side, then take over and play.

Model: [Divi19/dream-crafter](https://huggingface.co/Divi19/dream-crafter). Data:
[Divi19/dream-crafter-data](https://huggingface.co/datasets/Divi19/dream-crafter-data). Code:
[github.com/Divi19/dream-crafter](https://github.com/Divi19/dream-crafter).
"""
api.upload_file(path_or_fileobj=str(ROOT / "web/play/index.html"), path_in_repo="index.html", repo_id=NAME,
                repo_type="space", commit_message="Play page: watch-then-play layout, clearer labels, touch controls")
api.upload_file(path_or_fileobj=SPACE_README.encode(), path_in_repo="README.md", repo_id=NAME, repo_type="space",
                commit_message="README: describe the redesigned page")
print(f"3 ok: Space page and README updated; private={api.space_info(NAME).private}", flush=True)

# ---- 4. copy the small files of the runs repo
SKIP_EXT = (".pt", ".ckpt", ".msgpack", ".npz", ".onnx", ".pth", ".safetensors")
files = [f for f in api.list_repo_tree(RUNS, repo_type="dataset", recursive=True) if hasattr(f, "size") and f.size is not None]
out = ROOT / "results/hub_runs"
shutil.rmtree(out, ignore_errors=True)
manifest = []
for f in sorted(files, key=lambda f: f.path):
    keep = not f.path.endswith(SKIP_EXT) and not f.path.startswith(".git") and (not f.path.endswith(".gif") or f.size < 1_000_000)
    manifest.append({"path": f.path, "bytes": f.size, "copied": keep})
    if keep:
        (out / f.path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(runs(f.path), out / f.path)
(out / "MANIFEST.json").write_text(json.dumps(manifest, indent=0))
copied = [m for m in manifest if m["copied"]]
on_disk = [p for p in out.rglob("*") if p.is_file() and p.name != "MANIFEST.json"]
assert len(on_disk) == len(copied), (len(on_disk), len(copied))
for m in copied:
    assert (out / m["path"]).stat().st_size == m["bytes"], m["path"]
print(f"4 ok: copied {len(copied)} of {len(manifest)} files ({sum(m['bytes'] for m in copied) / 1e6:.1f} MB); "
      f"left out {len(manifest) - len(copied)} ({sum(m['bytes'] for m in manifest if not m['copied']) / 1e9:.2f} GB, checkpoints and big GIFs)", flush=True)
print("CLEANUP STEP DONE", flush=True)
