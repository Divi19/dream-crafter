"""Permanently deletes Divi19/dream-crafter-runs, after re-checking that what was meant to be kept is kept:
every copied file is in results/hub_runs/ at the right size, and the model repo holds the Dyna agent and the expert.
The user approved this deletion on 2026-12-01. Needs HF_WRITE_TOKEN; never prints it.
"""
import json, os
from pathlib import Path

from huggingface_hub import HfApi

HF = os.environ["HF_WRITE_TOKEN"]
RUNS, NAME = "Divi19/dream-crafter-runs", "Divi19/dream-crafter"
ROOT = Path(__file__).resolve().parents[1]
api = HfApi(token=HF)

manifest = json.loads((ROOT / "results/hub_runs/MANIFEST.json").read_text())
for m in manifest:
    if m["copied"]:
        assert (ROOT / "results/hub_runs" / m["path"]).stat().st_size == m["bytes"], m["path"]
live = {f.path for f in api.list_repo_tree(RUNS, repo_type="dataset", recursive=True)
        if getattr(f, "size", None) is not None and not f.path.startswith("_backup/")}   # the temporary archive goes too
assert live == {m["path"] for m in manifest}, "the runs repo changed since the copy: re-run hub/cleanup.py"
need = {"agents/dyna_1m_s0/policy.pt", "agents/expert/policy_15250.msgpack", "dream/mem_v2.pt", "README.md"}
assert need <= {s.rfilename for s in api.model_info(NAME).siblings}
print(f"checks ok: {sum(m['copied'] for m in manifest)} files kept in GitHub, model repo complete", flush=True)
api.delete_repo(RUNS, repo_type="dataset")
assert not api.repo_exists(RUNS, repo_type="dataset")
print(f"deleted {RUNS}", flush=True)
