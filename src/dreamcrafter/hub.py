"""Mirror a local run folder to a (private) Hugging Face Hub dataset repo.

Layout on the Hub: <repo_id>/<prefix>/<relative path inside the run folder>.
Uploads are synchronous and retried; a failed upload is logged and skipped so
training never stops because of a network hiccup (the next save retries).
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Callable, Iterable, Optional


class HubMirror:
    def __init__(self, repo_id: str, prefix: str, run_dir: str | Path, token: Optional[str] = None,
                 log: Callable[[str], None] = print):
        from huggingface_hub import HfApi

        self.repo_id, self.prefix, self.run_dir = repo_id, prefix.strip("/"), Path(run_dir)
        self.api = HfApi(token=token or os.environ.get("HF_WRITE_TOKEN"))
        self.log = log
        self.api.create_repo(repo_id, repo_type="dataset", private=True, exist_ok=True)

    def remote(self, path: Path) -> str:
        return f"{self.prefix}/{Path(path).resolve().relative_to(self.run_dir.resolve()).as_posix()}"

    def upload(self, paths: Iterable[Path], tries: int = 3) -> None:
        for p in paths:
            p = Path(p)
            if not p.exists():
                continue
            for i in range(tries):
                try:
                    self.api.upload_file(path_or_fileobj=str(p), path_in_repo=self.remote(p),
                                         repo_id=self.repo_id, repo_type="dataset")
                    break
                except Exception as e:  # noqa: BLE001 - keep training alive
                    if i == tries - 1:
                        self.log(f"upload failed for {p.name}: {type(e).__name__}: {e}")
                    time.sleep(5 * (i + 1))

    def list_remote(self) -> list[str]:
        files = self.api.list_repo_files(self.repo_id, repo_type="dataset")
        return [f for f in files if f.startswith(self.prefix + "/")]

    def pull_for_resume(self) -> Optional[str]:
        """Download config.json, metrics.jsonl and the newest full checkpoint (if any).
        Returns the checkpoint's remote path, or None for a fresh run."""
        from huggingface_hub import hf_hub_download

        files = self.list_remote()
        ckpts = sorted((f for f in files if "/checkpoints/ckpt_" in f and f.endswith(".msgpack")),
                       key=lambda f: int(Path(f).stem.split("_")[1]))
        wanted = [f for f in files if f.endswith(("/config.json", "/metrics.jsonl", "/train.log"))] + ckpts[-1:]
        for f in wanted:
            local = self.run_dir / f[len(self.prefix) + 1:]
            local.parent.mkdir(parents=True, exist_ok=True)
            tmp = hf_hub_download(self.repo_id, f, repo_type="dataset", token=self.api.token)
            local.write_bytes(Path(tmp).read_bytes())
        return ckpts[-1] if ckpts else None

    def prune_checkpoints(self, keep: int = 2) -> None:
        """Delete all but the newest `keep` full checkpoints on the Hub (policy files are kept)."""
        ckpts = sorted((f for f in self.list_remote() if "/checkpoints/ckpt_" in f and f.endswith(".msgpack")),
                       key=lambda f: int(Path(f).stem.split("_")[1]))
        for f in ckpts[:-keep]:
            try:
                self.api.delete_file(f, self.repo_id, repo_type="dataset")
            except Exception as e:  # noqa: BLE001
                self.log(f"prune failed for {f}: {e}")
