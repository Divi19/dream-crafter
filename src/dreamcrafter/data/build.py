"""Build a dataset version end to end: record shards, verify every episode by replay, upload,
compute statistics, render sample clips, write the dataset card. Resumable: shards already on
the Hub are skipped. Prints one progress line per shard (meant to run in a visible notebook cell).

    from dreamcrafter.data.build import record_dataset
    record_dataset("v0", expert_run="ppo_1B_s0", target_steps=5_000_000)
"""

from __future__ import annotations

import json
import os
import pathlib
import time

import jax
import jax.numpy as jnp
import numpy as np

HF_RUNS, HF_DATA = "Divi19/dream-crafter-runs", "Divi19/dream-crafter-data"


def download_expert(api, expert_run: str, token: str, dest: str = "/content/policy"):
    """Newest policy file of an expert run on the Hub -> (apply_fn, params, hub path)."""
    from huggingface_hub import hf_hub_download

    from dreamcrafter.env.policies import load_expert

    pols = sorted((f for f in api.list_repo_files(HF_RUNS, repo_type="dataset")
                   if f.startswith(f"01_expert/{expert_run}/policy/") and f.endswith(".msgpack")),
                  key=lambda f: int(f.rsplit("_", 1)[1].split(".")[0]))
    if not pols:
        raise FileNotFoundError(f"no policy files for expert run {expert_run}")
    policy = pols[-1]
    d = pathlib.Path(dest)
    d.mkdir(parents=True, exist_ok=True)
    for f in [policy, policy.replace(".msgpack", ".json")]:
        (d / pathlib.Path(f).name).write_bytes(pathlib.Path(hf_hub_download(HF_RUNS, f, repo_type="dataset", token=token)).read_bytes())
    apply_fn, params = load_expert(d / pathlib.Path(policy).name)
    return apply_fn, params, policy


def record_dataset(version: str, expert_run: str, target_steps: int, episodes_per_shard: int = 1024,
                   max_steps: int = 10_000, mix=None, git_commit: str = "unknown", token: str | None = None,
                   work_dir: str = "/content/data", worlds: str = "dataset") -> dict:
    import importlib.metadata as md

    import pandas as pd
    from huggingface_hub import HfApi, hf_hub_download

    from dreamcrafter.data.dataset import Mix, load_shard, make_specs, mix_dict, save_shard, to_shard
    from dreamcrafter.data.record import make_batch_verifier, make_recorder
    from dreamcrafter.env.policies import POLICY_NAMES
    from dreamcrafter.env.scenarios import SCENARIOS
    from dreamcrafter.expert.evaluate import achievement_names

    token = token or os.environ.get("HF_WRITE_TOKEN")
    api = HfApi(token=token)
    mix = mix or Mix()
    versions = {p: md.version(p) for p in ["jax", "flax", "craftax", "numpy"]}
    expert_apply, expert_params, policy = download_expert(api, expert_run, token, dest=str(pathlib.Path(work_dir) / "policy"))
    print(f"expert policy: {policy} | device {jax.devices()[0]} | {versions}", flush=True)

    api.create_repo(HF_DATA, repo_type="dataset", private=True, exist_ok=True)
    out_dir = pathlib.Path(work_dir) / version / "shards"
    out_dir.mkdir(parents=True, exist_ok=True)
    record = make_recorder(max_steps, expert_apply)
    verify = make_batch_verifier(max_steps)
    meta_common = dict(dataset_version=version, worlds=worlds, git_commit=git_commit, expert_policy=policy, versions=versions,
                       device=str(jax.devices()[0]), max_steps=max_steps, mix=mix_dict(mix))
    existing = {f for f in api.list_repo_files(HF_DATA, repo_type="dataset") if f.startswith(f"{version}/shards/")}
    dl = lambda f: hf_hub_download(HF_DATA, f, repo_type="dataset", token=token)  # noqa: E731

    total, shard, t_start = 0, 0, time.time()
    while total < target_steps:
        name = f"shard_{shard:05d}.npz"
        if f"{version}/shards/{name}" in existing:  # resume
            total += int(np.load(dl(f"{version}/shards/{name}"))["length"].sum())
            print(f"shard {shard}: already on the Hub (total {total:,})", flush=True)
            shard += 1
            continue
        t0 = time.time()
        spec = make_specs(episodes_per_shard, shard, mix, worlds=worlds)
        out = record(spec, expert_params)
        jax.block_until_ready(out)
        t1 = time.time()
        ok = np.asarray(verify(spec.world_keys, spec.episode_keys, spec.scenario, out["actions"], out["length"],
                               out["terminated"], out["return_"], out["achievements"], out["final_position"],
                               out["fingerprint"]))
        if not ok.all():
            raise RuntimeError(f"shard {shard}: {int((~ok).sum())} episodes failed replay verification")
        sh = to_shard(spec, out)
        p = save_shard(out_dir / name, sh, dict(meta_common, shard=shard, episodes=episodes_per_shard,
                                               steps=int(sh["length"].sum()), replay_verified=int(ok.sum())))
        for f in [p, p.with_suffix(".json")]:
            api.upload_file(path_or_fileobj=str(f), path_in_repo=f"{version}/shards/{f.name}", repo_id=HF_DATA,
                            repo_type="dataset")
        total += int(sh["length"].sum())
        print(f"shard {shard}: {int(sh['length'].sum()):,} steps (total {total:,} / {target_steps:,}) | "
              f"record {t1 - t0:.0f}s verify {time.time() - t1:.0f}s | verified {int(ok.sum())}/{ok.size}", flush=True)
        shard += 1
    print(f"recorded {total:,} steps in {shard} shards, all episodes replay-verified, "
          f"{(time.time() - t_start) / 60:.1f} min", flush=True)

    # --- statistics
    shards = [load_shard(dl(f"{version}/shards/shard_{i:05d}.npz")) for i in range(shard)]
    cat = lambda k: np.concatenate([s[k] for s in shards])  # noqa: E731
    ep = pd.DataFrame({"policy": [POLICY_NAMES[int(p)] for p in cat("policy")],
                       "scenario": [SCENARIOS[int(x)] for x in cat("scenario")], "eps": cat("eps"),
                       "length": cat("length"), "terminated": cat("terminated"), "return": cat("return_")})
    acts = cat("actions_flat").astype(int)
    stats = {
        "episodes": len(ep), "steps": int(ep.length.sum()), "shards": shard,
        "steps_by_policy": {k: int(v) for k, v in ep.groupby("policy").length.sum().items()},
        "steps_by_scenario": {k: int(v) for k, v in ep.groupby("scenario").length.sum().items()},
        "episodes_by_scenario": {k: int(v) for k, v in ep.scenario.value_counts().items()},
        "action_counts": {int(a): int(c) for a, c in zip(*np.unique(acts, return_counts=True))},
        "noop_frac": float((acts == 0).mean()), "control_events": int((acts >= 17).sum()),
        "length_quantiles": {str(k): float(v) for k, v in ep.length.quantile([0.1, 0.5, 0.9, 0.99]).items()},
        "terminated_frac": float(ep.terminated.mean()),
    }
    ach = cat("achievements")
    mask = (ep.policy == "expert").values & (ep.scenario == "none").values & (ep.eps == 0).values
    stats["expert_eps0_episodes"] = int(mask.sum())
    stats["expert_eps0_achievement_rates"] = dict(zip(achievement_names(), (100 * ach[mask].mean(0)).round(1).tolist()))
    stats_path = out_dir.parent / "stats.json"
    stats_path.write_text(json.dumps(stats, indent=1))
    api.upload_file(path_or_fileobj=str(stats_path), path_in_repo=f"{version}/stats.json", repo_id=HF_DATA,
                    repo_type="dataset")
    print(json.dumps({k: v for k, v in stats.items() if k != "action_counts"}, indent=1), flush=True)

    # --- sample clips (one per policy x scenario seen in shard 0), rendered at a fixed length
    import imageio.v2 as imageio

    from dreamcrafter.data.dataset import episode
    from dreamcrafter.data.replay import replay_jit

    clips = out_dir.parent / "samples"
    clips.mkdir(exist_ok=True)
    picks = {}
    for i in range(len(shards[0]["length"])):
        e = episode(shards[0], i)
        key = (POLICY_NAMES[int(e["policy"])], SCENARIOS[int(e["scenario"])])
        if key not in picks and e["length"] >= 60:
            picks[key] = e
    for (pol, sc), e in list(picks.items())[:12]:
        T = int(min(e["length"], 300))
        padded = np.zeros(300, np.int32)
        padded[:T] = e["actions"][:T]
        fr = np.asarray(jax.device_get(replay_jit(e["world_keys"], e["episode_keys"], jnp.asarray(padded),
                                                  int(e["scenario"]))["frame"]))[:T + 1]
        gif = clips / f"{pol}_{sc}.gif"
        imageio.mimsave(gif, list(fr.repeat(4, 1).repeat(4, 2)), duration=0.08, loop=0)
        api.upload_file(path_or_fileobj=str(gif), path_in_repo=f"{version}/samples/{gif.name}", repo_id=HF_DATA,
                        repo_type="dataset")
    print(f"sample clips: {len(picks)} uploaded to {HF_DATA}/{version}/samples/", flush=True)

    # --- dataset card
    card = f"""---
license: mit
pretty_name: Dream Crafter gameplay ({version})
tags: [craftax, crafter, world-model, reinforcement-learning]
---
# Dream Crafter gameplay dataset ({version})

Craftax-Classic (craftax {versions["craftax"]}) episodes for training a pixel world model.
**Stored compactly:** per episode the world key, episode key, scenario id, policy settings and the action sequence.
Frames (63x63 RGB) and labels are regenerated exactly with `dreamcrafter.data.replay` (step t uses
`fold_in(episode_key, t)`; scenario edits use `fold_in(episode_key, 2**31-1)`). Rendering is bit-exact on the same
device type; CPU and GPU agree exactly on game state but differ at float rounding in light level and night shading,
so training frames are rendered on GPU.

- Episodes: {stats["episodes"]:,} | steps: {stats["steps"]:,} | shards: {shard} x {episodes_per_shard} episodes
- Every episode was replayed after recording and matched exactly (rolling fingerprint of player position, facing,
  inventory and vitals at every step, plus length, termination, return, achievements, final position).
- Policies: PPO expert `{policy}` with eps-random noise {list(mix.expert_eps)}, uniform random, human-like (sticky + idle).
- Steps by policy: {stats["steps_by_policy"]}
- Scenarios (rare-event starts, episodes): {stats["episodes_by_scenario"]}
- Dream controls (actions 17 make_night, 18 spawn_zombie, 19 drop_diamond): {stats["control_events"]:,} events.
- Max episode length {max_steps} (the game's own limit). {"World keys come from a family disjoint from the evaluation worlds." if worlds == "dataset" else "**Evaluation set:** these episodes use the held-out evaluation worlds; never train on them."}
- Recorded with dream-crafter commit `{git_commit}` on {meta_common["device"]}.

Shard format: see `dreamcrafter/data/dataset.py`. Statistics: `{version}/stats.json`. Samples: `{version}/samples/`.
"""
    (out_dir.parent / "README.md").write_text(card)
    api.upload_file(path_or_fileobj=str(out_dir.parent / "README.md"), path_in_repo="README.md", repo_id=HF_DATA,
                    repo_type="dataset")
    print("dataset card uploaded", flush=True)
    return stats
