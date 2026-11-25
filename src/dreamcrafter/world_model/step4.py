"""Step 4 pipeline, one function per Colab cell. Results go to the private HF runs repo, 04_dream/<run>/.

    cache = prepare_cache(max_frames=1_500_000)                   # dataset v0 -> /content/cache (local disk)
    referee, shards_eval = load_referee_and_eval()
    train(run="dream_v1", steps=60_000, cache=cache, referee=referee, shards_eval=shards_eval, eval_every=10_000)
    final_eval("dream_v1", den, sb, referee, shards_eval)        # full suite incl. 1000-step dreams + clips
"""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import time

import numpy as np
import torch

HF_RUNS = "Divi19/dream-crafter-runs"
WORK = pathlib.Path("/content/runs/04_dream")
CACHE = pathlib.Path("/content/cache/v0")


def _folder(run: str) -> str:
    """Hub folder of a run: "dream_v3" -> "04_dream/dream_v3"; "06_memory/mem_v1" stays as it is."""
    return run if "/" in run else f"04_dream/{run}"


def _token():
    return os.environ["HF_WRITE_TOKEN"]


def prepare_cache(max_frames: int = 1_500_000, out: pathlib.Path = CACHE, seed: int = 0) -> pathlib.Path:
    from dreamcrafter.data.cache import build_cache
    from dreamcrafter.evals.step3 import load_shards

    free = shutil.disk_usage("/content").free / 1e9
    need = max_frames * 63 * 63 * 3 / 1e9 * 1.05
    print(f"disk free {free:.0f} GB, cache needs ~{need:.0f} GB", flush=True)
    if need > free - 10:
        raise RuntimeError("not enough local disk for the cache; lower max_frames")
    if (out / "meta.json").exists():
        meta = json.loads((out / "meta.json").read_text())
        print(f"cache already built: {meta['n_frames']:,} frames", flush=True)
        return out
    build_cache(load_shards("v0"), out, max_frames=max_frames, seed=seed, log=lambda m: print(m, flush=True))
    return out


def load_referee_and_eval(run: str = "referee_v1"):
    from huggingface_hub import hf_hub_download

    from dreamcrafter.evals.step3 import load_shards
    from dreamcrafter.referee.train import load_referee

    p = hf_hub_download(HF_RUNS, f"03_referee/{run}/referee.pt", repo_type="dataset", token=_token())
    return load_referee(p, device="cuda"), load_shards("eval-v0")


def make_cases(shards_eval, context: int = 4, horizon: int = 100, n_episodes: int = 32, worlds_per: int = 4,
               per_action: int = 8):
    from dreamcrafter.evals.cases import action_cases, episode_cases, out_and_back_cases

    return {"out_and_back": out_and_back_cases(context, worlds_per=worlds_per),
            "episodes": episode_cases(shards_eval[0], context, horizon=horizon, n=n_episodes),
            "actions": action_cases(shards_eval[0], context, per_action=per_action)}


def summarize(r: dict) -> str:
    h = r["long_dream"]["horizon"]
    return (f"out&back {r['out_and_back']['static_tile_acc']:.3f} | "
            + " | ".join(f"h{k}: tiles {v['static_tile_acc']:.3f} inv {v['inventory_exact']:.2f}" for k, v in h.items())
            + f" | fake diamonds/1k {r['long_dream']['made_up_diamond_tiles_per_1k']:.1f}"
            + f" | actions {r['action_response']['all_correct']:.3f}")


@torch.no_grad()
def one_step_mae(den, case, steps: int = 3) -> float:
    """Mean absolute pixel error (0-255, map rows) of one-step predictions from real context frames.
    The cheapest health check of the denoiser: a frozen copy of the last frame scores ~10-20."""
    from dreamcrafter.world_model.dream import to_model, to_u8
    from dreamcrafter.world_model.model import sample_next

    K = 4
    real = case["real"]
    n = len(real["frame"])
    st = torch.as_tensor(np.concatenate([real["vitals"][:, K - 1], real["inventory"][:, K - 1]], -1).clip(0, 9), device="cuda").long()
    frames = to_model(real["frame"][:, :K].copy(), "cuda")                      # [n, K, 3, 63, 63]
    Kd = den.cfg.context
    if Kd > K:                                                                  # long context: pad with the first frame
        frames = torch.cat([frames[:, :1].expand(-1, Kd - K, -1, -1, -1), frames], 1)
    ctx = frames.reshape(n, 3 * Kd, 63, 63)
    if den.cfg.memory:                                                          # map memory at the TRUE next position
        from dreamcrafter.world_model.memory import MapMemory
        pos = torch.as_tensor(np.array(real["position"]), device="cuda").long()
        mem = MapMemory(n, "cuda", mode=den.cfg.mem_mode)
        for j in range(K):
            mem.write(frames[:, Kd - K + j], pos[:, j])
        ctx = torch.cat([mem.read(pos[:, K]), ctx], 1)
    act = torch.as_tensor(case["actions"][:, :K], device="cuda").long()
    pred = to_u8(sample_next(den.eval(), ctx, act, st, steps=steps))
    den.train()
    return float(np.abs(pred[:, :49].astype(int) - real["frame"][:, K, :49].astype(int)).mean())


def side_by_side_gif(dream_frames: np.ndarray, real_frames: np.ndarray, path: pathlib.Path, scale: int = 4, fps: int = 8):
    """Dream (left) next to the real game (right) for the same actions."""
    import imageio.v2 as imageio

    T = min(len(dream_frames), len(real_frames))
    gap = np.full((63, 3, 3), 255, np.uint8)
    frames = [np.concatenate([dream_frames[t], gap, real_frames[t]], 1).repeat(scale, 0).repeat(scale, 1) for t in range(T)]
    imageio.mimsave(path, frames, duration=1 / fps, loop=0)
    return path


class StopRun(RuntimeError):
    """Raised by a stop rule; the run ends and the cell's `finally:` releases the GPU."""


def check_stop_rules(history: list[dict], step: int, max_one_step: float = 8.0, min_step: int = 10_000,
                     z: float = 2.0, min_drop: float = 0.01) -> str | None:
    """Auto stop rules for long runs. history: one dict per eval so far (newest last), each with
    one_step_mae, "tiles" (cold-start long-dream static-tile accuracy at horizon 100) and optionally
    "tiles_se" (its standard error over episodes).
      1. one-step error above `max_one_step` at any eval from `min_step` on (the old model sat at ~28);
      2. long-dream accuracy falling at two evals in a row (dream_v0's collapse), where a fall only counts
         if it is larger than `z` standard errors of the difference (so case-sampling noise can't trigger
         it) and larger than `min_drop`."""
    cur = history[-1]
    if step >= min_step and cur["one_step_mae"] > max_one_step:
        return f"one-step error {cur['one_step_mae']:.1f} > {max_one_step} at step {step}"

    def fell(a, b):
        noise = z * (a.get("tiles_se", 0.0) ** 2 + b.get("tiles_se", 0.0) ** 2) ** 0.5
        return a["tiles"] - b["tiles"] > max(min_drop, noise)

    if len(history) >= 3 and fell(history[-3], history[-2]) and fell(history[-2], history[-1]):
        acc = [h["tiles"] for h in history[-3:]]
        return f"long-dream tile accuracy fell twice in a row (beyond noise): {acc[0]:.3f} -> {acc[1]:.3f} -> {acc[2]:.3f}"
    return None


def train(run: str, steps: int, cache: pathlib.Path, referee, shards_eval, batch: int = 32, ar_steps: int = 4,
          eval_every: int = 5000, dcfg=None, amp: str = "bf16", stop_rules: bool = True, init_from: tuple | None = None,
          event_frac: float = 0.0, lr: float = 1e-4, warmup: int = 500, skills: bool = True, prefix: int = 0,
          area: str = "04_dream"):
    """init_from=(run, step): start from those saved weights (a fine-tune); event_frac: share of each batch
    drawn from event clips (chop, table, pickaxe, ...), see data/cache.py. skills: also run a light skill check
    (evals/skills.py, cold start, 24 cases per event) at every evaluation, so a run shows whether it keeps them.
    prefix: frames before each clip's context that only feed the map memory (Step 6). area: the Hub folder
    (04_dream, 06_memory); init_from may name a run in another area as "area/run"."""
    from dreamcrafter.evals.suite import run_suite
    from dreamcrafter.hub import HubMirror
    from dreamcrafter.world_model.dream import DreamModel
    from dreamcrafter.world_model.model import DreamConfig
    from dreamcrafter.world_model.train import TrainConfig, train_dream

    # default: the residual dream (diffuses the change from the last frame), which fixed dream_v0
    dcfg = dcfg or DreamConfig(residual=True, sigma_offset_noise=0.0)
    history = []
    run_dir = WORK.parent / area / run
    mirror = HubMirror(HF_RUNS, f"{area}/{run}", run_dir, token=_token(), log=lambda m: print(m, flush=True))
    # resume: pull the newest checkpoint + logs from the Hub if this machine has none
    if not (run_dir / "checkpoint.pt").exists():
        files = mirror.list_remote()
        from huggingface_hub import hf_hub_download
        for f in files:
            if f.endswith(("/checkpoint.pt", "/config.json", "/metrics.jsonl", "/train.log")):
                local = run_dir / f[len(f"{area}/{run}/"):]
                local.parent.mkdir(parents=True, exist_ok=True)
                local.write_bytes(pathlib.Path(hf_hub_download(HF_RUNS, f, repo_type="dataset", token=_token())).read_bytes())
        if (run_dir / "checkpoint.pt").exists():
            print("hub: resuming from the uploaded checkpoint", flush=True)
    cases = make_cases(shards_eval)
    skill_cases = {}
    run_dir.mkdir(parents=True, exist_ok=True)
    log_file = open(run_dir / "train.log", "a")

    def log(m):
        line = f"[{time.strftime('%H:%M:%S')}] {m}"
        print(line, flush=True)
        if log_file:
            log_file.write(line + "\n"); log_file.flush()

    def eval_fn(den, sb, step):
        t0 = time.time()
        res = {"one_step_mae": one_step_mae(den, cases["episodes"])}
        log(f"eval @ {step} one-step pixel error (map rows, 0-255): {res['one_step_mae']:.1f}")
        for name, dm in [("cold", DreamModel(den, sb, steps=3)), ("warm", DreamModel(den, sb, steps=3, warm_start=1.0))]:
            res[name] = run_suite(dm, referee, cases, device="cuda")
            log(f"eval @ {step} [{name} start] {summarize(res[name])}")
        if skills:
            try:                               # a reporting extra: never let it end the run
                from dreamcrafter.evals.skills import build_skill_cases, score_event
                if "cases" not in skill_cases:     # built once per run (~1.5 min of real-game rendering)
                    skill_cases["cases"] = build_skill_cases(shards_eval[0], n_episodes=48, per_event=24, log=log)
                dm = DreamModel(den, sb, steps=3)
                res["skills"] = {k: score_event(k, dm, referee, c, "cuda") for k, c in skill_cases["cases"].items()}
                log(f"eval @ {step} [skills, cold] " + " | ".join(f"{k} {v['pass']:.2f}" for k, v in res["skills"].items()))
            except Exception as e:
                log(f"eval @ {step} skill check skipped: {e!r}")
        # a short side-by-side clip (dream vs real) from the first long-dream case
        try:                                   # a reporting extra: never let it end the run
            ec = cases["episodes"]
            dream, _ = DreamModel(den, sb, steps=3).dream(ec["real"]["frame"][:1, :4],
                                                          np.concatenate([ec["real"]["vitals"][:1, 3], ec["real"]["inventory"][:1, 3]], -1).clip(0, 9),
                                                          ec["actions"][:1], ctx_pos=ec["real"]["position"][:1, :4])
            gif = side_by_side_gif(dream[0], ec["real"]["frame"][0, 4:], run_dir / f"clip_{step}.gif")
            mirror.upload([gif])
        except Exception as e:
            log(f"eval @ {step} clip skipped: {e!r}")
        log(f"eval took {time.time() - t0:.0f}s")
        h100 = res["cold"]["long_dream"]["horizon"][100]
        history.append({"one_step_mae": res["one_step_mae"], "tiles": h100["static_tile_acc"],
                        "tiles_se": h100.get("static_tile_acc_se", 0.0)})
        why = check_stop_rules(history, step) if stop_rules else None
        if why:
            (run_dir / f"eval_{step}.json").write_text(json.dumps(res, indent=1, default=float))
            mirror.upload([run_dir / f"eval_{step}.json", run_dir / "train.log"])
            log(f"STOP RULE: {why}")
            raise StopRun(why)
        return res

    init = ""
    if init_from:
        from huggingface_hub import hf_hub_download
        src = init_from[0] if "/" in init_from[0] else f"04_dream/{init_from[0]}"
        init = hf_hub_download(HF_RUNS, f"{src}/weights_{init_from[1]}.pt", repo_type="dataset", token=_token())
    tc = TrainConfig(run=run, steps=steps, batch=batch, ar_steps=ar_steps, eval_every=eval_every, amp=amp,
                     event_frac=event_frac, init_weights=init, lr=lr, warmup=warmup, prefix=prefix)
    return train_dream(tc, cache, run_dir, dcfg=dcfg, eval_fn=eval_fn, on_save=lambda p: mirror.upload(p), log=log)


def load_weights(run: str, step: int, device: str = "cuda"):
    """Denoiser + scoreboard from the saved 04_dream/<run>/weights_<step>.pt on the Hub."""
    from huggingface_hub import hf_hub_download

    from dreamcrafter.world_model.model import DreamConfig, DreamDenoiser
    from dreamcrafter.world_model.scoreboard import Scoreboard, load_scoreboard

    st = torch.load(hf_hub_download(HF_RUNS, f"{_folder(run)}/weights_{step}.pt", repo_type="dataset", token=_token()),
                    map_location=device)
    dcfg = DreamConfig(**st["config"]["dream"])
    den, sb = DreamDenoiser(dcfg).to(device), Scoreboard(min(dcfg.context, 4), dcfg.num_actions).to(device)
    den.load_state_dict(st["den"]); load_scoreboard(sb, st["sb"])
    return den.eval(), sb.eval()


def final_eval(run: str, den, sb, referee, shards_eval, n_episodes: int = 32, weights_step: int | None = None):
    """Full suite with 1000-step dreams (cold and warm start) + several side-by-side clips."""
    from dreamcrafter.evals.suite import run_suite
    from dreamcrafter.hub import HubMirror
    from dreamcrafter.world_model.dream import DreamModel

    run_dir = WORK.parent / _folder(run)
    mirror = HubMirror(HF_RUNS, _folder(run), run_dir, token=_token())
    cases = make_cases(shards_eval, horizon=1000, n_episodes=n_episodes, worlds_per=8, per_action=16)
    run_dir.mkdir(parents=True, exist_ok=True)
    res = {}
    for name, dm in [("cold", DreamModel(den, sb, steps=3)), ("warm", DreamModel(den, sb, steps=3, warm_start=1.0))]:
        t0 = time.time()
        res[name] = run_suite(dm, referee, cases, device="cuda")
        print(f"final [{name} start] {summarize(res[name])} ({time.time() - t0:.0f}s)", flush=True)
    res["weights_step"] = weights_step
    out = run_dir / "final_eval.json"
    out.write_text(json.dumps(res, indent=1, default=float))
    ec, gifs = cases["episodes"], []
    st = np.concatenate([ec["real"]["vitals"][:4, 3], ec["real"]["inventory"][:4, 3]], -1).clip(0, 9)
    dream, _ = DreamModel(den, sb, steps=3).dream(ec["real"]["frame"][:4, :4], st, ec["actions"][:4, :300 + 3],
                                                  ctx_pos=ec["real"]["position"][:4, :4])
    for i in range(4):
        gifs.append(side_by_side_gif(dream[i], ec["real"]["frame"][i, 4:], run_dir / f"final_clip_{i}.gif"))
    mirror.upload([out, *gifs])
    return res


def pick_checkpoints(files: list[str], targets: list[int]) -> dict[int, str]:
    """For each target step, the saved weights file whose step is closest to it at or below the target
    (weights are saved every ~15 min, not at the eval steps)."""
    steps = {int(f.rsplit("weights_", 1)[1].split(".")[0]): f for f in files if "/weights_" in f and f.endswith(".pt")}
    out = {}
    for t in targets:
        below = [s for s in steps if s <= t]
        if below:
            out[max(below)] = steps[max(below)]
    return out


def recheck_checkpoints(run: str, referee, shards_eval, targets=(10_000, 20_000, 30_000, 40_000), n_episodes: int = 64):
    """Re-test saved weights on more long-dream episodes (with standard errors), to tell a real decline from
    case-sampling noise. Writes 04_dream/<run>/recheck.json."""
    from dreamcrafter.evals.suite import run_suite
    from dreamcrafter.hub import HubMirror
    from dreamcrafter.world_model.dream import DreamModel

    run_dir = WORK.parent / _folder(run)
    run_dir.mkdir(parents=True, exist_ok=True)
    mirror = HubMirror(HF_RUNS, _folder(run), run_dir, token=_token())
    picked = pick_checkpoints(mirror.list_remote(), list(targets))
    print(f"checkpoints: {sorted(picked)}", flush=True)
    cases = make_cases(shards_eval, n_episodes=n_episodes)
    out = {"n_episodes": len(cases["episodes"]["episode_index"]), "results": {}}
    for step in sorted(picked):
        t0 = time.time()
        den, sb = load_weights(run, step)
        res = {"one_step_mae": one_step_mae(den, cases["episodes"])}
        for name, dm in [("cold", DreamModel(den, sb, steps=3)), ("warm", DreamModel(den, sb, steps=3, warm_start=1.0))]:
            res[name] = run_suite(dm, referee, cases, device="cuda")
            h = res[name]["long_dream"]["horizon"][100]
            print(f"step {step} [{name}] h100 tiles {h['static_tile_acc']:.3f} +- {h['static_tile_acc_se']:.3f} | "
                  f"{summarize(res[name])}", flush=True)
        print(f"step {step}: one-step error {res['one_step_mae']:.2f} ({time.time() - t0:.0f}s)", flush=True)
        out["results"][step] = res
        p = run_dir / "recheck.json"
        p.write_text(json.dumps(out, indent=1, default=float))
        mirror.upload([p])
    return out


def skill_check(run: str, step: int, referee, shards_eval, n_episodes: int = 96, per_event: int = 48):
    """Step 4 "done when" check (evals/skills.py): chop, place table, wooden pickaxe, walk, nightfall, found in
    real evaluation episodes and dreamed from just before they happen. Dream (cold + warm start) next to a frozen
    frame (must fail) and the real frames (must pass). One side-by-side clip per event.
    Writes 04_dream/<run>/skill_check_<step>.json + skill_<event>_<step>.gif."""
    from dreamcrafter.evals.models import CopyLast, Oracle
    from dreamcrafter.evals.skills import build_skill_cases, run_skill_check
    from dreamcrafter.hub import HubMirror
    from dreamcrafter.world_model.dream import DreamModel

    run_dir = WORK.parent / _folder(run)
    run_dir.mkdir(parents=True, exist_ok=True)
    mirror = HubMirror(HF_RUNS, _folder(run), run_dir, token=_token())
    den, sb = load_weights(run, step)
    t0 = time.time()
    cases = build_skill_cases(shards_eval[0], n_episodes=n_episodes, per_event=per_event,
                              log=lambda m: print(m, flush=True))
    print(f"cases built in {time.time() - t0:.0f}s", flush=True)
    models = {"real": Oracle(), "frozen": CopyLast(), "dream_cold": DreamModel(den, sb, steps=3),
              "dream_warm": DreamModel(den, sb, steps=3, warm_start=1.0)}
    res = run_skill_check(models, referee, cases, device="cuda", log=lambda m: print(m, flush=True))
    res["weights_step"] = step
    res["n_cases"] = {k: int(len(c["actions"])) for k, c in cases.items()}
    out = run_dir / f"skill_check_{step}.json"
    out.write_text(json.dumps(res, indent=1, default=float))
    gifs = []
    for k, c in cases.items():
        one = {**c, "actions": c["actions"][:1], "real": {kk: v[:1] for kk, v in c["real"].items()}}
        dream = models["dream_cold"].rollout(one["real"]["frame"][:, :4], one["actions"], one)
        gifs.append(side_by_side_gif(dream[0], one["real"]["frame"][0, 4:], run_dir / f"skill_{k}_{step}.gif", fps=4))
    mirror.upload([out, *gifs])
    return res


def diagnose_skills(run: str, step: int, referee, shards_eval, n_episodes: int = 96, per_event: int = 48):
    """Why are skill events missed (see skill_check)? One step from real frames on the same cases: scoreboard
    numbers vs drawn pixels vs the action's effect. Also prints the per-action one-step scores of the final
    evaluation. Writes 04_dream/<run>/skill_diagnosis_<step>.json."""
    from huggingface_hub import hf_hub_download

    from dreamcrafter.evals.skills import build_skill_cases, diagnose
    from dreamcrafter.hub import HubMirror

    run_dir = WORK.parent / _folder(run)
    run_dir.mkdir(parents=True, exist_ok=True)
    mirror = HubMirror(HF_RUNS, _folder(run), run_dir, token=_token())
    den, sb = load_weights(run, step)
    cases = build_skill_cases(shards_eval[0], n_episodes=n_episodes, per_event=per_event, log=lambda m: print(m, flush=True))
    res = {"weights_step": step, "one_step": diagnose(den, sb, referee, cases, log=lambda m: print(m, flush=True))}
    try:
        fe = json.loads(pathlib.Path(hf_hub_download(HF_RUNS, f"{_folder(run)}/final_eval.json", repo_type="dataset",
                                                     token=_token())).read_text())
        res["final_eval_per_action_cold"] = fe["cold"]["action_response"]["per_action"]
        print("final eval, one-step all-correct per action (cold):",
              json.dumps({k: round(v, 2) for k, v in res["final_eval_per_action_cold"].items()}), flush=True)
    except Exception as e:
        print("no final_eval per-action scores:", repr(e), flush=True)
    out = run_dir / f"skill_diagnosis_{step}.json"
    out.write_text(json.dumps(res, indent=1, default=float))
    mirror.upload([out])
    return res


def compare_mem_modes(run: str, step: int, referee, shards_eval, modes=("newest", "keep"), n_episodes: int = 32):
    """Same weights, different map-memory write rules (memory.py), cold start: out-and-back (8 worlds per walk
    length, the final-eval cases) and 100-step dreams. Writes <run>/mem_modes_<step>.json."""
    from dreamcrafter.evals.suite import run_suite
    from dreamcrafter.hub import HubMirror
    from dreamcrafter.world_model.dream import DreamModel

    den, sb = load_weights(run, step)
    run_dir = WORK.parent / _folder(run)
    run_dir.mkdir(parents=True, exist_ok=True)
    cases = make_cases(shards_eval, horizon=100, n_episodes=n_episodes, worlds_per=8)
    cases = {k: cases[k] for k in ("out_and_back", "episodes")}
    res = {"weights_step": step}
    for mode in modes:
        t0 = time.time()
        res[mode] = run_suite(DreamModel(den, sb, steps=3, mem_mode=mode), referee, cases, device="cuda")
        oab = res[mode]["out_and_back"]
        print(f"mem mode {mode}: out&back {oab['static_tile_acc']:.3f} by length "
              f"{ {k: round(v, 3) for k, v in oab['static_tile_acc_by_distance'].items()} } | h100 tiles "
              f"{res[mode]['long_dream']['horizon'][100]['static_tile_acc']:.3f} ({time.time() - t0:.0f}s)", flush=True)
    out = run_dir / f"mem_modes_{step}.json"
    out.write_text(json.dumps(res, indent=1, default=float))
    HubMirror(HF_RUNS, _folder(run), run_dir, token=_token()).upload([out])
    return res
