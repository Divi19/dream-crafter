"""Step 7b job 67: the full 1M-step Dyna run (seed 0) with pilot 6's settings (entropy 0.05 on imagined updates).
Resumable: every ~20 min it checkpoints the policy, optimiser, dream, scoreboard and the newest 16k replay frames to
07_proof/07b/dyna6_1m_s0/checkpoint.pt; a restarted worker reruns this job (no done marker yet) and it resumes there."""
import torch

from dreamcrafter.agents.dyna import Dyna, DynaConfig
from dreamcrafter.agents.jobs import AREA, HF_RUNS, Log, chosen_sampler_steps, mark_done, token, upload_file, upload_json
from dreamcrafter.agents.ppo_rnn import PPOConfig, evaluate_recurrent, scores, train

RUN = "07b/dyna6_1m_s0"
log = Log("67_dyna6_1m")
steps = chosen_sampler_steps(log)
cfg = PPOConfig(total_steps=1_000_000)
dyna = Dyna(DynaConfig(sampler_steps=steps, wm_updates=1000, wm_seconds=90, ac_updates=150, imag_seconds=120, imag_lr_scale=1.0, imag_ent_coef=0.05),
            n_env=cfg.n_env, total_steps=1_000_000, log=log)
resume = None
try:
    from huggingface_hub import hf_hub_download
    resume = torch.load(hf_hub_download(HF_RUNS, f"{AREA}/{RUN}/checkpoint.pt", repo_type="dataset", token=token()),
                        map_location="cuda", weights_only=False)
    dyna.load_state_dict(resume["dyna"])
except Exception as e:
    log(f"no checkpoint, starting fresh ({type(e).__name__})")
    resume = None


def checkpoint(sd):
    torch.save({**sd, "dyna": dyna.state_dict()}, "/content/dyna6_1m_ck.pt")
    upload_file("/content/dyna6_1m_ck.pt", f"{RUN}/checkpoint.pt"); log.flush()


out = train(cfg, seed=0, log=log, imagine=dyna, on_step=dyna.on_step, checkpoint=checkpoint, resume=resume)
torch.save(out["net"].state_dict(), "/content/dyna6_1m.pt"); upload_file("/content/dyna6_1m.pt", f"{RUN}/policy.pt")
torch.save({"den": dyna.den.state_dict(), "sb": dyna.sb.state_dict()}, "/content/dyna6_1m_dream.pt")
upload_file("/content/dyna6_1m_dream.pt", f"{RUN}/dream.pt")
tp = out["train_protocol"]
log(f"training-episode protocol ({tp['episodes']} episodes): score {tp['score']:.2f} reward {tp['reward_pct']:.2f}%")
ev = evaluate_recurrent(out["net"], n_episodes=256, seed=0, log=log)
log(f"Dyna 1M (pilot 6 settings): held-out 256 episodes: score {ev['score']:.2f} reward {ev['reward_pct']:.2f}% | "
    f"imagined frames {dyna.imagined:,} | dream steps {dyna.wm_steps:,}")
upload_json({"run": RUN, "sampler_steps": steps, "history": out["history"], "minutes": out["minutes"], "train_protocol": tp,
             "train_last_200": scores(out["episodes"][-200:]), "held_out": ev,
             "imagined_frames": dyna.imagined, "wm_steps": dyna.wm_steps}, f"{RUN}/results.json")
log.flush()
mark_done("67_dyna6_1m")
