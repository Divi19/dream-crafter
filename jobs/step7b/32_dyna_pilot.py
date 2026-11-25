"""Step 7b job 32: third Dyna pilot, 400k environment steps, seed 0, against the model-free run (job 20c: score 8.70 /
reward 31.9% at 415k). Pilots 1-2 (jobs 30, 31) collapsed after imagination started (entropy -> 0.1-0.3). Changes:
dream trained on cheaper clips (2 predicted steps, 4 memory frames) with 90 s per iteration, imagination only after 200k
steps AND 10k dream steps, imagined advantages at the real-advantage scale, 0.3x learning rate, KL early stop measured
after each imagined update, scoreboard weight 1, cleaned imagined rewards."""
import torch

from dreamcrafter.agents.dyna import Dyna, DynaConfig
from dreamcrafter.agents.jobs import Log, chosen_sampler_steps, mark_done, upload_file, upload_json
from dreamcrafter.agents.ppo_rnn import PPOConfig, evaluate_recurrent, scores, train

RUN = "07b/dyna_pilot3_s0"
log = Log("32_dyna_pilot")
steps = chosen_sampler_steps(log)
cfg = PPOConfig(total_steps=400_000)
dyna = Dyna(DynaConfig(sampler_steps=steps, wm_updates=1000, wm_seconds=90, ac_updates=30, imag_seconds=45),
            n_env=cfg.n_env, total_steps=1_000_000, log=log)      # anneal as if the run were 1M long
out = train(cfg, seed=0, log=log, imagine=dyna, on_step=dyna.on_step)
torch.save(out["net"].state_dict(), "/content/dyna_pilot3.pt"); upload_file("/content/dyna_pilot3.pt", f"{RUN}/policy.pt")
torch.save({"den": dyna.den.state_dict(), "sb": dyna.sb.state_dict()}, "/content/dyna_pilot3_dream.pt")
upload_file("/content/dyna_pilot3_dream.pt", f"{RUN}/dream.pt")
ev = evaluate_recurrent(out["net"], n_episodes=128, seed=0, log=log)
log(f"pilot 3 @400k: last-200 training episodes score {scores(out['episodes'][-200:]).get('score', 0):.2f} | held-out 128: "
    f"score {ev['score']:.2f} reward {ev['reward_pct']:.2f}% | imagined frames {dyna.imagined:,} | dream steps {dyna.wm_steps:,}")
upload_json({"run": RUN, "sampler_steps": steps, "history": out["history"], "minutes": out["minutes"],
             "train_last_200": scores(out["episodes"][-200:]), "held_out_128": ev,
             "imagined_frames": dyna.imagined, "wm_steps": dyna.wm_steps}, f"{RUN}/results.json")
log.flush()
mark_done("32_dyna_pilot")
