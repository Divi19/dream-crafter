"""Step 7b job 34: fifth Dyna pilot, between pilots 3 and 4. Pilot 3 (0.3x lr, 45 s, ~14 imagined updates) was stable but
the dream barely moved the policy (8.35 vs model-free 8.70 at 400k). Pilot 4 (1.0x lr, 120 s, ~35 updates) drove entropy
1.67 -> 0.77 and score 7.5 -> 4.3 by 276k, so it was stopped. Here: 0.5x lr, 90 s per iteration."""
import torch

from dreamcrafter.agents.dyna import Dyna, DynaConfig
from dreamcrafter.agents.jobs import Log, chosen_sampler_steps, mark_done, upload_file, upload_json
from dreamcrafter.agents.ppo_rnn import PPOConfig, evaluate_recurrent, scores, train

RUN = "07b/dyna_pilot5_s0"
log = Log("34_dyna_pilot5")
steps = chosen_sampler_steps(log)
cfg = PPOConfig(total_steps=400_000)
dyna = Dyna(DynaConfig(sampler_steps=steps, wm_updates=1000, wm_seconds=90, ac_updates=150, imag_seconds=90, imag_lr_scale=0.5),
            n_env=cfg.n_env, total_steps=1_000_000, log=log)      # anneal as if the run were 1M long
out = train(cfg, seed=0, log=log, imagine=dyna, on_step=dyna.on_step)
torch.save(out["net"].state_dict(), "/content/dyna_pilot5.pt"); upload_file("/content/dyna_pilot5.pt", f"{RUN}/policy.pt")
torch.save({"den": dyna.den.state_dict(), "sb": dyna.sb.state_dict()}, "/content/dyna_pilot5_dream.pt")
upload_file("/content/dyna_pilot5_dream.pt", f"{RUN}/dream.pt")
ev = evaluate_recurrent(out["net"], n_episodes=128, seed=0, log=log)
log(f"pilot 5 @400k: last-200 training episodes score {scores(out['episodes'][-200:]).get('score', 0):.2f} | held-out 128: "
    f"score {ev['score']:.2f} reward {ev['reward_pct']:.2f}% | imagined frames {dyna.imagined:,} | dream steps {dyna.wm_steps:,}")
upload_json({"run": RUN, "sampler_steps": steps, "history": out["history"], "minutes": out["minutes"],
             "train_last_200": scores(out["episodes"][-200:]), "held_out_128": ev,
             "imagined_frames": dyna.imagined, "wm_steps": dyna.wm_steps}, f"{RUN}/results.json")
log.flush()
mark_done("34_dyna_pilot5")
