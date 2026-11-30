"""Step 7b job 62 (seed 2 of 3 for the C1 table): recurrent PPO on Craftax-Classic pixels, 1M environment steps, seed 2 (Dedieu et al.'s best model-free
agent: reward 55.49 / score 16.77). Reports the training-episode protocol and a 256-episode held-out evaluation.
Checkpoints to 07_proof/07b/mfrl_s2/ and resumes from there."""
import io

import torch

from dreamcrafter.agents.jobs import AREA, HF_RUNS, Log, mark_done, token, upload_file, upload_json
from dreamcrafter.agents.ppo_rnn import PPOConfig, evaluate_recurrent, train

RUN, SEED = "07b/mfrl_s2", 2
log = Log("62_mfrl_s2")
resume = None
try:
    from huggingface_hub import hf_hub_download
    resume = torch.load(hf_hub_download(HF_RUNS, f"{AREA}/{RUN}/checkpoint.pt", repo_type="dataset", token=token()),
                        map_location="cuda", weights_only=False)
except Exception:
    pass


def checkpoint(sd):
    torch.save(sd, "/content/mfrl_s2_ck.pt"); upload_file("/content/mfrl_s2_ck.pt", f"{RUN}/checkpoint.pt"); log.flush()


out = train(PPOConfig(), SEED, log=log, checkpoint=checkpoint, resume=resume)
torch.save(out["net"].state_dict(), "/content/mfrl_s2.pt"); upload_file("/content/mfrl_s2.pt", f"{RUN}/policy.pt")
tp = out["train_protocol"]
log(f"training-episode protocol ({tp['episodes']} episodes): score {tp['score']:.2f} reward {tp['reward_pct']:.2f}%")
ev = evaluate_recurrent(out["net"], n_episodes=256, seed=SEED, log=log)
log(f"held-out 256 episodes: score {ev['score']:.2f} reward {ev['reward_pct']:.2f}% return {ev['return_mean']:.2f} length {ev['length_mean']:.0f}")
upload_json({"run": RUN, "seed": SEED, "config": out["config"], "minutes": out["minutes"], "train_protocol": tp,
             "train_protocol_last_200": __import__("dreamcrafter.agents.ppo_rnn", fromlist=["scores"]).scores(out["episodes"][-200:]),
             "held_out": ev, "history": out["history"]}, f"{RUN}/results.json")
log.flush()
mark_done("62_mfrl_s2")
