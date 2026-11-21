# Status

_Last updated: 2026-11-20_

**Current step:** 1, expert player. 100M-step test done (branch `step1/expert-ppo`); full run waiting for approval.

## Done
- Step 0: setup + T4 benchmark (`reports/00_setup.ipynb`), merged.
- Step 1 code: resumable PPO trainer, held-out evaluation, HF Hub mirroring, Colab launcher that uploads the executed notebook and releases the GPU when a run ends.
- Step 1 test run `ppo_100M_s0` (`reports/01_expert.ipynb`): held-out Crafter score ~60%, iron pickaxe 42-47%, diamond 0-1%. Resume after a dead session verified.

## Running
- Nothing. GPU released.

## Waiting on the user
- Approve the full expert run (see chat).
- Confirm Colab compute-unit expiry date.
- Optional: W&B (`WANDB_API_KEY`) yes/no.

## Latest results
- Expert @98M steps (256 held-out worlds): score 59.5%, stone pickaxe 94%, collect iron 76%, iron pickaxe 42%, iron sword 40%, diamond 0%, eat plant 2%; mean episode ~450 steps (agent usually dies early).
- PPO speed on T4: ~44-49k steps/s.
- Compute used so far: ~2.5-3.5 units (estimate).
