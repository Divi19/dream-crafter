# Status

_Last updated: 2026-11-20_

**Current step:** 1 + 2. The 1B expert (`ppo_1B_s0`, L4) is training; when it ends, Colab automatically records the v0 dataset (5M steps) with it, uploads, and releases the GPU.

## Done
- Step 0: setup + T4 benchmark (`reports/00_setup.ipynb`), merged.
- Step 1 code + 100M test run (`reports/01_expert.ipynb`, branch `step1/expert-ppo`): held-out score ~60%, iron pickaxe 42-47%.
- Step 2 code (branch `step2/recorder`):
  - exact replay from (world key, episode key, scenario, actions); CPU and GPU agree exactly on game state, but frames differ at float rounding (light level / night shading), so training frames are rendered on GPU;
  - dream controls (make night, spawn zombie, drop diamond) and 8 rare-event start scenarios;
  - policies (noisy expert, random, human-like), batched recorder, per-step trajectory fingerprint + batched replay verifier (catches tampered actions);
  - dataset shards (keys + actions only, ~2 bytes/step), recording notebook, dry run on Colab: 768/768 episodes verified;
  - fixed-tick human play recorder `scripts/play_and_record.py`.

## Running
- `ppo_1B_s0` on L4 (~141k steps/s), then chained v0 dataset recording, then GPU release. Keep the Colab tab open.

## Waiting on the user
- Human play sessions with `scripts/play_and_record.py` (you and friends), when ready.
- Whether to delete the `dryrun/` test folder in the HF data repo.
- Confirm Colab compute-unit expiry date. Optional: W&B yes/no.

## Latest results
- Expert 1B run, held-out evals: 102M score 63.3% (iron pickaxe 46%), 203M 70.2% (53%), 305M 74.7% (59%, diamond 7%).
- L4 vs T4 for PPO: ~141k vs ~44-49k steps/s.
- Compute used so far: ~4-5 units (estimate).
