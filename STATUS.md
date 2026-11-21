# Status

_Last updated: 2026-11-20_

**Current step:** Steps 1-3 done and merged. Next: Step 4 (first dream: baseline world model + scoreboard), waiting for plan approval.

## Done
- Step 0: setup + T4 benchmark (`reports/00_setup.ipynb`).
- Step 1: PPO expert (`reports/01_expert.ipynb`): held-out Crafter score 88%, iron pickaxe 82-86%, diamond 33-35%.
- Step 2: dataset v0 (`reports/02_dataset.ipynb`): 5.02M steps, 19,456 episodes, all replay-verified.
- Step 3: referee + tests (`reports/03_referee.ipynb`):
  - evaluation set `eval-v0` on held-out worlds (570k steps, 2,048 episodes);
  - referee v1: 99.64% held-out tile accuracy (99.98% day, 99.12% night), inventory 99.96% per item, vitals 100%;
  - tests (out-and-back, long dream 10/100/1000, action response, inventory, made-up diamonds) score ~1.0 on the real game and catch every deliberate defect.
- GPU frame loader (`dreamcrafter.data.frames`) ready for world-model training.

## Running
- Nothing. GPU released.

## Waiting on the user
- Approve the Step 4 plan.
- Human play sessions with `scripts/play_and_record.py`, whenever convenient (for dataset v1).
- Whether to delete the `dryrun/` test folder in the HF data repo.
- Confirm Colab compute-unit expiry date. Optional: W&B yes/no.

## Latest results
- Referee v1 (held-out): tiles 99.64%, creatures 98.6% recall / 0.005% false alarms, inventory exact 99.53% per frame.
- Tests on the real game: out-and-back 1.000, terrain@1000 1.000, inventory@1000 1.00, action response 0.994.
- Compute used so far: ~11.5-14.5 units (estimate).
