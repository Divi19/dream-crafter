# Status

_Last updated: 2026-11-20_

**Current step:** Steps 1 and 2 done and merged. Next: Step 3 (referee + evaluation tests), waiting for plan approval.

## Done
- Step 0: setup + T4 benchmark (`reports/00_setup.ipynb`).
- Step 1: PPO expert (`reports/01_expert.ipynb`). 1B-step run `ppo_1B_s0` on an L4: held-out Crafter score 88% (914M) / 87.5% (1B), iron pickaxe 82-86%, iron sword 94%, diamond 33-35%.
- Step 2: dataset v0 (`reports/02_dataset.ipynb`): 5.02M steps, 19,456 episodes, all replay-verified; stored as keys + actions in the private HF dataset `Divi19/dream-crafter-data`. Dream controls, 8 scenarios, noisy expert / random / human-like play. Human play recorder ready (`scripts/play_and_record.py`).
- Colab now runs through visible notebook cells (`notebooks/colab/runner_cells.py`); the hidden background setup was dropped after an idle-timeout disconnect.

## Running
- Nothing. GPU released.

## Waiting on the user
- Approve the Step 3 plan.
- Human play sessions (you and friends) with `scripts/play_and_record.py`, whenever convenient (for dataset v1).
- Whether to delete the `dryrun/` test folder in the HF data repo.
- Confirm Colab compute-unit expiry date. Optional: W&B yes/no.

## Latest results
- Expert evals: 102M 63.3%, 406M 76.8%, 711M 84.9%, 914M 88.1%, 999M 87.5%.
- Dataset v0 steps: expert 66%, human-like 22%, random 13%; scenarios 24%; 32,662 dream-control events; median episode 162 steps, all episodes end in death.
- Compute used so far: ~8-11 units (estimate).
