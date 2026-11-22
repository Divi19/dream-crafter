# Status

_Last updated: 2026-11-23_

**Current step:** 4 (first dream). Not done yet: short dreams and most skills work, long dreams drift. Branch `step4/dream` (not merged). Report: `reports/04_dream.ipynb`.

## Done
- Steps 0-3 merged (expert 88% held-out score, dataset v0 5.02M steps, referee v1 99.64% tiles, tests validated).
- Step 4:
  - dream_v0 collapsed; precision ruled out; the **residual dream** (diffuse only the change from the last frame, no offset noise) fixed it (one-step pixel error ~28 -> 3.4; copying the last frame ~4).
  - dream_v1 (60k planned) stopped at 40k; a 64-episode re-check showed a real drop after **29,356**, which became the base.
  - Skill check (`evals/skills.py`): chop, place table, wooden pickaxe, walk and nightfall found in real evaluation episodes and dreamed from just before they happen. Diagnosis: the scoreboard is right (100% / 96% from real frames); the drawing ignored rare keys (table 0%).
  - dream_v2 = event-weighted fine-tune (25% of each batch from clips where the inventory changes, action types drawn evenly): table 2% -> 40%, pickaxe 19% -> 56%, chop 19% -> 38%, night 56% -> 73% in cold-start dreams. Cost: 1000-step terrain 0.25 -> 0.18, made-up diamonds 13 -> 31 per 1k frames.
- Side branches (not merged, prepared in parallel): `claude/goofy-raman-327d9c` (Step 5: ONNX export + browser play page), `claude/busy-agnesi-63a6c9` (Step 7: copier, dream env, PPO practicer).

## Next
- **dream_v3**: fine-tune of v2 with 8 (not 4) autoregressive steps per clip, against drift (~2.75 h, ~5.3 units on L4). Ready in notebook cell 13; the first attempt got a T4 (no L4 available) and was released.
- Then: Step 4 decision. If drift remains, take the best of v2/v3 as the Step 4 model with its limits written down, and leave long-range consistency to Step 6 (memory).
- Before Step 6's long runs: GPU speed test (cell 7, ~0.8 units); dream_v1 used only 9.7 / 22.5 GB at batch 32.

## Latest results (cold start, held-out worlds)
| | dream_v1 @ 29,356 | dream_v2 | frozen frame |
|---|---|---|---|
| terrain after 10 / 100 / 1000 steps | 0.75 / 0.28 / 0.25 | 0.74 / 0.28 / 0.18 | 0.60 / 0.22 / 0.25 |
| inventory after 10 steps | 0.69 | 0.78 | 0.63 |
| skills passed: table / pickaxe / chop / night / walk | 2 / 19 / 19 / 56 / 15 % | 40 / 56 / 38 / 73 / 6 % | ~0% |

- Compute used so far: ~40-49 units (estimate; L4 at 1.94 units/h), Step 4 ~24-28 of it. Balance on 2026-11-23: ~604 units before dream_v1.
