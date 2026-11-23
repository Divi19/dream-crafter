# Status

_Last updated: 2026-11-24_

**Current step:** 4 (first dream). Not done yet: short dreams and most skills work, long dreams drift. Branch `step4/dream` (not merged). Report: `reports/04_dream.ipynb`.

## Done
- Steps 0-3 merged (expert 88% held-out score, dataset v0 5.02M steps, referee v1 99.64% tiles, tests validated).
- Step 4:
  - dream_v0 collapsed; precision ruled out; the **residual dream** (diffuse only the change from the last frame, no offset noise) fixed it (one-step pixel error ~28 -> 3.4; copying the last frame ~4).
  - dream_v1 (60k planned) stopped at 40k; a 64-episode re-check showed a real drop after **29,356**, which became the base.
  - Skill check (`evals/skills.py`): chop, place table, wooden pickaxe, walk and nightfall found in real evaluation episodes and dreamed from just before they happen. Diagnosis: the scoreboard is right (100% / 96% from real frames); the drawing ignored rare keys (table 0%).
  - dream_v2 = event-weighted fine-tune (25% of each batch from clips where the inventory changes, action types drawn evenly): table 2% -> 40%, pickaxe 19% -> 56%, chop 19% -> 38%, night 56% -> 73% in cold-start dreams. Cost: 1000-step terrain 0.25 -> 0.18, made-up diamonds 13 -> 31 per 1k frames.
  - dream_v3 = fine-tune of v2 with 8 (not 4) autoregressive steps per clip (T4, fp16): **drift not fixed** (1000-step terrain 0.18 -> 0.16, frozen 0.25); made-up diamonds halved (31 -> 17); skills the same within noise (table 50%, pickaxe 54%, chop 33%, night 63%, walk 13%).
- Side branches (not merged, prepared in parallel): `claude/goofy-raman-327d9c` (Step 5: ONNX export + browser play page), `claude/busy-agnesi-63a6c9` (Step 7: copier, dream env, PPO practicer).

## Next
- **Step 4 decision:** drift remains after dream_v3, so take dream_v2 or dream_v3 as the Step 4 model with its limits written down (v3: fewer made-up diamonds, same skills; v2: slightly better 1000-step terrain), and leave long-range consistency to Step 6 (memory).
- Before Step 6's long runs: GPU speed test (cell 7, ~0.8 units); dream_v1 used only 9.7 / 22.5 GB at batch 32. On a T4, run evaluations in a fresh kernel (12.7 GB RAM; dream_v3's kernel died after training).

## Latest results (cold start, held-out worlds)
| | dream_v1 @ 29,356 | dream_v2 | dream_v3 | frozen frame |
|---|---|---|---|---|
| terrain after 10 / 100 / 1000 steps | 0.75 / 0.28 / 0.25 | 0.74 / 0.28 / 0.18 | 0.76 / 0.29 / 0.16 | 0.60 / 0.22 / 0.25 |
| inventory after 10 steps | 0.69 | 0.78 | 0.78 | 0.63 |
| skills passed: table / pickaxe / chop / night / walk | 2 / 19 / 19 / 56 / 15 % | 40 / 56 / 38 / 73 / 6 % | 50 / 54 / 33 / 63 / 13 % | ~0% |

- Compute used so far: ~48-57 units (estimate; L4 at 1.94 units/h, T4 at 1.15), Step 4 ~32-36 of it. Balance: 586.55 units after dream_v3.
