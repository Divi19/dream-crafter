# Status

_Last updated: 2026-11-24_

**Current step:** 6 (memory). Step 5 built (private Space), public launch parked. Step 4 closed with **dream_v3 @ 10,000** as the Step 4 model (HF `04_dream/dream_v3/weights_10000.pt`); its "done when" is only partly met (see Step 4 limits). Report: `reports/04_dream.ipynb`.

## Done
- Steps 0-3 merged (expert 88% held-out score, dataset v0 5.02M steps, referee v1 99.64% tiles, tests validated).
- Step 4 (merged, closed 2026-11-24):
  - dream_v0 collapsed; precision ruled out; the **residual dream** (diffuse only the change from the last frame, no offset noise) fixed it (one-step pixel error ~28 -> 3.4; copying the last frame ~4).
  - dream_v1 (60k planned) stopped at 40k; a 64-episode re-check showed a real drop after **29,356**, which became the base.
  - Skill check (`evals/skills.py`): chop, place table, wooden pickaxe, walk and nightfall found in real evaluation episodes and dreamed from just before they happen. Diagnosis: the scoreboard is right (100% / 96% from real frames); the drawing ignored rare keys (table 0%).
  - dream_v2 = event-weighted fine-tune (25% of each batch from clips where the inventory changes, action types drawn evenly): table 2% -> 40%, pickaxe 19% -> 56%, chop 19% -> 38%, night 56% -> 73% in cold-start dreams. Cost: 1000-step terrain 0.25 -> 0.18, made-up diamonds 13 -> 31 per 1k frames.
  - dream_v3 = fine-tune of v2 with 8 (not 4) autoregressive steps per clip (T4, fp16): **drift not fixed** (1000-step terrain 0.18 -> 0.16, frozen 0.25); made-up diamonds halved (31 -> 17); skills the same within noise (table 50%, pickaxe 54%, chop 33%, night 63%, walk 13%).
- Side branches (not merged, prepared in parallel): `claude/goofy-raman-327d9c` (Step 5: ONNX export + browser play page), `claude/busy-agnesi-63a6c9` (Step 7: copier, dream env, PPO practicer).

## Step 4 limits (dream_v3, written down when closing the step)
- **Long dreams drift.** After 1000 steps terrain is 0.16, below a frozen frame (0.25); out-and-back is no better than frozen. The model sees only the last 4 frames, and training on 8 of its own steps (v3) did not change that. Moved to Step 6 (memory).
- **Skills pass only part of the time** (cold start, 48 cases each): table 50%, pickaxe 54%, chop 33%, night 63%, walk 13%.
- **Made-up diamonds:** 17 per 1,000 frames.
- What works: short dreams (10-step terrain 0.76 vs 0.60 frozen) and the scoreboard (wood right after a chop 100%, pickaxe 98%, one step from real frames).
- Decision: chosen over dream_v2 for half the made-up diamonds and better short dreams; v4 not tried, since more autoregressive steps did not move drift.

## Step 5 (built; public launch parked by the user on 2026-11-24; merged to main)
- Private Space **`Divi19/dream-crafter`** (static, built by `scripts/build_space.py`, notebook cell 16): dream_v3 in ONNX Runtime Web, WebGPU ~51 ms per frame (8 frames/s at an 8 Hz tick), WASM fallback; export matches PyTorch (4 of 35,721 values off by one 8-bit level).
- Dream-control buttons: drop diamond works; make night darkens only slightly; spawn zombie does nothing visible (model limit, written in the README).
- Replay mode: 3 real expert recordings (held-out worlds) next to the dream with the same keypresses; first frame identical, drift within tens of steps.
- Parked: making the Space public and the stranger test ("done when"), plus the Step 5 report. The user chose to focus on the model first.

## Step 6 (memory: done, merged to main)
- **Map memory** (`world_model/memory.py`): a pixel map of the world, pasted at the player's position each frame and read back at the next position (picture + seen mask, 4 extra input channels). The scoreboard gained a move head that predicts the position change, so a dream tracks its own position.
- **Results (cold start, final evaluation, 32 cases each):**

| | dream_v3 | nomem_v1 (same training, no memory) | mem_v1 (memory) | mem_v2 (+5k steps, "keep" rule) | ctx16_v1 (16 frames) |
|---|---|---|---|---|---|
| out-and-back | 0.700 | 0.708 | 0.793 | **0.803** | 0.699 |
| by distance 2 / 4 / 8 / 12 | .81 / .78 / .67 / .54 | .81 / .78 / .68 / .56 | .91 / .89 / .74 / .64 | .90 / .89 / .79 / .64 | .82 / .77 / .64 / .56 |
| terrain after 1000 steps | 0.16 | 0.15 | 0.16 | **0.20** | 0.16 |
| made-up diamonds per 1k | 16.7 | 21.2 | 11.6 | 27.0 | **10.5** |
| warm out-and-back | **0.785** | **0.786** | 0.733 | 0.761 | **0.785** |

- **The gain is the memory's:** the same extra training without it does nothing (0.700 -> 0.708), and a 16-frame context does nothing either (0.699). With memory every walk length improves.
- **Weak spots:** warm-start out-and-back is lower with memory; made-up diamonds are noisy at 32 episodes.
- **Browser:** the private Space `Divi19/dream-crafter` now runs **mem_v2** with the map memory in JavaScript (tests: ONNX parity with memory, JS memory = Python memory; a hand walk out and back in the Space brings the start layout back).
- **Done:** mem_v2 is the Step 6 model; report `reports/06_memory.ipynb`.

## Step 7 (the proof: done, branch `step7/proof`, not merged)
- **Copier** (behaviour cloning on the expert episodes of dataset v0, from pixels) vs **practicer** (actor-critic trained only inside the mem_v2 dream, 1.44M dream frames per seed). Same network: last 2 frames -> 17 game actions. Real game: 256 episodes on held-out worlds per run.

| | random | copier (3 seeds) | practicer (2 seeds) | expert (reference, symbolic) |
|---|---|---|---|---|
| Crafter score | 1.8 | 44.7 / 42.2 / 43.0 | 2.1 / 2.3 | 87.5 |
| wood / table / wood pickaxe % | 47 / 10 / 0 | 100 / 97-99 / 95-97 | 40-51 / 4-6 / 1 | 100 / 100 / 100 |
| stone / stone pickaxe / iron % | 0 / 0 / 0 | 87-92 / 65-69 / 37-39 | 0 / 0 / 0 | 100 / 99 / 97 |
| reward per 15 dream steps | 0.14 | 0.27-0.29 | 0.20-0.24 | |

- **The copier wins by far.** The practicer learned the sapling/plant loop (95-100%) and little else; it is worse than random at wood and table.
- **Not a dream exploit:** inside the dream the copier also earns more reward than the practicer, so the dream does reward better play; the practicer's training did not find it (15-step imagined rollouts from random mid-episode starts, 1.44M dream frames; the dream shows chopping only ~1/3 of the time).
- Report: `reports/07_proof.ipynb`. Results: `results/07_proof/step7_summary.json`. Compute: 11.3 units.

## Ideas for later (parked by the user on 2026-11-24: finish Step 6, then Step 7, then decide)
Ranked by value for units; each starts with a cheap test.
1. Bigger test sets (128 episodes, not 32): ~1-2 units per model. Made-up diamonds swung 8 -> 33 on the same model at 32.
2. More denoising steps (5-10, not 3), no training: ~0.5 units.
3. Longer self-practice with memory (16-32 dream steps per clip), fine-tuned from the memory model: ~6-10 units. If it fixes drift, a matching no-memory control (~6) shows whether memory was needed.
4. Bigger model (~15-30M parameters): 2k-step test ~2 units, full run ~15-30; must still reach 8 frames/s in the browser.
5. More walking practice (weight movement clips; feed the predicted move to the denoiser): ~5-7 units. Left/right response is ~31% correct.
6. Step 7 with 5 seeds instead of 3: +30-50 units.

## Next
- Step 8 (full launch) needs the user: making things public. Before it, the parked ideas above (bigger test sets, more sampler steps, longer self-practice with memory, a bigger model, more walking practice) are the candidates for a better dream, and a stronger practicer (longer imagined rollouts, starting from real episode starts, more dream frames) for a fairer Step 7.

## Latest results (cold start, held-out worlds)
| | dream_v1 @ 29,356 | dream_v2 | dream_v3 | frozen frame |
|---|---|---|---|---|
| terrain after 10 / 100 / 1000 steps | 0.75 / 0.28 / 0.25 | 0.74 / 0.28 / 0.18 | 0.76 / 0.29 / 0.16 | 0.60 / 0.22 / 0.25 |
| inventory after 10 steps | 0.69 | 0.78 | 0.78 | 0.63 |
| skills passed: table / pickaxe / chop / night / walk | 2 / 19 / 19 / 56 / 15 % | 40 / 56 / 38 / 73 / 6 % | 50 / 54 / 33 / 63 / 13 % | ~0% |

- Compute used so far: ~48-57 units (estimate; L4 at 1.94 units/h, T4 at 1.15), Step 4 ~32-36 of it. Balance: 586.55 units after dream_v3.
