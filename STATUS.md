# Status

_Last updated: 2026-11-20_

**Current step:** 4 (first dream). Code built and tested; first GPU training run `dream_v0` COLLAPSED after ~7,500 steps. Needs a fix before more GPU time. Branch `step4/dream` (not merged).

## Done
- Steps 0-3 merged (expert 88% held-out score, dataset v0 5.02M steps, referee v1 99.64% tiles, tests validated).
- Step 4 code (branch `step4/dream`): HUD drawn exactly from 16 scoreboard numbers (pixel-identical on 2,961 frames incl. night/sleep); on-disk frame cache (1.5M frames in 11.7 min on L4); DIAMOND-style denoiser with scoreboard/action/context-noise conditioning; scoreboard model; training loop with resume + suite evals every 2,500 steps; dream rollout scored by the Step 3 suite.
- Colab: runtime connects by itself when a cell runs (no clicks); JAX now releases GPU memory (fixed an out-of-memory error).

## Problem found (dream_v0, L4, ~2.4 steps/s)
- Training loss falls steadily (0.057 at 2.5k -> 0.015 at 12.5k), but the dream gets better until 7,500 steps, then collapses:
  warm-start out-and-back 0.53 / 0.57 / 0.62 / 0.48 / 0.29 and terrain@10 0.55 / 0.47 / 0.59 / 0.48 / 0.12 at 2.5k/5k/7.5k/10k/12.5k;
  one-step pixel error 26.7 -> 48 (copying the last frame scores ~3).
- => mismatch between training and sampling. CPU overfit tests (tiny data, fp32) improve slowly and do not collapse;
  context-noise or offset-noise off, and more high-noise training, made no clear difference at 1,000 steps.
  Not yet tested on GPU: fp32 vs bf16 (main difference between the collapsing GPU run and the CPU tests).
- The run cannot be stopped from here (no interrupt in the Colab connector); it must be stopped in the Colab tab (cell 4).

## Waiting on the user
- Stop cell 4 in the Colab tab, then run cell 6 (save + release) or let me do it.
- Decide the next debugging run (proposed: short fp32 vs bf16 comparison on GPU, ~1 unit).

## Latest results
- Compute used so far: ~20-23 units (estimate), of which Step 4 ~6-9 if dream_v0 runs to the end.
