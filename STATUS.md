# Status

_Last updated: 2026-11-20_

**Current step:** 0 done (T4 benchmark). Next: Step 1 plan, waiting for approval.

## Done
- Repo scaffolded: plan, `.gitignore`, package skeleton, folders, compute ledger.
- Colab MCP connected and tested; runs go through a launcher cell that runs a repo notebook headless (nbconvert) and saves the executed notebook + log under a unique timestamp to HF (`Divi19/dream-crafter-runs`).
- Step 0 benchmark on a Colab T4: see `reports/00_setup.ipynb`. L4 skipped (no capacity).
- Dependencies pinned in `pyproject.toml` (Colab: Python 3.13, jax 0.11.1, torch 2.14.1+cu130, flax 0.12.12).
- Browser speed test: WebGPU ~23–26 frames/s, threaded WASM ~7 frames/s on the user's Mac (random weights, rough).

## Running
- Nothing.

## Waiting on the user
- Approve the Step 1 plan.
- Confirm Colab compute-unit expiry date.
- Optional: W&B (`WANDB_API_KEY`) yes/no.

## Latest results (T4)
- Craftax env: ~72k steps/s symbolic, ~29k steps/s pixels.
- PPO: ~37k steps/s → 1B steps ≈ 7.6 h (~9 units) on T4.
- DIAMOND denoiser (4.4M params): ~190 training frames/s with fp16 (+40% vs fp32); 5M frames/pass ≈ 7 h on T4.
- Compute used so far: ~1 unit.
