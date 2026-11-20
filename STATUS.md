# Status

_Last updated: 2026-11-20_

**Current step:** 0, setup + benchmark (code ready on branch `step0/setup-benchmark`; Colab run pending).

## Done
- Repo scaffolded: plan, `.gitignore`, package skeleton, folders, compute ledger.
- Colab MCP server configured in `.mcp.json` (pinned commit), installs and runs locally.

- Benchmark code for Craftax env, PPO and DIAMOND, smoke-tested on CPU locally.
- ONNX export of DIAMOND's denoiser and a fused 3-step sampler (matches PyTorch).
- Browser speed test (random weights, Apple Silicon Mac, rough, pane was in background): WebGPU ~23–26 frames/s, threaded WASM ~7 frames/s. Target ≥8.

## Running
- Nothing.

## Waiting on the user
- Restart/approve the `colab-mcp` server in the desktop app, then we test `print("hello")` in a Colab tab.
- Add `GITHUB_TOKEN` to Colab Secrets (fine-grained, read-only Contents on `dream-crafter`), or decide to make the repo public.
- Confirm Colab compute-unit expiry date.
- Optional: W&B (`WANDB_API_KEY`) yes/no.

## Open questions
- See the roadmap discussion in chat before Step 0 starts.

## Latest results
- Local CPU smoke tests only; GPU numbers pending.
