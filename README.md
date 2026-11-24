# Dream Crafter

A world model you can run in a tab, read in an afternoon and retrain on one GPU.

Dream Crafter is a diffusion world model that has learned to imitate [Craftax-Classic](https://github.com/MichaelTMatthews/Craftax). There's no game code under the dream: a neural network takes the last few frames plus your keypress and draws the next frame, in your browser, on your own device.

Work in progress. See [`PROJECT_PLAN.md`](PROJECT_PLAN.md) for the plan and [`STATUS.md`](STATUS.md) for where things stand.

## Layout

- `src/dreamcrafter/`: env wrappers and recorder, data, expert, referee, evals, world model, agents, ONNX export
- `notebooks/`: runnable Colab notebooks per step
- `reports/`: executed report notebooks per step
- `web/`: browser app and Hugging Face Space files
- `docs/`: compute ledger, model/dataset cards, write-up drafts

## Play the dream locally (Step 5, laptop only)

The play page (`web/play/`) runs the dream with ONNX Runtime Web: WebGPU, falling back to WASM
(force one with `?ep=wasm`). With dream_v3's weights (the Step 4 model) on an M-series Mac: WebGPU ~51 ms per frame (up to ~19
frames/s), WASM ~150 ms. The export pads the denoiser's first conv from 15 to 16 input channels, because
ONNX Runtime Web's WebGPU Conv is wrong when the channel count is not a multiple of 4 (see
`pad_conv_channels` in `src/dreamcrafter/export/dream_onnx.py`). The denoiser step and the scoreboard are ONNX graphs; the 3-step
Euler sampler, the HUD drawn from the scoreboard numbers, and the 4-frame context live in
`web/play/dream.js`. It starts from real frames of held-out worlds (`web/play/assets/start.json`)
and ticks at 5-10 Hz with Craftax-Classic's keys (WASD move, Space do, Tab sleep, Q noop,
T/R/F/P place table/stone/furnace/sapling, 1-6 make tools).

One-time setup (CPU-only is fine):

```bash
python -m venv .venv && .venv/bin/pip install torch onnx==1.23.2 onnxruntime==1.32.0 onnxscript pytest && .venv/bin/pip install -e . --no-deps
```

```bash
git clone -q https://github.com/eloialonso/diamond third_party/diamond && git -C third_party/diamond checkout -q 5bcd1599755b4f2fae8e5e079e02f0728e174965
```

Export the model (random weights until a trained checkpoint is downloaded) and check parity:

```bash
.venv/bin/python scripts/export_dream_onnx.py
```

To use real weights, download a `weights_<step>.pt` from the run (the Step 4 model is `04_dream/dream_v3/weights_10000.pt` in the
Hub dataset repo `Divi19/dream-crafter-runs`) and pass it; this overwrites `web/play/model/` and prints the parity check:

```bash
.venv/bin/python scripts/export_dream_onnx.py --weights path/to/weights_10000.pt
```

Serve and open http://localhost:8766 (the server adds the cross-origin isolation headers WASM threads need):

```bash
python3 web/bench/serve.py 8766 web/play
```

**Dream controls** (buttons): make night, spawn zombie, drop diamond, the extra actions 17-19 recorded in the
real game as state edits. Measured with dream_v3 from real starting frames: drop diamond draws a diamond, make night
changes the picture but only darkens it a little, spawn zombie does nothing visible.

**Replay mode:** real expert recordings from held-out evaluation worlds play next to the dream, which starts from
the same 4 real frames and receives the same keypresses (the first dream frame matches exactly; the two drift apart
within tens of steps, as the Step 4 evaluations measure). Build the recordings with
`scripts/make_replay_assets.py --shard <eval-v0 shard.npz>` (needs `craftax` and `jax`; the file is gitignored).

Parity test (PyTorch vs ONNX Runtime, same inputs and noise): `.venv/bin/python -m pytest tests/test_onnx_export.py`.
`web/play/model/` is gitignored (each graph is ~15 MB); `start.json` is rebuilt with
`scripts/make_play_assets.py` (needs `craftax` and `jax`).
