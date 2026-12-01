---
license: mit
library_name: pytorch
pipeline_tag: other
tags: [world-model, diffusion, craftax, crafter, reinforcement-learning, onnx, webgpu]
datasets: [Divi19/dream-crafter-data]
---

# Dream Crafter

A diffusion world model of **Craftax-Classic** (the JAX version of Crafter) that you can play in a browser. No game code
runs underneath it: the network takes the last 4 frames, a pixel map memory and your keypress, and draws the next 63x63
frame. A small "scoreboard" head reads the inventory, reward and game over from the frames.

- **8.0M parameters**, **54 ms per frame (up to 18.5 fps) in a laptop browser** (WebGPU, 3 denoising steps, memory on).
  The game ticks at 8 Hz.
- **Map memory:** walk away and come back and the world is still there. On the same round-trip cases it beats every
  learned baseline we trained (no memory, 16-frame context) on PSNR, SSIM, LPIPS and tile accuracy.
- Play it: [Space `Divi19/dream-crafter`](https://huggingface.co/spaces/Divi19/dream-crafter). Data:
  [`Divi19/dream-crafter-data`](https://huggingface.co/datasets/Divi19/dream-crafter-data). Code:
  [github.com/Divi19/dream-crafter](https://github.com/Divi19/dream-crafter).

## Files

| Path | What |
|---|---|
| `dream/mem_v2.pt` | Dream model (denoiser + scoreboard, PyTorch state dicts and config), the version the demo runs |
| `dream/config.json`, `dream/final_eval.json` | Training config and its final evaluation |
| `onnx/denoiser.onnx`, `onnx/scoreboard.onnx`, `onnx/model.json` | Browser export (matches PyTorch to within one 8-bit level on 4 of 35,721 values) |
| `referee/referee.pt` | Reads the game state back from pixels (99.64% of tiles right); used to score the dream |
| `agents/model_free_s{0-4}/policy.pt` | Recurrent PPO agents, 1M real steps on pixels, seeds 0-4, with `results.json` |
| `agents/dyna_1m_s0/policy.pt` | Dyna agent: the same PPO agent plus practice inside this dream, 1M real steps, seed 0 |
| `agents/expert/policy_15250.msgpack` | The symbolic PPO expert (1B steps, 87.5 score on held-out worlds) that played most of the dataset; `.json` holds its config |

## Results

**Browser speed (same laptop and browser):**

| Model | Params | Speed |
|---|---|---|
| **Dream Crafter (mem_v2)** | **8.0M** | **54 ms/frame** |
| Neural Drive (SuperTuxKart) | 130.8M | 723-767 ms/frame |

**Memory, walking out and coming back** (same cases for every row):

| Variant | PSNR | SSIM | LPIPS (lower better) | Tile accuracy |
|---|---|---|---|---|
| Copy last frame (no model) | 22.73 | 0.719 | 0.107 | 0.789 |
| No memory (DIAMOND-style) | 16.74 | 0.667 | 0.145 | 0.711 |
| 16-frame context | 16.49 | 0.615 | 0.153 | 0.712 |
| **Map memory (mem_v2)** | 19.43 | 0.708 | 0.109 | **0.807** |

Tiles right on return after walking 2 / 4 / 8 / 12 steps out: 0.90 / 0.89 / 0.79 / 0.64 with memory, 0.81 / 0.78 /
0.68 / 0.56 without. Copying the last frame wins on PSNR because the returning view overlaps the last one.

**Agents, Craftax-Classic 1M steps on pixels** (held-out evaluation, 256 episodes per seed):

| Method | Reward % | Score % |
|---|---|---|
| Dedieu et al. 2025, best (M5) | 69.66 +- 1.20 | 31.77 +- 1.43 |
| **Ours, model-free recurrent PPO (5 seeds, in this repo)** | **55.56 +- 2.14** | **21.31 +- 2.33** |
| Dedieu et al. 2025, best model-free | 55.49 +- 1.33 | 16.77 +- 1.11 |
| Ours, Dyna with this dream (seed 0) | 52.88 | 15.66 |

Scored on training episodes instead of held-out ones, the same agents score 11.9-16.7.

## Limitations

- Long dreams drift: after 1,000 dreamed steps about 20% of terrain tiles are right. Memory slows drift but does not stop it.
- The dream invents items: 10-27 diamonds per 1,000 dreamed frames.
- Agents practising only inside the dream score ~2; using it as extra practice (Dyna) ties real play, it does not beat it.

## Use

The code is in the `dreamcrafter` package of the [project repository](https://github.com/Divi19/dream-crafter)
(`pip install -e .` from a clone). In PyTorch:

```python
import torch
from huggingface_hub import hf_hub_download
from dreamcrafter.world_model.model import DreamConfig, DreamDenoiser
from dreamcrafter.world_model.scoreboard import Scoreboard, load_scoreboard

st = torch.load(hf_hub_download("Divi19/dream-crafter", "dream/mem_v2.pt"), map_location="cpu")
cfg = DreamConfig(**st["config"]["dream"])
den = DreamDenoiser(cfg); den.load_state_dict(st["den"])
sb = Scoreboard(min(cfg.context, 4), cfg.num_actions); load_scoreboard(sb, st["sb"])
```

In a browser, load the two ONNX files with onnxruntime-web (WebGPU or WASM); `model.json` holds the input layout.
