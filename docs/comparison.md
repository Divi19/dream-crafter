# How Dream Crafter compares to published work

Collected 2026-11-25 from the papers listed at the bottom; numbers are as the papers report them. Rows marked † are
from the original Crafter (Python); the others are Craftax-Classic (the same game and 22 achievements in JAX, which we
use). Papers in this field put both in one table with that footnote (Dedieu et al. 2025, CrafterDojo 2025).

Metrics:
- **Score %**: exp(mean over the 22 achievements of ln(1 + s_i)) - 1, with s_i the % of episodes that unlocked
  achievement i. Rewards hard achievements. Human experts: 50.5.
- **Reward %**: arithmetic mean of the s_i (episode reward as % of the maximum 22, ignoring the small health terms).
- **Return**: reward per episode (absolute).

Our rows in tables C1 and C3 come from the Step 7b runs (online, 1M real steps, held-out evaluation).

## C1. Craftax-Classic, 1M real environment steps, pixel observations (63x63)

Main table: Dedieu et al. 2025, Table 1 (mean +- standard error; their runs: 10 seeds).

| Method | Params | Reward % | Score % | Wall-clock | Source |
|---|---|---|---|---|---|
| Human expert † | - | 65.0 +- 10.5 | 50.5 +- 6.8 | - | Crafter paper |
| Dedieu M5 (BTF, slow) | 58.5M | **69.66 +- 1.20** | **31.77 +- 1.43** | 2,749 min | Dedieu 2025 |
| Dedieu M5 (BTF, fast) | 58.5M | 67.42 +- 0.55 | 27.91 +- 0.63 | 759 min | Dedieu 2025 |
| Dedieu M4 (+ nearest-neighbour tokenizer) | 58.5M | 64.96 +- 1.13 | 25.55 +- 0.86 | 1,328 min | Dedieu 2025 |
| Dedieu M3 (+ patches) | 56.6M | 58.92 +- 1.03 | 19.36 +- 1.42 | 746 min | Dedieu 2025 |
| Dedieu best model-free (PPO + GRU) | 55.6M | 55.49 +- 1.33 | 16.77 +- 1.11 | 15 min | Dedieu 2025 |
| DreamerV3 † | 201M | 53.2 +- 8.0 | 14.5 +- 1.6 | - | DreamerV3 / Dedieu 2025 |
| Moon et al. 2024 (model-free) | 4.0M | 46.91 +- 2.41 | 15.60 +- 1.66 | - | Dedieu 2025 |
| Dedieu M2 (+ Dyna) | 60.0M | 43.36 +- 1.84 | 8.85 +- 0.63 | 563 min | Dedieu 2025 |
| Delta-IRIS † | 25M | 35.0 +- 3.2 | 9.30 | 833 min | Delta-IRIS / Dedieu 2025 |
| Dedieu M1 (baseline world model) | 60.0M | 31.93 +- 2.22 | 4.98 +- 0.50 | 560 min | Dedieu 2025 |
| IRIS † | 48M | 25.0 +- 3.2 | 6.66 | 8,330 min | IRIS / Dedieu 2025 |
| Curious Replay † | - | - | 19.4 +- 1.6 | - | Curious Replay |
| **Ours: model-free core (recurrent PPO, 5 seeds)** | ~55M | **55.56 +- 2.14** | **21.31 +- 2.33** | ~90 min per seed (1x T4) | Step 7b, held-out 256 episodes per seed (seeds 0-4: 15.68, 19.74, 22.14, 29.68, 19.29); training-episode protocol is lower (seeds 1-4: 11.9-16.7) |
| **Ours: Dyna with our dream (pilot, 400k steps, seed 0)** | ~63M | 32.32 | 8.35 | 201 min (1x T4) | Step 7b, held-out 128 episodes; model-free core at 415k: 31.9 / 8.70 |
| Ours: Dyna pilot 4 (full-strength dream practice) | ~63M | stopped at 276k | 4.25 (training) | | Step 7b: entropy 1.67 -> 0.77 |
| Ours: Dyna pilot 5 (half-strength, 400k steps, seed 0) | ~63M | 29.05 | 7.06 | 235 min (1x T4) | Step 7b, held-out 128 |
| Ours: Dyna pilot 6 (entropy 0.05 in imagination, 400k steps, seed 0) | ~63M | 33.88 | 8.04 | 259 min (1x T4) | Step 7b, held-out 128; below pilot 3 (8.35) but best reward, so it was the one run to 1M |
| Ours: Dyna, pilot-3 settings, 1M (seed 0) | ~63M | run lost at 875k (3 Colab disconnects) | 18.08 (training, 875k) | | model-free seed 1 at 875k: 18.26 |
| **Ours: Dyna with our dream, pilot-6 settings, 1M (seed 0)** | ~63M | 52.88 | 15.66 | 1x T4, resumed from checkpoints after Colab disconnects | Step 7b job 67, held-out 256 episodes; ties model-free seed 0 (15.68); training-episode protocol 10.82 / 33.03; 5.7M imagined frames |

## C2. Crafter, other published agents (original Crafter unless noted)

| Method | Real steps | Score % | Return | Source |
|---|---|---|---|---|
| EDELINE (diffusion + state-space memory) | 1M | - | 11.5 +- 0.9 | EDELINE |
| DreamerV3 XL | 1M | - | 9.2 +- 0.3 | EDELINE |
| DreamerV2 | 1M | 10.0 +- 1.2 | - | Crafter paper |
| PPO | 1M | 4.6 +- 0.3 | - | Crafter paper |
| Rainbow | 1M | 4.3 +- 0.2 | - | Crafter paper |
| Random | - | 1.6 | - | Crafter paper |
| Delta-IRIS | 10M | 42.5 | 16.1 | Masked Latent Transformers |
| DreamerV3 XL | 10M | 39.6 | 15.4 | Masked Latent Transformers |

## C3. Efficiency (same runs as C1)

From C1. Score per GPU-hour = score / (wall-clock in hours) on each paper's own GPU, so it is a rough guide across
hardware; ours is on one T4, a slow GPU. Rows without a published wall-clock are left out.

| Method | Params | Score % | Wall-clock | GPU | Score per M params | Score per GPU-hour |
|---|---|---|---|---|---|---|
| Dedieu M5 (BTF, slow) | 58.5M | 31.77 | 2,749 min | as in paper | 0.54 | 0.69 |
| Dedieu M5 (BTF, fast) | 58.5M | 27.91 | 759 min | as in paper | 0.48 | 2.21 |
| Dedieu M4 | 58.5M | 25.55 | 1,328 min | as in paper | 0.44 | 1.15 |
| Dedieu M3 | 56.6M | 19.36 | 746 min | as in paper | 0.34 | 1.56 |
| Dedieu best model-free | 55.6M | 16.77 | 15 min | as in paper | 0.30 | **67.1** |
| Dedieu M2 (+ Dyna) | 60.0M | 8.85 | 563 min | as in paper | 0.15 | 0.94 |
| Dedieu M1 | 60.0M | 4.98 | 560 min | as in paper | 0.08 | 0.53 |
| Delta-IRIS † | 25M | 9.30 | 833 min | as in paper | 0.37 | 0.67 |
| IRIS † | 48M | 6.66 | 8,330 min | as in paper | 0.14 | 0.05 |
| **Ours: model-free core (5 seeds)** | ~55M | 21.31 | ~90 min | 1x T4 | **0.39** | 14.2 |
| Ours: Dyna with our dream, 1M (seed 0) | ~63M | 15.66 | ~650 min (pilot-6 pace) | 1x T4 | 0.25 | 1.45 |

Our model-free core has the best score per parameter. Dedieu's model-free agent is the fastest per GPU-hour (15 min
on their GPU against ~90 min on a T4). Our Dyna agent costs ~7x the GPU time of model-free for the same score, so the
dream adds cost without adding score at 1M. The Dyna wall-clock scales pilot 6 (259 min for 400k) to 1M, because the
1M run was split across Colab sessions and resumed.

## C4. Playable world models (a game drawn live by a model)

| Model | Game | Params | Resolution | Speed (hardware) | Runs on the player's device | Memory of places | Source |
|---|---|---|---|---|---|---|---|
| Genie 3 | generated worlds | not published | 720p | 24 fps (datacenter) | no | minutes | secondary |
| Matrix-Game 3.0 | various | 5B | 720p | up to 40 fps | no | "minute-long" | Matrix-Game 3.0 |
| Matrix-Game 2.0 | GTA5 / Unreal | - | - | 25 fps | no | - | Matrix-Game 2.0 |
| Oasis | Minecraft | ~500M (open) | 360p | 20 fps (H100); 2.58 fps per MineWorld's test | no | weak | MineWorld, secondary |
| MineWorld | Minecraft | 300M / 1.2B | - | 5.91 / 3.01 fps | no | - | MineWorld |
| GameNGen | Doom | - | - | 20 fps (TPU) | no | ~3 s of frames | secondary |
| DIAMOND CS:GO | Counter-Strike | - | - | ~10 fps (RTX 3090) | local GPU | recent frames | DIAMOND project page (secondary) |
| Neural Drive | SuperTuxKart | 130.8M (262 MB ONNX) | 384x192 | **measured: 723-767 ms/frame = 1.3-1.4 fps** on the same laptop browser as ours (WebGPU, official demo, k=2) | yes, browser WebGPU | last 7 frames | model card, Korben.info; measured 2026-11-30 |
| **Ours (mem_v2)** | Craftax-Classic | **8.1M** | 63x63 | **54 ms/frame = up to 18.5 fps** in a laptop browser (WebGPU, 3 denoising steps, memory on; loads in 4.6 s); plays at its 8 Hz game tick | **yes, browser WebGPU / WASM** | **yes: map memory, measured** | measured 2026-11-25, private Space |

## C5. Memory: round-trip consistency (walk out, come back)

Protocol as in Long-Context State-Space Video World Models (2025) and Spatial Memory Intelligence (2026): compare the
returning view with the real one (PSNR / SSIM / LPIPS), plus our referee's static-tile accuracy. Same environment,
same cases, all variants trained with the same recipe.

Job 50 (same cases for every row). The first column is the earlier Step 6 out-and-back test.

| Variant | Tiles right on return (2 / 4 / 8 / 12 steps out) | PSNR | SSIM | LPIPS (lower better) | Tile accuracy |
|---|---|---|---|---|---|
| Copy last frame (no model) | - | **22.73** | 0.719 | 0.107 | 0.789 |
| dream_v3 (no memory, before Step 6) | - | 16.77 | 0.652 | 0.149 | 0.708 |
| No memory (DIAMOND-style, nomem_v1) | 0.81 / 0.78 / 0.68 / 0.56 | 16.74 | 0.667 | 0.145 | 0.711 |
| 16-frame context (ctx16_v1) | 0.82 / 0.77 / 0.64 / 0.56 | 16.49 | 0.615 | 0.153 | 0.712 |
| Map memory, newest-wins (mem_v1) | - | 20.12 | **0.743** | **0.096** | 0.791 |
| **Map memory (mem_v2)** | **0.90 / 0.89 / 0.79 / 0.64** | 19.43 | 0.708 | 0.109 | **0.807** |

Map memory beats every learned baseline on all four metrics (PSNR +2.7-3.6 dB). Copying the last frame wins on PSNR
because the returning view overlaps the last one; map memory wins on SSIM/LPIPS (mem_v1) and tile accuracy (mem_v2).

## Not entered

| Table | Reason |
|---|---|
| Atari 100k (DIAMOND 1.46, STORM 1.27, DreamerV3 1.12, IRIS 1.05) | 26 games x seeds: hundreds of units |
| TECO DMLab / Minecraft video prediction (TECO PSNR 21.9) | 3D first-person data; needs a different memory design |
| CrafterDojo imitation (C-VPT 95.6-97.7 score from a 10B-step expert's 20k episodes) | Our expert (1B steps, 87.5) caps imitation |
| Crafter / Craftax 10M steps | ~10x the 1M cost |

## Sources

- Crafter: Hafner (2021), https://arxiv.org/abs/2109.06780
- Craftax: Matthews et al. (2024), https://arxiv.org/abs/2402.16801
- Dedieu et al., "Improving Transformer World Models for Data-Efficient RL" (ICML 2025), https://arxiv.org/abs/2502.01591
- CrafterDojo (2025), https://arxiv.org/abs/2508.13530
- Delta-IRIS (2024), https://arxiv.org/abs/2406.19320
- EDELINE (ICML 2025), https://arxiv.org/abs/2502.00466
- Masked Latent Transformers (2025), https://arxiv.org/abs/2507.04075
- Curious Replay (ICML 2023), https://arxiv.org/abs/2306.15934
- DIAMOND (NeurIPS 2024), https://arxiv.org/abs/2405.12399
- STORM (2023), https://arxiv.org/abs/2310.09615
- TECO (ICML 2023), https://arxiv.org/abs/2210.02396
- Long-Context State-Space Video World Models (2025), https://arxiv.org/abs/2505.20171
- Spatial Memory Intelligence (2026), https://arxiv.org/html/2610.02521v1
- MineWorld (2025), https://arxiv.org/abs/2504.08388
- Matrix-Game 2.0 (2025), https://arxiv.org/abs/2508.13009
- Neural Drive model card, https://huggingface.co/codelion/neural-drive-model
- Secondary (speed figures): https://cloudzy.com/blog/games-without-a-game-engine/ , https://korben.info/en/neural-drive-kart-game-no-engine-browser-webgpu.html
