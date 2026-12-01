# Dream Crafter: a world model of Craftax-Classic you can play in your browser

_Draft, 2026-12-01._

## In one paragraph

Dream Crafter is a diffusion world model (the "dream") of Craftax-Classic, the JAX version of Crafter. No game code
runs underneath it: a network takes the last few frames, a map memory and the player's keypress, and draws the next
frame. At **8.1M parameters** it runs at **54 ms per frame in a laptop browser** (WebGPU), about 14x faster than the
nearest browser world model we could measure on the same machine. A pixel **map memory** keeps the world from melting
when you walk away and come back. We then asked whether an agent can learn real skills from the dream. Practising only
in the dream fails, and using it as extra practice next to real play (Dyna) has not yet beaten real play alone. Along the
way our model-free agent reached a held-out score of **21.31** at 1M steps, above the best published model-free agent
(16.77).

## 1. The dream

- **Data:** 5.02M steps of expert play (a symbolic PPO expert at 87.5 score on held-out worlds) plus a referee that reads
  the game state back from pixels (99.64% of tiles right).
- **Model:** a residual diffusion model: it diffuses only the change from the last frame. Without that it collapsed
  (one-step pixel error ~28; with it 3.4, against ~4 for copying the last frame). A small "scoreboard" head predicts
  inventory, reward, game over and the player's move from frames.
- **What did not work:** longer context (16 frames) and training on 8 of its own steps did not stop long dreams
  drifting. Rare keys (placing a table) were drawn 0% of the time until event-weighted training (table 2% -> 40-50%).
  Made-up diamonds remain: 10-27 per 1,000 dreamed frames depending on the variant.

## 2. Memory: walking out and coming back (table C5)

The map memory pastes each frame into a world-sized picture at the player's position and reads it back at the next
position. Same cases for every variant:

| Variant | PSNR | SSIM | LPIPS (lower better) | Tile accuracy |
|---|---|---|---|---|
| Copy last frame (no model) | **22.73** | 0.719 | 0.107 | 0.789 |
| No memory (DIAMOND-style) | 16.74 | 0.667 | 0.145 | 0.711 |
| 16-frame context | 16.49 | 0.615 | 0.153 | 0.712 |
| Map memory (mem_v1) | 20.12 | **0.743** | **0.096** | 0.791 |
| Map memory (mem_v2, shipped) | 19.43 | 0.708 | 0.109 | **0.807** |

- Memory beats every learned baseline on all four measures (+2.7 to 3.6 dB PSNR). The same extra training without
  memory does nothing, and neither does a 4x longer context.
- Tiles right on return, by distance walked out (2 / 4 / 8 / 12 steps): 0.90 / 0.89 / 0.79 / 0.64 with memory,
  0.81 / 0.78 / 0.68 / 0.56 without.
- **Honest caveats:** copying the last frame wins on PSNR, because the returning view overlaps the last one. With a
  warm start (the dream already running), memory is slightly worse at coming back (0.761 vs 0.786).

## 3. Playing it in the browser (table C4)

| Model | Params | Speed | On the player's device | Memory of places |
|---|---|---|---|---|
| **Dream Crafter (mem_v2)** | **8.1M** | **54 ms/frame, up to 18.5 fps** (laptop, WebGPU) | yes (WebGPU / WASM) | yes, measured |
| Neural Drive (SuperTuxKart) | 130.8M | 723-767 ms/frame, 1.3-1.4 fps (same laptop and browser, their demo) | yes (WebGPU) | last 7 frames |
| DIAMOND CS:GO | - | ~10 fps (RTX 3090) | local GPU | recent frames |
| Oasis, MineWorld, GameNGen, Matrix-Game, Genie 3 | 300M-5B | 3-40 fps | no (server GPUs) | weak to minutes |

The game ticks at 8 Hz, so the dream has headroom. The export matches PyTorch to within one 8-bit level on 4 of 35,721
values. Dream controls: "drop a diamond" works; "make it night" barely darkens; "spawn zombie" does nothing visible.

## 4. Can an agent learn from the dream? (table C1)

**Copier vs practicer (offline).** On held-out worlds, 256 episodes each:

| Agent | Crafter score |
|---|---|
| Random | 1.8 |
| Practicer (trained only in the dream, 2 seeds) | 2.1 / 2.3 |
| Copier (behaviour cloning on expert data, 3 seeds) | 42.2-44.7 |
| Expert (symbolic, reference) | 87.5 |

The practicer learned the sapling loop and little else. This is not an exploit of the dream: inside the dream, the
copier also earns more reward than the practicer. The dream rewards good play, but 15-step imagined rollouts did not let
the practicer find it.

**1M real steps, pixels (the standard Craftax-Classic benchmark).** Held-out evaluation:

| Method | Params | Reward % | Score % |
|---|---|---|---|
| Dedieu et al. 2025, best (M5, transformer world model) | 58.5M | 69.66 +- 1.20 | 31.77 +- 1.43 |
| **Ours, model-free (recurrent PPO, 5 seeds)** | ~55M | **55.56 +- 2.14** | **21.31 +- 2.33** |
| Dedieu et al. 2025, best model-free | 55.6M | 55.49 +- 1.33 | 16.77 +- 1.11 |
| DreamerV3 † | 201M | 53.2 +- 8.0 | 14.5 +- 1.6 |
| Dedieu et al. 2025, M2 (+ Dyna) | 60.0M | 43.36 +- 1.84 | 8.85 +- 0.63 |
| Ours, Dyna with our dream (1M, seed 0) | ~63M | 52.88 | 15.66 |

† original Crafter. Our numbers come from held-out evaluation episodes (256 per seed); scored on training episodes
the same agents score lower (11.9-16.7). Dedieu et al. do not say which protocol Table 1 uses, so the score comparison
carries that caveat. Reward % is level with theirs either way.

**Dyna pilots (400k steps, seed 0, held-out 128 episodes).** Model-free at 415k: 8.70 score / 31.9% reward.

| Pilot | Dream practice | Score | Reward % | Outcome |
|---|---|---|---|---|
| 3 | gentle (0.3x learning rate, KL early stop) | 8.35 | 32.32 | ties model-free |
| 4 | full strength | 4.25 (training) | - | policy collapsed (entropy 1.67 -> 0.77), stopped at 276k |
| 5 | half strength | 7.06 | 29.05 | worse |
| 6 | full strength + entropy 0.05 in imagination (Dedieu's fix) | 8.04 | 33.88 | best reward, score just below |

**Dyna at 1M (pilot 6 settings, seed 0):** 15.66 score / 52.88% reward on 256 held-out episodes, after 5.7M imagined
frames. Model-free seed 0 scores 15.68, so dream practice neither helps nor hurts at 1M. Both sit below the 5-seed
model-free mean (21.31) because seed 0 is our weakest seed, and both beat Dedieu's Dyna agent (M2, 8.85).

## 5. What failed, plainly

- **Practising only in the dream** gave a score of ~2, against 43 for copying the expert.
- **Dyna has not beaten model-free.** Gentle dream practice ties it; strong practice collapses the policy unless entropy
  is raised, and even then it trails slightly at 400k and ties at 1M (15.66 vs 15.68, seed 0).
- **Long dreams drift** without memory, and memory slows it but does not stop it (terrain right after 1,000 steps: 0.20,
  frozen frame 0.25).
- **Made-up items** (diamonds) appear 10-27 times per 1,000 dreamed frames.
- **Infrastructure:** three 1M Dyna runs were lost to Colab disconnects before runs were made resumable; the fourth
  survived two more disconnects by resuming from checkpoints.

## 6. Reproducing it

- Code: this repository (`src/dreamcrafter`). Colab job scripts: `jobs/step7b/`. Worker cell:
  `notebooks/colab/step7_worker.py`.
- Weights: Hugging Face model `Divi19/dream-crafter` (dream, browser export, referee, agents, expert). Data: Hugging
  Face dataset `Divi19/dream-crafter-data`. Training logs and result files: `results/hub_runs/` in this repository.
- Browser demo: Hugging Face Space `Divi19/dream-crafter` (private for now).
- Full comparison tables and sources: `docs/comparison.md`. Compute: `docs/compute_ledger.md`.
