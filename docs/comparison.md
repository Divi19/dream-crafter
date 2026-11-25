# How Dream Crafter compares to published work

Collected 2026-11-25 from the papers listed at the bottom. Numbers are as the papers report them; where two papers
disagree, both are noted. "Ours" rows come from `results/` (Steps 4-7). Read the "data used" column before comparing:
the same score means more with less real gameplay.

## 1. Crafter / Craftax-Classic: agents that learn the game

Crafter (Hafner 2021) is the benchmark our game is built on; Craftax-Classic (Matthews et al. 2024) is the same game
re-implemented in JAX (what we use). Main score: the **Crafter score**, 0-100, the geometric mean of the success rates
of the 22 achievements (human experts ~50). Some papers report **return** (reward per episode) instead.

| Agent | Type | Real gameplay used | Crafter score | Return | Source |
|---|---|---|---|---|---|
| Human experts | human | - | 50.5 | - | Crafter paper |
| Dedieu et al. 2025 (transformer world model) | world-model agent | 1M steps | reports "69.7% reward" (a different, health-free metric; human on that metric 65.0, DreamerV3 53.2) | - | ICML 2025 |
| Delta-IRIS | world-model agent | 10M steps | 42.5 | 16.1 | Masked Latent Transformers paper |
| DreamerV3 XL | world-model agent | 10M steps | 39.6 | 15.4 | same |
| DreamerV3 M | world-model agent | 10M steps | 34.9 | 14.0 | same |
| DreamerV3 + Curious Replay | world-model agent | 1M steps | 19.4 | - | Curious Replay paper |
| DreamerV3 | world-model agent | 1M steps | 14.5 | 9.2 (XL) | DreamerV3 / Curious Replay / EDELINE papers |
| EDELINE (diffusion + memory) | world-model agent | 1M steps | - | 11.5 | EDELINE paper |
| DreamerV2 | world-model agent | 1M steps | 10.0 | - | Crafter paper |
| Delta-IRIS | world-model agent | 1M steps | 9.3 | 7.7 | Delta-IRIS / EDELINE papers |
| IRIS | world-model agent | 1M steps | 6.7 | 5.5 | Delta-IRIS / EDELINE papers |
| PPO | model-free | 1M steps | 4.6 | - | Crafter paper |
| Rainbow | model-free | 1M steps | 4.3 | - | Crafter paper |
| **Ours: practicer** (actor-critic only inside our dream) | world-model agent | dream trained on 5M recorded steps (offline, expert-heavy) | **2.2** | **2.5** | `results/07_proof` |
| Random | - | - | 1.6 (ours: 1.8) | (ours: 1.5) | Crafter paper / ours |
| **Ours: copier** (imitates recorded expert games) | imitation, not RL | 5M recorded steps from a 1B-step expert | **43** | **13.3** | `results/07_proof` |
| **Ours: expert** (PPO on symbolic observations) | model-free | 1B steps | 87.5 | 19.2 | `results/01_expert` |

Where we stand: the agent trained in our dream (2.2) is below every published learning agent, including plain PPO
(4.6). The copier (43) is in the range of the best 10M-step world-model agents, but it imitates a 1B-step expert, so it
is not a like-for-like result. Not exactly comparable either way: our dream learned from a fixed 5M-step recording, the
published agents collect their own 1M or 10M steps.

## 2. Atari 100k: the standard benchmark for world-model agents

We did not run Atari. Listed because DIAMOND (our denoiser design) was published here; it shows what the same kind of
diffusion world model reaches when it is the training ground for an agent. Score: human-normalized (1.0 = human).

| Agent | Mean human-normalized score | Source |
|---|---|---|
| DIAMOND (diffusion world model) | 1.46 (IQM 0.64); beats humans on 11 of 26 games | DIAMOND paper |
| STORM | 1.27 | STORM paper |
| DreamerV3 | 1.12 | STORM paper |
| IRIS | 1.05 (beats humans on 10 of 26) | IRIS / STORM papers |
| TWM | 0.96 | STORM paper |
| SimPLe | 0.33 | STORM paper |

## 3. Playable world models (a game drawn by a model, played live)

No shared score exists; papers report the game, speed, hardware and size. Numbers below come partly from project pages
and secondary sources (marked).

| Model | Game | Size | Speed (hardware) | Memory of places off screen | Runs in a browser | Source |
|---|---|---|---|---|---|---|
| Genie 3 (Google DeepMind) | any (generated worlds) | not published | 24 fps at 720p (datacenter) | some (minutes) | no (hosted) | secondary |
| Oasis (Decart/Etched) | Minecraft | ~500M (open checkpoint) | 20 fps (H100) | weak | no (hosted) | secondary |
| GameNGen (Google) | Doom | not found | 20 fps (TPU) | ~3 s of history | no | secondary |
| DIAMOND CS:GO | Counter-Strike | not found | ~10 fps (RTX 3090) | ~recent frames | no (local GPU) | project page (secondary) |
| EDELINE | Crafter, Atari | 11M | - | yes (state-space memory) | no | EDELINE paper |
| **Ours (mem_v2)** | Craftax-Classic | **8M** (4.5M drawing + 3.6M scoreboard) | **8 fps in a laptop browser** (WebGPU) | **yes: map memory; walk-out-and-back 80% vs 70% without** | **yes** | `results/06_memory`, Step 5 |

Where we stand: by far the smallest playable world model here and the only one running on the player's own device in
a browser; its memory is measured and works. It is also far simpler than these (a 63x63 pixel-art game vs 3D games).

## 4. Our own world-model quality numbers (no published equivalents for Crafter)

The Crafter world-model papers report agent scores, not picture quality, so these have nothing to compare against:
one-step error ~2/255 (copying the last frame: ~4); terrain right after 10 / 100 / 1000 dream steps: 81% / 31% / 20%
(a frozen frame: 60% / 22% / 25%); dream skills: place table ~50%, wooden pickaxe ~54%, chop ~33%, night ~63%.

## Sources

- Crafter: Hafner, "Benchmarking the Spectrum of Agent Capabilities" (2021), https://arxiv.org/abs/2109.06780
- Craftax: Matthews et al. (2024), https://arxiv.org/abs/2402.16801
- Delta-IRIS: Micheli et al., "Efficient World Models with Context-Aware Tokenization" (2024), https://arxiv.org/abs/2406.19320
- EDELINE (ICML 2025), https://arxiv.org/abs/2502.00466
- Masked Latent Transformers (2025), https://arxiv.org/abs/2507.04075
- Dedieu et al., "Improving Transformer World Models for Data-Efficient RL" (ICML 2025), https://arxiv.org/abs/2502.01591
- Curious Replay (ICML 2023), https://arxiv.org/abs/2306.15934
- DIAMOND, "Diffusion for World Modeling: Visual Details Matter in Atari" (NeurIPS 2024), https://arxiv.org/abs/2405.12399
- STORM (2023), https://arxiv.org/abs/2310.09615
- Playable world models overview: https://cloudzy.com/blog/games-without-a-game-engine/ and https://worldsimulator.ai/blog/articles/best-ai-world-models (secondary)
