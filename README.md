<div align="center">

# 🌙 Dream Crafter

**A world model you can play in a browser tab.**

A neural network watched 5 million steps of the game Craftax and learned to imitate it. Press a key and it draws what it
thinks happens next: the world, the player and the health bars. There is no game code underneath. Every frame is
drawn live by an 8-million-parameter diffusion model, on your own device.

[**▶ Play in your browser**](https://huggingface.co/spaces/Divi19/dream-crafter) ·
[Model](https://huggingface.co/Divi19/dream-crafter) ·
[Dataset](https://huggingface.co/datasets/Divi19/dream-crafter-data) ·
[Results](#-results) ·
[Write-up](docs/writeup.md)

<img src="docs/images/dream_vs_real.gif" alt="The dream (left) and the real game (right) given the same keypresses" width="620">

<sub>Left: the dream, drawn by the network. Right: a recording of the real game. Both get the same keypresses, from
the same four starting frames, in a world the network never trained on. This clip is the first 4.5 seconds; after
that the two slowly drift apart (see <a href="#-what-didnt-work">what didn't work</a>).</sub>

</div>

> [!NOTE]
> **This is a research project, not a finished game.** The dream is imperfect: blocks can change when you walk away
> and come back, long games drift from what the real game would do, and it sometimes invents items. All of this is
> measured below. The Hugging Face Space, model and dataset are private for now.

---

## Contents

- [What is it?](#-what-is-it)
- [How a frame is drawn](#-how-a-frame-is-drawn)
- [Results](#-results)
- [What didn't work](#-what-didnt-work)
- [Models and data](#-models-and-data)
- [Run it locally](#-run-it-locally)
- [Reproducing the training](#-reproducing-the-training)
- [Repository layout](#-repository-layout)
- [Status](#-status)
- [Credits](#-credits)

---

## 🌍 What is it?

Dream Crafter is a **diffusion world model** of [Craftax-Classic](https://github.com/MichaelTMatthews/Craftax) (the
JAX version of [Crafter](https://github.com/danijar/crafter)), small enough to run in a web page. The play page has
three parts:

| 👀 Watch the AI play | 🎮 Play it yourself | 🔬 Look inside the dream |
|---|---|---|
| Our AI plays a recording of the real game. The dream gets the same keypresses and draws its own version next to it, so you can see what it gets right and wrong. | Take over at any moment. You hold the keys and the network draws everything you see. Try chopping a tree, making a table, crafting a pickaxe. | Live views of the network's work: the denoising passes behind each frame, the map it remembers, and the tiles where it differs from the real game. |

It runs with [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/) on **WebGPU, with a WASM fallback**. On
an M-series laptop it takes **54 ms per frame** (up to 18.5 frames/s), and the game ticks at 8 frames/s. Nothing is
sent to a server.

<div align="center">
<img src="docs/images/play_page.png" alt="The play page: control bar, the dream and the real game side by side" width="820">
</div>

---

## 🧠 How a frame is drawn

<table>
<tr>
<td width="55%"><img src="docs/images/denoising.png" alt="One frame, from random noise to the finished picture in three passes"></td>
<td>

**1. From noise to a picture, in three passes.** Each frame starts as random noise. The denoiser removes it in 3
Euler steps (σ 5 → 0.28 → 0.002 → 0), guided by the last 4 frames, the key that was pressed and the map memory. It is
a **residual** model: it only draws the *change* from the last frame. Without that, training collapsed (one-step pixel
error ~28; with it, 3.4).

</td>
</tr>
<tr>
<td width="55%" align="center"><img src="docs/images/memory.png" alt="The map memory: everything the dream has drawn so far, with the current view boxed" width="300"></td>
<td>

**2. A map memory, so the world stays put.** A model that only sees its last 4 frames forgets a place as soon as it
leaves the screen. Each frame the dream draws is pasted into a world-sized map at the player's position, and read back
when the player walks there again. A small **scoreboard** head predicts the player's move, so the dream tracks its own
position. With memory, tiles are right on return 90% of the time after walking 2 steps away (81% without) and 64%
after 12 steps (56% without).

</td>
</tr>
<tr>
<td colspan="2">

**3. The scoreboard does the bookkeeping.** The same scoreboard predicts the inventory, health, food, drink, energy,
reward and game over from the frames, and the health bars at the bottom of the screen are drawn from its numbers.
One step from real frames it is right 100% of the time about wood after a chop, and 98% about a new pickaxe.

**4. Built on real data.** A symbolic PPO expert (87.5 score on held-out worlds), a human-like player and a random
player recorded 19,456 episodes (5.02M steps). A referee network reads the game state back from pixels (99.64% of tiles right), so
the dream can be graded tile by tile.

</td>
</tr>
</table>

---

## 📊 Results

Full tables, with every source: [`docs/comparison.md`](docs/comparison.md). Write-up: [`docs/writeup.md`](docs/writeup.md).

### Speed: browser world models on the same laptop

| Model | Game | Params | Speed | Runs on your device | Memory of places |
|---|---|---|---|---|---|
| **Dream Crafter (mem_v2)** | Craftax-Classic | **8.1M** | **54 ms/frame, up to 18.5 fps** (WebGPU) | ✅ WebGPU / WASM | ✅ map memory, measured |
| Neural Drive | SuperTuxKart | 130.8M | 723-767 ms/frame, 1.3-1.4 fps (measured, same laptop) | ✅ WebGPU | last 7 frames |
| DIAMOND CS:GO | Counter-Strike | - | ~10 fps (RTX 3090) | local GPU | recent frames |
| Oasis, MineWorld, GameNGen, Matrix-Game, Genie 3 | various | 300M-5B | 3-40 fps | ❌ server GPUs | weak to minutes |

The browser export matches PyTorch: 4 of 35,721 values differ, each by one 8-bit level.

### Memory: walk out, then come back

Same cases for every variant. Higher is better, except LPIPS.

| Variant | PSNR | SSIM | LPIPS | Tile accuracy |
|---|---|---|---|---|
| Copy the last frame (no model) | **22.73** | 0.719 | 0.107 | 0.789 |
| No memory (DIAMOND-style) | 16.74 | 0.667 | 0.145 | 0.711 |
| 16-frame context | 16.49 | 0.615 | 0.153 | 0.712 |
| Map memory, newest wins (mem_v1) | 20.12 | **0.743** | **0.096** | 0.791 |
| **Map memory (mem_v2, shipped)** | 19.43 | 0.708 | 0.109 | **0.807** |

Map memory beats every learned baseline on all four measures (+2.7 to 3.6 dB PSNR). The same extra training without
memory does nothing, and neither does a 4x longer context. Copying the last frame wins on PSNR only because the
returning view overlaps the last one.

### Agents: Craftax-Classic, 1M real steps, from pixels

The standard benchmark. Our numbers come from held-out worlds (256 episodes per seed).

| Method | Params | Reward % | Score % |
|---|---|---|---|
| Human expert † | - | 65.0 | 50.5 |
| Dedieu et al. 2025, best (transformer world model) | 58.5M | 69.66 ± 1.20 | 31.77 ± 1.43 |
| **Ours: model-free (recurrent PPO, 5 seeds)** | ~55M | **55.56 ± 2.14** | **21.31 ± 2.33** |
| Dedieu et al. 2025, best model-free | 55.6M | 55.49 ± 1.33 | 16.77 ± 1.11 |
| Ours: Dyna with our dream (seed 0) | ~63M | 52.88 | 15.66 |
| DreamerV3 † | 201M | 53.2 | 14.5 |
| Dedieu et al. 2025, M2 (+ Dyna) | 60.0M | 43.36 ± 1.84 | 8.85 ± 0.63 |

<sub>† Original Crafter. Scored on training episodes instead of held-out ones, our agents score lower (11.9-16.7);
Dedieu et al. do not say which protocol they used, so the score comparison carries that caveat. Reward % is level
either way.</sub>

Our model-free agent beats the best published model-free agent, with the best score per parameter in the table.
Adding practice in our dream (Dyna) ties our model-free agent on the same seed (15.66 vs 15.68) and beats Dedieu et
al.'s Dyna agent (8.85).

---

## 🧪 What didn't work

We report these as plainly as the wins:

- **Practising only in the dream fails.** An agent trained only on dreamed frames scored ~2, the same as random (1.8).
  Copying the expert scored 43. Inside the dream the better player also earns more reward, so the dream is not being
  exploited; 15-step imagined rollouts just weren't enough to find good play.
- **Dyna has not beaten real play alone.** Gentle dream practice ties it. Strong practice collapses the policy unless
  entropy is raised, and even then it ties at 1M steps.
- **Long dreams drift.** Memory slows the drift but does not stop it. After 1,000 dreamed steps, 20% of terrain tiles
  are right (a frozen frame gets 25%).
- **Made-up items.** The dream invents a diamond 10-27 times per 1,000 frames, depending on the variant.
- **Some controls barely work.** "Make it night" only darkens the screen a little, and "spawn zombie" did nothing
  visible, so the page hides it.

---

## 📦 Models and data

| What | Where | Contents |
|---|---|---|
| 🧠 **Model** | [`Divi19/dream-crafter`](https://huggingface.co/Divi19/dream-crafter) | the dream (`mem_v2.pt`, 8.0M params), the browser ONNX export, the referee, 5 model-free agents, the Dyna agent and the expert policy |
| 🗂️ **Dataset** | [`Divi19/dream-crafter-data`](https://huggingface.co/datasets/Divi19/dream-crafter-data) | 19,456 training episodes (5.02M steps) and 2,048 held-out episodes, stored as actions and seeds, so every frame can be replayed exactly |
| 🎮 **Demo** | [`Divi19/dream-crafter` Space](https://huggingface.co/spaces/Divi19/dream-crafter) | the play page (a static site) |
| 📈 **Logs** | [`results/hub_runs/`](results/hub_runs) | every training log, config, result file and small GIF; [`MANIFEST.json`](results/hub_runs/MANIFEST.json) lists all 451 files, checkpoints included |

---

## 🚀 Run it locally

The play page is a single HTML file plus [`dream.js`](web/play/dream.js). It needs the ONNX model files and the
recordings. Both are kept out of git and come from the Space (log in with `hf auth login` while the repos are
private):

```bash
hf download Divi19/dream-crafter model/denoiser.onnx model/scoreboard.onnx model/model.json assets/replays.json --repo-type space --local-dir web/play
```

Serve the page. The server adds the cross-origin isolation headers that WASM threads need:

```bash
python3 web/bench/serve.py 8766 web/play
```

Open http://localhost:8766. Add `?ep=wasm` to the address to force the CPU.

<details>
<summary><b>Keys</b></summary>

| Action | Key |
|---|---|
| Move | W A S D (or the arrow keys) |
| Do (chop, mine, attack, drink) | Space |
| Sleep | Tab |
| Wait | Q |
| Place a table / stone / furnace / sapling | T / R / F / P |
| Make a wooden / stone / iron pickaxe | 1 / 2 / 3 |
| Make a wooden / stone / iron sword | 4 / 5 / 6 |

</details>

<details>
<summary><b>Export the model yourself</b></summary>

```bash
python -m venv .venv && .venv/bin/pip install torch onnx==1.23.2 onnxruntime==1.32.0 onnxscript pytest && .venv/bin/pip install -e . --no-deps
```

```bash
git clone -q https://github.com/eloialonso/diamond third_party/diamond && git -C third_party/diamond checkout -q 5bcd1599755b4f2fae8e5e079e02f0728e174965
```

Download `dream/mem_v2.pt` from the model repo and export it. This writes `web/play/model/` and prints a parity check
against PyTorch:

```bash
.venv/bin/python scripts/export_dream_onnx.py --weights path/to/mem_v2.pt
```

The export pads the denoiser's first convolution from 15 to 16 input channels, because ONNX Runtime Web's WebGPU
convolution is wrong when the channel count is not a multiple of 4 (`pad_conv_channels` in
[`dream_onnx.py`](src/dreamcrafter/export/dream_onnx.py)). To check that the browser matches PyTorch, and that the
JavaScript memory matches the Python one:

```bash
.venv/bin/python -m pytest tests/test_onnx_export.py tests/test_js_memory.py
```

</details>

---

## 🔁 Reproducing the training

Every model was trained on Google Colab (mostly a single T4 or L4). The full compute log is in
[`docs/compute_ledger.md`](docs/compute_ledger.md).

| Step | What | Notebook / report |
|---|---|---|
| 0 | Setup and speed benchmarks | [`reports/00_setup.ipynb`](reports/00_setup.ipynb) |
| 1 | Expert PPO agent (1B steps, 87.5 held-out score) | [`reports/01_expert.ipynb`](reports/01_expert.ipynb) |
| 2 | Recording the dataset (5.02M steps) | [`reports/02_dataset.ipynb`](reports/02_dataset.ipynb) |
| 3 | Referee: reads the game state from pixels | [`reports/03_referee.ipynb`](reports/03_referee.ipynb) |
| 4 | The dream: residual diffusion, event-weighted fine-tuning | [`reports/04_dream.ipynb`](reports/04_dream.ipynb) |
| 5 | Browser export and the play page | [`web/play/`](web/play) |
| 6 | Map memory (mem_v2, the shipped model) | [`reports/06_memory.ipynb`](reports/06_memory.ipynb) |
| 7 | Can an agent learn from the dream? Copier, practicer, Dyna | [`reports/07_proof.ipynb`](reports/07_proof.ipynb) |

Jobs run on Colab through a worker cell that takes a queue of resumable jobs
([`notebooks/colab/step7_worker.py`](notebooks/colab/step7_worker.py), jobs in [`jobs/`](jobs)).

---

## 🗂️ Repository layout

```
src/dreamcrafter/
  env/            Craftax wrappers, seeds, scenarios, dream controls
  expert/         the symbolic PPO expert
  data/           recorder, dataset shards, exact replay from seeds
  referee/        reads the game state back from pixels
  world_model/    the dream: denoiser, scoreboard, map memory, training
  evals/          skill checks, round-trip memory tests, evaluation suite
  agents/         copier, practicer, dream env, recurrent PPO, Dyna
  export/         ONNX export for the browser
  bench/          Craftax and DIAMOND speed benchmarks
web/play/         the play page (index.html, dream.js)
web/bench/        browser speed bench and a local server
scripts/          ONNX export, play assets, Space build
notebooks/        Colab notebooks and worker cells
jobs/             Colab job definitions (Step 7)
reports/          executed report notebook per step
results/          result files per step; hub_runs/ holds every run's logs
hub/              model and dataset cards, upload scripts
docs/             write-up, comparison tables, compute ledger
tests/            ONNX parity, memory, replay, PPO and more
```

---

## 🧭 Status

- [x] **Steps 0-3:** setup, expert, dataset, referee
- [x] **Step 4:** the dream (residual diffusion, event-weighted fine-tuning)
- [x] **Step 5:** browser export and play page
- [x] **Step 6:** map memory
- [x] **Step 7:** can an agent learn from the dream? (copier, practicer, Dyna at 1M steps)
- [x] Model, dataset and logs on Hugging Face; play page redesign
- [ ] Make the Space, model and dataset public
- [ ] More Dyna seeds at 1M steps

---

## 🙏 Credits

- **Craftax** by Matthews et al. ([paper](https://arxiv.org/abs/2402.16801), [code](https://github.com/MichaelTMatthews/Craftax)), built on **Crafter** by Hafner ([paper](https://arxiv.org/abs/2109.06780)).
- **DIAMOND** by Alonso et al. ([paper](https://arxiv.org/abs/2405.12399), [code](https://github.com/eloialonso/diamond)): the diffusion world model design this builds on.
- **Dedieu et al. 2025**, "Improving Transformer World Models for Data-Efficient RL" ([paper](https://arxiv.org/abs/2502.01591)): the benchmark and the Dyna recipe we compare against.
- **ONNX Runtime Web** runs the model in the browser.

<div align="center"><sub>Every frame on the play page is drawn by the network. None of it comes from the game.</sub></div>
