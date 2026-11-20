# Dream Crafter: Project Plan

Working name: **Dream Crafter** (rename freely). This file is the single source of truth for the project. It was written at the end of a long planning conversation; everything decided there is captured here. Read it fully before doing anything.

---

## 1. What we're building (one paragraph)

A **diffusion world model** (the "dream") that has learned to imitate the game **Craftax-Classic** (a JAX re-implementation of Crafter, a 2D top-down "mini Minecraft"). There's no game code underneath the dream: a neural network takes the last few frames plus the player's keypress and draws the next frame. People play it **in their browser, on their own device**. On top of that: **memory** so the world doesn't "melt" when you walk away, **dream controls** (buttons like "make it night", "spawn zombies", "drop a diamond"), and an honest **experiment testing whether an agent trained only inside the dream learns real skills**. Everything ships open: code, model, dataset, write-up.

The four deliverables:
1. **The dream:** a browser-playable website with dream-control buttons and a replay mode.
2. **Memory:** the world stays consistent (walk away from a lake, come back, it's still there).
3. **The proof:** copier vs. practicer experiment (see §3.4).
4. **The open package:** code, weights, dataset, reproducible notebooks, write-up including failures.

Framing for launch: **"a world model you can run in a tab, read in an afternoon and retrain on one GPU"** (open and inspectable). Do **not** frame it as "a small Genie"; that invites bad comparisons.

---

## 2. First session: bootstrap (do this yourself)

The user has created a **private GitHub repo `dream-crafter`** (with a README) and started this session in their local clone of it on macOS (if the current folder is not yet a git clone of that repo, clone it here). Steps:

1. **Tools.** Check for `git`, `gh` (GitHub CLI), `uv`, Homebrew. Install missing ones via Homebrew. If Homebrew itself is missing, tell the user (its installer needs their password).
2. **GitHub auth.** If git can't push, run `gh auth login --web` and tell the user to approve the one-time code in their browser. Ask for their GitHub username only if you can't infer it (`gh api user`).
3. **Repo check:** confirm the current folder is a clone of `dream-crafter` with a working remote; clone it only if it isn't.
4. **Colab MCP Server.** Create `.mcp.json` in the repo root with Google's official config, commit it, then tell the user to restart/approve the server in the desktop app:
   ```json
   {
     "mcpServers": {
       "colab-mcp": {
         "command": "uvx",
         "args": ["git+https://github.com/googlecolab/colab-mcp"],
         "timeout": 30000
       }
     }
   }
   ```
   Source: https://github.com/googlecolab/colab-mcp. The README doesn't document how the notebook side connects or authenticates; read the repo's code/docs and figure it out. **Test:** with a Colab notebook open in the user's Chrome, run `print("hello")` through the MCP and confirm the output appears in the notebook.
5. **Save this file** as `PROJECT_PLAN.md` in the repo root, add `.gitignore` (Python, notebooks checkpoints, data, secrets, `.env`), create the repo layout in §7, commit and push.

**Secrets (already exist in Colab Secrets, don't recreate):**
- `HF_WRITE_TOKEN`: Hugging Face write token. Read in notebooks with `from google.colab import userdata; userdata.get("HF_WRITE_TOKEN")`.
- `WANDB_API_KEY`: **not set up yet.** Weights & Biases is optional (live training charts, viewable on a phone). If used, the key comes from wandb.ai/authorize and goes in Colab Secrets.
- `GITHUB_TOKEN`: **not set up yet, and needed before the first Colab run.** The repo is private, so Colab can't clone it without auth. The user creates a fine-grained GitHub token with **read-only Contents access to `dream-crafter` only** and adds it to Colab Secrets as `GITHUB_TOKEN`. (Alternative: make the repo public, which is the user's call.)
- Local Hugging Face access (for pushing the Space from the Mac) may need `hf auth login` with the user's existing write token; uploads from Colab use `HF_WRITE_TOKEN`.
- Never print, log or commit secrets.

**Notebook pattern (every Colab notebook):** read secrets → clone/pull the repo at a pinned commit → install pinned deps → log the git commit hash into the run folder → resume from the latest checkpoint if one exists → run → save results/checkpoints to HF Hub → `runtime.unassign()`.

**Infra troubleshooting:** if the MCP connection drops overnight, check (a) Chrome's Memory Saver sleeping the Colab tab (fix: add `colab.research.google.com` to "Always keep these sites active" in `chrome://settings/performance`) and (b) the Mac sleeping (`pmset`; needs the user's password, and closing a MacBook lid sleeps it).

**Fallback if Colab MCP is flaky:** the official **Google Colab CLI** (`uv tool install google-colab-cli`, `colab auth`, then e.g. `colab run --gpu T4 script.py`, which provisions a VM, runs, retrieves outputs, tears down). Released June 2026, still 0.x; test on a T4 before trusting it. Source: https://github.com/googlecolab/google-colab-cli. The user chose MCP + notebooks as the primary path because notebooks document outputs.

---

## 3. Locked decisions (and why)

### 3.1 The real game: Craftax-Classic
- Package: `craftax` (PyPI; latest 1.7.0 released Oct 27, 2026, actively maintained; MIT). Repo: https://github.com/MichaelTMatthews/Craftax. Pin the version.
- Craftax-Classic is a faithful JAX port of Crafter's rules: 17 actions, 22 achievements, pixel obs **63×63** (9×9 tiles of 7×7 px, map around the player plus health/inventory rows; verify the exact layout), symbolic obs (1345-dim). Runs ~250× faster than original Crafter; PPO with 1B steps finishes in under an hour on one GPU.
- **Why not original Crafter (danijar/crafter):** slow (CPU, one env at a time), old Gym API, install bugs, and **not reproducible from seed + actions** (GitHub issue #36: entities stored in a `set` hashed by memory address, so RNG gets applied to different creatures across runs). Craftax-Classic gives us speed, explicit JAX RNG (replays exact by design; verify), full ground-truth state as arrays (map, position, inventory), and easy state edits for dream controls.
- We no longer need comparability with published original-Crafter numbers because the agent experiment is Fix 1 (§3.4).
- Pad 63×63 → 64×64 for the model (or adapt the network); keep it consistent everywhere.
- **JAX + PyTorch coexist:** set `XLA_PYTHON_CLIENT_PREALLOCATE=false` (and/or a memory fraction) when both share a GPU, or run env/data generation in a separate process.
- **Install gotcha:** `pip install craftax` installs **CPU-only JAX** by default. Install the CUDA build of JAX separately, pinned to versions compatible with Colab's preinstalled PyTorch/CUDA. Verify both frameworks see the GPU in Step 0.
- Craftax-Classic episode time limit is 10,000 steps; keep it consistent across data, evals and agents.
- The expert plays from **symbolic** obs; the recorder renders and stores **pixel** frames from the same state every step (the world model trains on pixels).
- **Evaluate on held-out world seeds** never used in training data, for every test (referee, dream tests, agents).
- Do **not** fork Craftax. If we hit bugs, report or PR upstream.
- Full Craftax (9 floors, dungeons, 43 actions, 130×110 obs) = a possible **version 2** later. Not in scope.

### 3.2 World model base: DIAMOND
- DIAMOND (NeurIPS 2024): pixel-space diffusion world model with EDM, works with as few as **3 denoising steps**, ~13M params total in the Atari setup, already at 64×64, includes reward/termination model and an actor-critic trained in imagination. PyTorch. Repo: github.com/eloialonso/diamond (verify URL and license). **Pull it from upstream at a pinned commit**; only vendor a copy into `third_party/` if we must modify its files (keep license + attribution).
- Train from scratch (no pretrained base exists or is needed; these models are small).
- Add from day one: **context-noise augmentation** (GameNGen trick: noise the conditioning frames during training to reduce drift), training on longer rollouts, and **warm-start sampling** (start denoising from the last frame plus noise instead of pure noise; a tiny browser world model project found pure-noise sampling failed and warm-start fixed it).

### 3.3 Memory: Option 1, then Option 2. Option 3 out.
- **Option 1, "scoreboard" (explicit state heads):** the model also predicts a vector of numbers (inventory counts, health, food, drink, energy; optionally light level) which is fed back as conditioning each step. The HUD/inventory rows are **drawn deterministically from that vector**, so they're always crisp and correct. Fixes crafting, which depends on counting. **Disclose this in the model card.**
- **Option 2, "GPS + photo album" (spatial memory, the memory headline):** a head predicts the player's displacement each step (trained with true position labels from the Craftax state; handles "blocked by tree/water"). Integrate it into a position estimate. Store past views (frames or latents) indexed by position. When the player returns near a stored position, retrieve the stored view(s) and condition the denoiser on them alongside recent frames. Must stay **browser-exportable** (indexing + conditioning only, no custom kernels).
- **Option 3, learned latent memory (SSM/Mamba, like EDELINE):** out of the plan. Mamba kernels don't export cleanly to ONNX. Revisit only as a comparison if Option 2 succeeds and a stronger research story is wanted.
- Baselines to compare memory against: no memory (4-frame context) and a longer frame context.

### 3.4 The agent experiment: Fix 1 (copier vs. practicer)
- Freeze **one mixed dataset** (expert + random + human + rare events; §4 Step 2).
- **Copier:** behavior cloning (supervised imitation of the dataset's actions).
- **Practicer:** actor-critic trained **only inside the dream** (DIAMOND-style imagination RL).
- Test both **in the real game** (Craftax-Classic): many episodes, several training seeds, per-achievement success rates, Crafter score (geometric mean of the 22 success rates), plus random-policy baseline and the data-collection policy as reference.
- The claim, if it holds: "an agent that never touched the real game beats behavior cloning on X." **Never claim to beat the expert that generated the data.** Report results whichever way they come out.
- **Always evaluate in the real game during dream training** (evaluation only, no learning from it). Agents exploit dream glitches; an October 2026 MOBA dream-training paper found dream-only training collapsed to 0% real wins while no in-dream metric tracked the collapse.
- Copier and practicer use the **same network architecture and observations**, and only the 17 real game actions (dream-control events are excluded from agent action spaces).
- Early achievements (collect wood, place table, wake up) are near random-agent level and prove little; emphasize stone-tier and beyond.
- Fix 2 (online 1M-step benchmark vs. published methods) is out of scope; possible later add-on if writing a paper.

### 3.5 Product layer
- **Browser, on-device:** ONNX export → **ONNX Runtime Web** with **WebGPU** and WASM fallback; static Hugging Face Space (free, no GPU server). Target **≥8 Hz** on a typical laptop; Craftax-like fixed tick at ~5–10 Hz. Nearest-neighbor upscaling (pixel art looks intentional).
- **Distillation:** skip unless measured speed is below target (DIAMOND already uses ~3 steps).
- **Dream controls:** extra action IDs (start with `make_night`, `spawn_zombie`, `drop_diamond`) implemented in the real env as state edits in a wrapper, recorded often enough to learn, and exposed as buttons in the browser.
- Browser keyboard mapping matches Craftax-Classic's own play script.
- **Replay mode:** ship recorded real-game sessions; the dream receives the same keypresses and runs side-by-side with the recording. Used for the memory comparison and the demo.
- Live real-vs-dream side-by-side (needs a JavaScript port of Craftax-Classic) is **parked** (§8).

### 3.6 Known hard parts (design for these from the start)
- **Drift:** autoregressive errors compound over long rollouts (context-noise aug, long-rollout training).
- **Memory / world persistence:** the model only sees recent frames (Option 2).
- **HUD/inventory consistency** (Option 1).
- **Long action chains:** crafting means actions matter much later (state vector carries it).
- **Data coverage:** the model can't learn what it never sees (strong expert, noise, rare-event scenarios, human play).
- **Controllability:** the dream must respond correctly to every key, including odd human inputs (action-response test, no-op-heavy data).

---

## 4. Roadmap (ordered; no timings)

Do not move on until "done when" is met. After each step: update `STATUS.md`, write the step's report notebook (§6), push.

| # | Step | What | Done when |
|---|---|---|---|
| 0 | **Setup + benchmark** | Bootstrap (§2). Install craftax + DIAMOND in Colab. Benchmark throughput (Craftax env steps/s, PPO training, DIAMOND training steps/s) on **T4 and L4**; ask before A100. Rescale dataset size and budgets from measured numbers. | Craftax and DIAMOND both run in Colab via the MCP; benchmark table in `reports/00_setup.ipynb`. |
| 1 | **Expert player** | PPO on Craftax-Classic (symbolic obs; Craftax ships PPO baselines, PureJaxRL-style). Kick this off early; it trains on its own while you build Steps 2–3. | Regularly reaches iron tools in Craftax-Classic (report per-achievement rates). |
| 2 | **Record gameplay** | Recorder + dataset (details below). Dream-control events recorded too. Upload to HF Hub (private until launch). | Replaying stored data (RNG key + actions) reproduces frames exactly; dataset card written. |
| 3 | **Referee + tests (eval harness)** | Referee network: frame → per-tile class grid + inventory/vitals readout, trained on real frames with labels from game state. Tests: out-and-back, long-dream quality, action-response, inventory accuracy, made-up-item rate. | Referee is near-perfect on held-out real frames (e.g. ≥99% tile accuracy), so it can be trusted on dream frames. |
| 4 | **First dream (baseline + scoreboard)** | DIAMOND-based model at 64×64, conditioned on last 4 frames + action + state vector; heads for state vector, reward, termination; HUD drawn from state. Context-noise aug, long-rollout training, warm-start sampling. | In the dream you can walk, chop trees, craft a table and wooden pickaxe, and see night fall, with inventory correct per the referee over long rollouts. |
| 5 | **Launch v0** | ONNX export, ONNX Runtime Web (WebGPU + WASM), static HF Space, dream-control buttons, replay mode. **Ask the user before making anything public.** | A stranger can click a link and play. |
| 6 | **Memory** | Option 2 vs. no-memory vs. longer context, measured on out-and-back. Keep it exportable; update the Space. | Clear win on static-tile accuracy at return, across walk lengths. If no clear win, ship the best variant and report honestly. |
| 7 | **The proof** | Fix 1 (§3.4): copier vs. practicer on the same frozen dataset, periodic real-game evals during dream training. | Per-achievement results over many episodes and seeds, reported whichever way they come out. |
| 8 | **Full launch** | 20-second video (melting vs. memory, then a dream-control moment), updated Space, weights, dataset, reproduction notebook, write-up including failure cases. | Everything public (with user approval) and reproducible by someone else. |

### Step 2 details (recorder + data)
- Per step, record: pixel frame, action (incl. dream-control action IDs), reward, done, inventory + vitals, achievements unlocked, player position, local semantic map (tile IDs), light level/time of day, event flags. Per episode: RNG key/seed, policy type, ε.
- Store compactly: frames are cheap to regenerate if replay is exact, so store keys + actions + labels, and optionally compressed frames for training-speed reasons. Verify exact replay first.
- **Mix (starting point; tune after Step 0):** ~50% expert with random-action noise (vary ε), ~20% random/exploratory, ~15–20% rare-event scenarios, plus human play. Lots of no-ops (humans idle). Experts never do dumb things; humans do, and the dream must respond sensibly to weird inputs.
- **Rare-event scenarios** via custom resets/state edits: start in caves, at night, near diamonds/lava, with stone/iron tools, during zombie/skeleton fights.
- **Human data:** the original Crafter human dataset does **not** fit (different worlds and rendering). Human play must come from people playing **Craftax-Classic** with our recorder running (the user and friends). Build a simple recorder-enabled play script and ask the user when ready.
- Initial target 5–10M frames; rescale from the Step 0 benchmark.

### Step 3 details (tests)
- **Out-and-back:** from the same start state, scripted walk N tiles out and back (vary N and direction), run in the real game and the dream; compare **static terrain tiles only** at return (cows/zombies move legitimately).
- **Long-dream quality:** referee-based plausibility over 10/100/1000 steps (valid tiles, stable terrain, no impossible items).
- **Action-response:** each action produces the correct effect (movement, collecting, crafting, placing, sleeping).
- **Inventory accuracy** and **made-up-item rate** (e.g. spurious diamonds).

---

## 5. Compute and Colab rules

- The user has **~1,200 Colab compute units, pay-as-you-go, no subscription.** No background execution: runs need the Colab tab open in Chrome on the user's Mac (it stays on at home). Ask the user to confirm the credit expiry date at the start.
- Rates measured March 2026 (re-check in Colab's resource panel): **T4 1.19, L4 1.71, A100 40GB 5.40, A100 80GB 7.52 units/hr**. Measured training speed in one benchmark: L4 ~2.2× T4, A100 ~6× T4. So A100 is roughly as unit-efficient as L4 and much faster; decide from our own Step 0 benchmark.
- Units are worth ~$0.08–0.10 each, so don't contort the plan to save a few units, but don't waste them either.
- **Rules:**
  1. Debug on T4/L4. Move to A100 only after a short run works end to end.
  2. **Ask the user before** using A100/H100/G4, or before any single run expected to use more than ~20 units.
  3. **Every training run checkpoints often and resumes automatically.** Colab ends sessions without warning (idle timeouts, max VM lifetime; limits unpublished).
  4. **Release the GPU at the end of every notebook:** `from google.colab import runtime; runtime.unassign()`. Never leave idle runtimes.
  5. Keep a **compute ledger** (`docs/compute_ledger.md`): run name, GPU, duration, units, outcome.
- Storage: datasets and checkpoints on the **Hugging Face Hub** (private until launch). Google Drive only for small things (15 GB free limit).
- The original brief estimated ~620 units total including ~20% contingency; rescale after Step 0. Remaining units go to a possible v2.

---

## 6. Documentation rules

- **Notebooks are the record.** Each run/step has a notebook executed with outputs saved and committed (GitHub renders outputs). Strip huge outputs; keep figures and tables.
- **Every training run also writes a run folder** (uploaded to HF Hub): config, full log (everything printed), metrics, sample frames + short dream videos, results summary, checkpoints. W&B logging if the user opts in.
- **Report notebooks** per roadmap step in `reports/` that load saved results and show charts, samples and test scores.
- `STATUS.md`: always current. Current step, what's done, what's running, open questions, latest results.
- Never commit secrets, datasets or checkpoints to git.

---

## 7. Proposed repo layout

```
dream-crafter/
  PROJECT_PLAN.md      # this file
  STATUS.md            # live status for the user
  README.md
  .mcp.json            # Colab MCP config
  pyproject.toml       # pinned deps (craftax, jax, torch, ...)
  src/dreamcrafter/
    env/               # Craftax-Classic wrappers, dream-control events, scenarios, recorder
    data/              # dataset building, replay verification, HF upload
    expert/            # PPO expert
    referee/           # frame -> tiles/inventory classifier
    evals/             # out-and-back, long-dream, action-response, inventory tests
    world_model/       # DIAMOND-based model, state heads, spatial memory
    agents/            # behavior cloning, dream actor-critic
    export/            # ONNX export + checks
  notebooks/           # runnable Colab notebooks per step (checkpoint/resume, release GPU at end)
  reports/             # executed report notebooks per step
  web/                 # browser app (ONNX Runtime Web), HF Space files
  docs/                # compute_ledger.md, model/dataset cards, write-up drafts
  third_party/         # vendored DIAMOND (with license + attribution) if needed
```
Adjust as needed; keep it simple.

---

## 8. Parked (not in the plan; don't start without the user)

- **JavaScript port of Craftax-Classic** for a live real-vs-dream side-by-side in the browser (plus optional donated human gameplay). Needs a rule-parity test suite vs. Craftax (terrain, crafting, inventory, health, day/night must match; creature randomness may differ). Easiest path: generate worlds in Python and ship them as files.
- **Version 2 on full Craftax** (floors/dungeons; going down and back up is a stronger memory test).
- **Fix 2** online 1M-step benchmark (published Craftax-Classic 1M results exist for comparison).
- **Option 3 memory** (SSM/Mamba) as a comparison.
- **Quick Pyodide test:** original Crafter (pure Python) running in the browser as a cheaper live side-by-side stand-in (rules nearly, not exactly, the same as Craftax-Classic).
- Crafter fork / upstreaming the Crafter determinism fix (danijar/crafter issue #36).

---

## 9. Reference facts (verify before citing publicly)

- **Crafter reference scores:** human 50.5%, DreamerV3 14.5%, PPO 4.6%, random 1.6% (Crafter score = geometric mean of 22 achievement success rates).
- **Δ-IRIS on Crafter:** 9.3% at 1M frames, 39.7% at 5M, 42.5% at 10M (Micheli et al. 2024).
- **EDELINE** (NeurIPS 2025; ICML 2025 workshop): diffusion + Mamba world model; claims memory gains incl. Crafter; code at https://github.com/LJH-coding/EDELINE. Uses 4-frame context + Mamba state, 3 Euler steps; ~2.5 days on an RTX 4090 for Atari 100k.
- **Craftax-Classic in world-model research:** Google DeepMind's "Improving Transformer World Models for Data-Efficient RL" (2025) uses it.
- **Existing related projects (positioning):** crafter-rollout-app (browser Crafter play + imagination viewer), camie-crafter (latent Crafter world model with demo path), tiny-real-time-world-model (2.4M-param 64×64 denoiser, ~9.4 MB ONNX, ONNX Runtime Web WebGPU/WASM). "Playable Crafter dream" and "world model in the browser" each exist; our gap is the **combination**: diffusion quality + on-device + persistent memory + dream controls + honest agent test, all open.
- **Google Genie 4** (announced Oct 27, 2026): research preview, no downloadable checkpoint. Context for why an open one is timely; don't compare directly.
- **Colab MCP Server:** https://github.com/googlecolab/colab-mcp (runs locally, needs a Colab tab open in the browser). **Colab CLI:** https://github.com/googlecolab/google-colab-cli (no browser; fallback).

---

## 10. Success tiers (for honest reporting)

- **Minimum win:** playable dream in the browser (walk, chop, day/night).
- **Good win:** crafting chain works in the dream with correct inventory; memory side-by-side clearly better than no-memory.
- **Great win:** practicer beats copier on stone-tier+ achievements in the real game; full open release.

Ship v0 once Step 5's check passes, then iterate.
