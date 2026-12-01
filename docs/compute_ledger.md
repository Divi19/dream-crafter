# Compute ledger

Every Colab run goes here. Rates (units/hr, re-check in Colab's resource panel): T4 1.19, L4 1.71, A100 40GB 5.40, A100 80GB 7.52.

Starting balance: ~1,200 units (pay-as-you-go). Expiry date: _to confirm_.

| Date | Run | GPU | Duration | Units | Outcome |
|---|---|---|---|---|---|
| 2026-11-20 | 00_setup_benchmark (2 runs: 142524 PPO crashed on flax/jax clash; 143648 OK) + MCP hello test | T4 | ~50 min connected (estimate, incl. idle) | ~1.0 (estimate) | Benchmarks done; L4 skipped (no capacity) |
| 2026-11-20 | 01_expert ppo_100M_s0, session 1 (died silently at ~26-36M steps) | T4 | ~30 min training; runtime time until disconnect unknown | ~0.6-1.5 (estimate) | Checkpoint at 26.2M saved |
| 2026-11-21 | Reading results from the Hub | CPU | ~10 min | ~0.02 | - |
| 2026-11-21 | 01_expert ppo_100M_s0, session 2 (resumed from 26.2M to 98.3M + 2 evals) | T4 | ~37 min | ~0.75 | Done: held-out score 59.5%, iron pickaxe 42% |

| 2026-11-21 | 01_expert ppo_1B_s0 (01:49-04:08 UTC, finished) + replay GPU check + Step 2 dry run (concurrent) + chained v0 recording (shard 0), then idle until Colab's idle timeout disconnected it | L4 | ~2.3 h training + unknown idle time (est. up to ~1.5 h) | ~4-6.5 (estimate) | Expert done: held-out score 87.5-88%; recording interrupted after 1 shard |
| 2026-11-21 | Visible runner notebook: resume check (expert already done), v0 recording shards 1-18 + stats/samples/card, results collection | L4 | ~30 min | ~0.9 | Dataset v0 done: 5.02M steps, 19,456 episodes, all replay-verified |

| 2026-11-21 | Step 3: eval-v0 recording, referee v0 (train + test), test validation, diagnosis, referee v1 (train + test), re-validation | L4 | ~1.7 h | ~3 (estimate) | Referee v1: 99.64% held-out tile accuracy; tests validated |
| 2026-11-21 | Fresh runtime auto-reconnected after a session reset; used only to save the notebook, then released | L4 | ~12 min | ~0.35 | - |

| 2026-11-21 | Step 4: frame cache (1.5M frames) + dream_check (1,500 steps) + dream_v0 (stopped by the user after it collapsed; ran ~12.5k+ steps, then kept running) | L4 | ~3-5 h (estimate; includes the time it ran on after collapsing) | ~5-9 (estimate) | Failed: quality peaked at 7.5k steps, then collapsed |
| 2026-11-21 | Precision test, first attempt (session stopped during the cache build) | L4 | ~15 min | ~0.4 (estimate) | No result |
| 2026-11-21 | Precision test: fp32 vs bf16, 1,500 steps each (+ ~5 min idle after the notebook save failed, then released by hand) | L4 | ~50 min | ~1.4 | Precision ruled out (both ~27-28 one-step error vs 4.1 for copying) |
| 2026-11-22 | Check run of the residual fix: 10k steps + bulk dream speed; released itself | L4 | ~85 min | ~2.4 | Fixed: one-step error 3.9 at 10k steps (copying 4.1; old model ~28). Bulk dream speed 230 frames/s |
| 2026-11-22/23 | Step 4 main run dream_v1: 1.5M-frame cache (11 min) + 40k of 60k steps with tests every 10k; stopped by the (old, noise-sensitive) stop rule at 40k; released itself, confirmed "No active sessions" | L4 | 5.18 h | ~10.1 | One-step error 1.8 (copying ~4); 100-step terrain 0.56 -> 0.54 -> 0.51 (16 episodes) tripped the rule |
| 2026-11-23 | dream_v1 re-check: weights at 8.5k/18.8k/29.4k/39.8k re-tested on 64 episodes with standard errors (setup ~3 min + 10.7 min); released itself, confirmed "No active sessions" | L4 | ~16 min | ~0.5 | 100-step terrain (cold) 0.34 / 0.45 / 0.52 / 0.42 (+-0.03): peaked near 30k, real drop by 40k; warm start flat 0.46-0.50 |
| 2026-11-23 | dream_v1 final evaluation at the 29,356 weights: 1000-step dreams cold + warm, clips (setup ~3 min + 11.3 min); released itself, confirmed "No active sessions" | L4 | ~15 min | ~0.5 | Beats copying the last frame at 10 steps (0.75 vs 0.60); level by 1000 steps; action response at copy level |
| 2026-11-23 | dream_v1 skill check at 29,356: chop/table/pickaxe/walk/night from 96 real eval episodes (setup ~3 min + 5.0 min); released itself, confirmed "No active sessions" | L4 | ~9 min | ~0.3 | Pass (cold): chop 19%, table 2%, pickaxe 19%, walk 15%, night 56%; real 100%, frozen ~0% |
| 2026-11-23 | dream_v1 skill diagnosis at 29,356: one step from real frames, scoreboard vs drawing (setup ~3 min + 3.3 min); released itself, confirmed "No active sessions" | L4 | ~7 min | ~0.2 | Scoreboard right (chop 100%, pickaxe 96%); drawing never shows a placed table; one walk step good, drift over many |
| 2026-11-23 | dream_v2: 1.5M-frame cache (11.5 min) + 10k-step event-weighted fine-tune from dream_v1 29,356 + final evaluation + skill check + diagnosis; released itself, confirmed "No active sessions" | L4 | 1.77 h | ~3.4 | Skills up (table 2% -> 40%, pickaxe 19% -> 56%, chop 19% -> 38%, night 56% -> 73%); 1000-step terrain down (0.25 -> 0.18), made-up diamonds up (13 -> 31 per 1k) |
| 2026-11-23 | dream_v3 start attempt: no L4 available, Colab attached a T4 instead; released by hand before any work, confirmed "No active sessions" | T4 | ~5 min | ~0.1 | Nothing run; dream_v3 waits for an L4 |
| 2026-11-23 | T4 check for dream_v3, first try: 300k-frame cache (9.5 min), then out of GPU memory at 8 steps per clip, batch 32; released itself, confirmed "No active sessions" | T4 | ~15 min | ~0.3 | Led to backward-per-step (same gradients, far less memory) |
| 2026-11-23 | T4 check for dream_v3, second try with backward-per-step: 300k cache (9.6 min) + 300 fp16 steps + 60 fp32 steps; released itself, confirmed "No active sessions" | T4 | ~25 min | ~0.5 | fp16 stable (no NaN, loss 0.024-0.027), one-step error 3.35 -> 3.21, 0.73 steps/s (fp32 0.52), peak memory 2.7 GB; full dream_v3 ~5 h |
| 2026-11-23 | dream_v3 on a T4 (fp16): 1.5M-frame cache + 10k-step fine-tune with 8 autoregressive steps (12:18-16:32 UTC) + final evaluation; the kernel then died at the skill check start (likely out of the VM's 12.7 GB RAM), its release never ran, the T4 sat idle ~1 h until I terminated it, confirmed "No active sessions" | T4 | ~5.75 h (incl. ~1 h idle) | ~6.6 | Drift not fixed: 1000-step terrain 0.16 (v2 0.18); made-up diamonds 31 -> 17 per 1k |
| 2026-11-23 | dream_v3 skill check + diagnosis rerun in a fresh kernel (setup + ~20 min); released itself, confirmed "No active sessions" | T4 | ~25 min | ~0.5 | Cold pass: table 50%, pickaxe 54%, chop 33%, night 63%, walk 13% (v2 within noise) |
| 2026-11-24 | Step 5: build the private HF Space (ONNX export of dream_v3, 3 replay recordings, upload); runtime deleted by hand, Colab showed "Reconnect" | CPU | ~10 min | ~0 (CPU runtime) | Space `Divi19/dream-crafter` (private) plays at 8 frames/s on WebGPU |

| 2026-11-24 | Step 6 mem_v1, first try: cache with positions (~20 min) + ~5k steps; crashed at the step-5000 eval clip (context positions not passed); about 220 steps and the cache rebuild lost | T4 | ~2.7 h | ~3.1 (incl. ~0.6 lost) | Bug fixed, clip made non-fatal |
| 2026-11-24 | Second notebook opened by mistake, asked for secret access; declined and its runtime deleted | T4 | ~2 min | ~0.04 | - |
| 2026-11-24 | Step 6 mem_v1, resumed from checkpoint 4777: cache rebuild + steps 4777-10000 + final evaluation; released itself (Colab shows Reconnect) | T4 | ~3.4 h | ~3.9 | Cold out-and-back 0.700 -> 0.793 (all distances up); long dreams unchanged; warm out-and-back 0.785 -> 0.733 |

| 2026-11-24 | Step 6 write-rule comparison on mem_v1 at 10k (newest vs keep, cold); released itself (Colab shows Reconnect) | T4 | ~22 min (incl. ~3 min allocating) | ~0.4 | keep 0.810 vs newest 0.797 out-and-back |

| 2026-11-24 | ~5 h of retries: Colab had no T4 or L4 free ("No backend with GPU available", also on a second account) | - | - | 0 | Led to chaining queued runs in one cell (cell 22) |
| 2026-11-24/25 | Step 6 mem_v2 in a second notebook (Untitled16) in parallel with the chain: cache + 5k-step "keep" fine-tune from mem_v1 + final evaluation; one failed start (secret request timed out, ~2 min); released itself (Colab shows Reconnect) | T4 | ~3.4 h | ~3.9 | Cold out-and-back 0.803 (mem_v1 0.793); 1000-step terrain 0.155 -> 0.201; made-up diamonds 11.6 -> 27 per 1k |

| 2026-11-24/25 | Step 6 nomem_v1 (control, no memory) in the scratchpad: cache + 10k steps + final evaluation; the old single-run cell had been queued, so it released the GPU instead of continuing to ctx16_v1 | T4 | ~5.2 h | ~6.0 | Cold out-and-back 0.708 (dream_v3 0.700, mem_v1 0.793): the gain is the memory's |

| 2026-11-25 | Step 6 chain (cell 22) in the scratchpad: cache + ctx16_v1 10k steps + final evaluation; skipped nomem_v1 and mem_v2 (already done); released itself (Colab shows Reconnect) | T4 | ~5.5 h | ~6.3 | Cold out-and-back 0.699: 16 frames of context do not help; memory wins |

| 2026-11-25 | Update the private Space to mem_v2 (ONNX export with parity check, replay recordings, upload); runtime deleted by hand | CPU | ~3 min | ~0 (0.08/h) | Space runs mem_v2 with the map memory |

| 2026-11-25 | Step 7 worker session 1 (cell 24, one T4 held for queued jobs): job 00 check, 01 cache + speed test, 02 copier (stopped by hand: 2.4 steps/s from random disk reads), 02b copier 3 seeds, 03 practicer seed 0, 04 practicer seed 1 up to update 1,375; the runtime ended at ~08:30 UTC when the user's laptop died (browser disconnected) | T4 | ~8.3 h | ~9.5 | Copier 44.7 / 42.2 / 43.0; practicer seed 0 2.11 |
| 2026-11-25 | Step 7 worker session 2: cache rebuild, practicer seed 1 resumed at update 1,325 from its HF checkpoint, job 05 in-dream check, job 06 random baseline + summary; released by the STOP file, confirmed "0 active sessions" | T4 | ~1.4 h | ~1.6 | Practicer seed 1 2.28; random 1.78; the copier also earns the most reward inside the dream |

| 2026-11-26/30 | Step 7b model-free core, 1M steps, seeds 0-4 (jobs 20c, 61-64) | T4 | ~7.5 h (~90 min each) | ~8.6 | Held-out 21.31 +- 2.33 / 55.56% reward |
| 2026-11-26/29 | Step 7b Dyna pilots 3, 5, 6 at 400k (jobs 32, 34, 66) | T4 | 11.6 h (201 + 235 + 259 min) | ~13.3 | 8.35 / 7.06 / 8.04; none beats model-free (8.70) |
| 2026-11-25/30 | Step 7b other jobs: dream checks (10), scoreboard (15), Dyna pilots 1, 2, 4, practicer sweep (40-42), round trip (50), three lost 1M Dyna runs | T4 | not logged per job | not logged | Pilot 4 collapsed; the lost runs led to resumable checkpoints |
| 2026-11-30/12-01 | Step 7b job 67: Dyna 1M, pilot-6 settings, seed 0, resumed twice after disconnects | T4 | ~11 h | ~12.7 | Held-out 15.66 / 52.88%, ties model-free seed 0 |

**Rate correction (2026-11-23):** Colab's Resources panel shows the L4 at **~1.94 units/h**; rows above used 1.71, so L4 rows are ~13% low. Balance on 2026-11-23: 603.95 units available (from the panel, during dream_v1); 586.55 after dream_v3; 579.12 on 2026-11-24 after mem_v1 and the write-rule comparison; 562.46 on 2026-11-25 after nomem_v1, mem_v2 and ctx16_v1, 0 active sessions (Step 6 runs total: 24.1 units). 551.12 on 2026-11-25 after Step 7, 0 active sessions (Step 7 total: 11.3 units).

**Total used:** ~48-57 units (estimates, L4 rows corrected to 1.94/h; check Colab's resource panel for the exact figure) Step 7b: ~35 units logged above plus the unlogged jobs; the Colab resources panel has the exact balance.
