# Compute ledger

Every Colab run goes here. Rates (units/hr, re-check in Colab's resource panel): T4 1.19, L4 1.71, A100 40GB 5.40, A100 80GB 7.52.

Starting balance: ~1,200 units (pay-as-you-go). Expiry date: _to confirm_.

| Date | Run | GPU | Duration | Units | Outcome |
|---|---|---|---|---|---|
| 2026-11-20 | 00_setup_benchmark (2 runs: 142524 PPO crashed on flax/jax clash; 143648 OK) + MCP hello test | T4 | ~50 min connected (estimate, incl. idle) | ~1.0 (estimate) | Benchmarks done; L4 skipped (no capacity) |

**Total used:** ~1.0 (estimate; check Colab's resource panel for the exact figure)
