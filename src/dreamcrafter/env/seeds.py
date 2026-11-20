"""World-seed conventions, shared by every step of the project.

A Craftax-Classic world is generated from a JAX PRNG key at reset. We keep three
disjoint key families so evaluation never sees a training or dataset world:

  - training (PPO expert, agents): keys split from jax.random.PRNGKey(run_seed),
    run_seed < EVAL_BASE_SEED.
  - evaluation (referee, dream tests, agents): eval_world_keys(n), all derived
    from EVAL_BASE_SEED. Never used for training or for the dataset.
  - dataset (Step 2 recordings): dataset_world_keys(...), derived from DATA_BASE_SEED.

Keys derived from different base seeds are independent 64-bit streams, so the
chance of two families producing the same world key is negligible.
"""

EVAL_BASE_SEED = 1_000_003
DATA_BASE_SEED = 2_000_003


def eval_world_keys(n: int):
    import jax

    return jax.random.split(jax.random.PRNGKey(EVAL_BASE_SEED), n)


def dataset_world_keys(n: int, shard: int = 0):
    import jax

    return jax.random.split(jax.random.fold_in(jax.random.PRNGKey(DATA_BASE_SEED), shard), n)
