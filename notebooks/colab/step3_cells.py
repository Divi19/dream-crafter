# Step 3 cells for the visible Colab runner (after cell 1 SETUP with REF = "step3/referee").

# ---- 3a. RECORD THE EVALUATION SET: episodes on held-out evaluation worlds (never used for training)
from dreamcrafter.data.build import record_dataset
eval_stats = record_dataset("eval-v0", expert_run="ppo_1B_s0", target_steps=500_000, episodes_per_shard=1024,
                            git_commit=COMMIT, worlds="eval")

# ---- 3b. TRAIN + TEST THE REFEREE: train on dataset v0 frames, test on evaluation-world frames
from dreamcrafter.evals.step3 import load_shards, train_and_test_referee
shards_train, shards_eval = load_shards("v0"), load_shards("eval-v0")
referee, referee_metrics = train_and_test_referee(shards_train, shards_eval, run="referee_v0")

# ---- 3c. VALIDATE THE TESTS: oracle near the referee ceiling, every corruption caught
from dreamcrafter.evals.step3 import validate_tests
validation = validate_tests(referee, shards_eval, run="referee_v0")
