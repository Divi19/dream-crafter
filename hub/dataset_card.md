---
license: mit
pretty_name: Dream Crafter gameplay
tags: [craftax, crafter, world-model, reinforcement-learning, imitation-learning]
size_categories: [1M<n<10M]
---

# Dream Crafter gameplay

**5.59M steps of Craftax-Classic play** (craftax 1.7.0), recorded to train the
[Dream Crafter world model](https://huggingface.co/Divi19/dream-crafter). Code:
[github.com/Divi19/dream-crafter](https://github.com/Divi19/dream-crafter). Most of it is from a strong expert, so it
also works for imitation learning or offline RL without training an expert first.

| Split | Episodes | Steps | Shards |
|---|---|---|---|
| `v0` (training) | 19,456 | 5,024,235 | 19 |
| `eval-v0` (held-out worlds) | 2,048 | 569,641 | 2 |

- **Who plays (training steps):** expert 3.30M (a symbolic PPO agent at 87.5 Crafter score on held-out worlds),
  human-like 1.08M, random 0.64M.
- **Scenarios** (episodes started in a set-up situation): none 15,511; zombie fight 609; cave 581; night 568; near
  lava 563; stone tools 553; iron tools 543; near diamond 528.
- Episode length: median 162 steps, 90th percentile 505, 99th 1,849. Every episode runs to the end.
- 32,662 dream-control steps in `v0` (actions 17-19: drop a diamond, make it night, spawn a zombie), used to teach the
  world model those controls. Actions 0-16 are the normal game actions.

## Stored compactly: actions, not frames

The whole dataset is about 3 MB. Each episode stores its world key, episode key, scenario id, policy settings (`policy`, `eps`, `stick`, `idle`,
`p_control`), action sequence, return, achievements and a fingerprint. Frames (63x63 RGB) and labels (inventory, map, reward, done) are
regenerated exactly by replaying the actions in Craftax with the `dreamcrafter` package from the
[project repository](https://github.com/Divi19/dream-crafter) (`pip install -e .` from a clone):

```python
from dreamcrafter.data.dataset import load_shard, episode
from dreamcrafter.data.replay import replay

shard = load_shard("v0/shards/shard_00000.npz")
ep = episode(shard, 0)
out = replay(ep["world_keys"], ep["episode_keys"], ep["actions"].astype("int32"), int(ep["scenario"]))
# out["frame"]: [T+1, 63, 63, 3] uint8; plus inventory, map, reward and done labels
```

Step t uses `fold_in(episode_key, t)`; scenario edits use `fold_in(episode_key, 2**31-1)`. Every episode was replayed
after recording and matched its fingerprint exactly. Rendering is bit-exact on the same device type; CPU and GPU agree
exactly on game state but differ at float rounding in light level and night shading, so render training frames on GPU.

`samples/` holds a few rendered GIFs; `stats.json` in each split has the full counts (actions, achievement rates).
