# Dream Crafter

A world model you can run in a tab, read in an afternoon and retrain on one GPU.

Dream Crafter is a diffusion world model that has learned to imitate [Craftax-Classic](https://github.com/MichaelTMatthews/Craftax). There's no game code under the dream: a neural network takes the last few frames plus your keypress and draws the next frame, in your browser, on your own device.

Work in progress. See [`PROJECT_PLAN.md`](PROJECT_PLAN.md) for the plan and [`STATUS.md`](STATUS.md) for where things stand.

## Layout

- `src/dreamcrafter/`: env wrappers and recorder, data, expert, referee, evals, world model, agents, ONNX export
- `notebooks/`: runnable Colab notebooks per step
- `reports/`: executed report notebooks per step
- `web/`: browser app and Hugging Face Space files
- `docs/`: compute ledger, model/dataset cards, write-up drafts
