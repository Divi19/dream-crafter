"""Assembles the static Hugging Face Space for the play page.

  python scripts/build_space.py --out build/space

Copies web/play (page, dream loop, starting frames, replay recordings, exported ONNX model) and writes the
Space README, whose front matter makes it a static Space with the cross-origin isolation headers ONNX
Runtime's WASM backend needs for threads. Run scripts/export_dream_onnx.py and scripts/make_replay_assets.py
first. Upload the folder to a private Space; making it public is the user's call.
"""
import argparse
import json
import pathlib
import shutil

ROOT = pathlib.Path(__file__).resolve().parents[1]
PLAY = ROOT / "web" / "play"
FILES = ["index.html", "dream.js", "assets/start.json", "assets/replays.json",
         "model/model.json", "model/denoiser.onnx", "model/scoreboard.onnx"]

README = """---
title: Dream Crafter
emoji: 🌙
colorFrom: green
colorTo: gray
sdk: static
pinned: false
custom_headers:
  cross-origin-embedder-policy: require-corp
  cross-origin-opener-policy: same-origin
  cross-origin-resource-policy: cross-origin
---

# Dream Crafter

A neural network that has learned to imitate the game Craftax, drawing every frame live in your browser (ONNX Runtime
Web, WebGPU with a WASM fallback). Watch it copy a recording of the real game side by side, then take over and play.

Model: {weights} (step {step}){memory_note}. Known limits: long dreams still drift (after 1,000 steps the terrain
is below a frozen frame); skills such as placing a table or making a pickaxe happen in the dream only part of the
time. Replay mode shows a real recording next to the dream given the same keypresses.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "build" / "space"))
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    missing = [f for f in FILES if not (PLAY / f).exists()]
    assert not missing, f"missing {missing}: run export_dream_onnx.py / make_replay_assets.py first"
    shutil.rmtree(out, ignore_errors=True)
    for f in FILES:
        (out / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(PLAY / f, out / f)
    cfg = json.loads((PLAY / "model" / "model.json").read_text())
    memory_note = (", with a map memory: the dream keeps a picture of the world it has seen, indexed by the player's "
                   "position, so places you walk away from and come back to are remembered" if cfg.get("memory") else "")
    (out / "README.md").write_text(README.format(weights=cfg["weights"], step=cfg["step"], memory_note=memory_note))
    total = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"wrote {out} ({total / 1e6:.1f} MB, {len(FILES) + 1} files)")


if __name__ == "__main__":
    main()
