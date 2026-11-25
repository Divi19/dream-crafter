"""The play page's JavaScript MapMemory (web/play/dream.js) matches the Python one (world_model/memory.py):
the same writes (random frames along a walk, both write rules) give the same remembered views. Needs node."""
import json
import pathlib
import shutil
import subprocess

import numpy as np
import pytest

torch = pytest.importorskip("torch")
if shutil.which("node") is None:
    pytest.skip("node not installed", allow_module_level=True)

from dreamcrafter.world_model.memory import MOVES, MapMemory  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]

JS = r"""
const fs = require("fs");
global.window = {};
new Function(fs.readFileSync(process.argv[2], "utf8"))();
const { MapMemory } = window.DreamCrafter;
const t = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
const out = {};
for (const mode of ["newest", "keep"]) {
  const m = new MapMemory(mode);
  const reads = [];
  t.pos.forEach((p, i) => {
    reads.push(Array.from(m.read(p)));
    m.write(Float32Array.from(t.frames[i]), p);
  });
  out[mode] = reads;
}
process.stdout.write(JSON.stringify(out));
"""


@pytest.mark.parametrize("seed", [0])
def test_js_memory_matches_python(tmp_path, seed):
    g = np.random.default_rng(seed)
    T = 12
    pos = [np.array([30, 30])]
    for _ in range(T - 1):        # a walk that also bumps into the map edge clamp sometimes
        pos.append(np.clip(pos[-1] + MOVES[int(g.integers(5))].numpy() * 3, 0, 63))
    frames = (np.round(g.uniform(-1, 1, (T, 3, 63, 63)) * 127.5) / 127.5).astype(np.float32)
    (tmp_path / "t.json").write_text(json.dumps({"pos": [p.tolist() for p in pos],
                                                 "frames": [f.ravel().tolist() for f in frames]}))
    (tmp_path / "run.js").write_text(JS)
    r = subprocess.run(["node", str(tmp_path / "run.js"), str(ROOT / "web/play/dream.js"), str(tmp_path / "t.json")],
                       capture_output=True, text=True, check=True)
    js = json.loads(r.stdout)
    for mode in ("newest", "keep"):
        mem = MapMemory(1, "cpu", mode=mode)
        for i, p in enumerate(pos):
            ref = mem.read(torch.as_tensor(p)[None])[0].numpy().ravel()
            got = np.asarray(js[mode][i], np.float32)
            assert np.abs(ref - got).max() < 1e-6, (mode, i)
            mem.write(torch.as_tensor(frames[i])[None], torch.as_tensor(p)[None])
