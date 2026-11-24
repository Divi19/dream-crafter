"""PyTorch vs ONNX Runtime parity for the exported dream (random weights, residual mode).

Needs torch, onnx, onnxruntime (pip install -e .[export] plus torch) and DIAMOND's blocks at
DIAMOND_SRC (default third_party/diamond/src); skipped otherwise.
"""
import os
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
os.environ.setdefault("DIAMOND_SRC", str(ROOT / "third_party" / "diamond" / "src"))

torch = pytest.importorskip("torch")
pytest.importorskip("onnxruntime")
pytest.importorskip("onnx")
if not (pathlib.Path(os.environ["DIAMOND_SRC"]) / "models" / "blocks.py").exists():
    pytest.skip("DIAMOND checkout not found (set DIAMOND_SRC)", allow_module_level=True)


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    from dreamcrafter.export.dream_onnx import export, random_dream

    den, sb = random_dream(0)
    out = tmp_path_factory.mktemp("onnx")
    export(den, sb, out)
    return den, sb, out


def test_parity(exported):
    from dreamcrafter.export.dream_onnx import parity

    den, sb, out = exported
    r = parity(den, sb, out)
    print(r)
    assert r["denoise"] < 1e-4
    # final frames sit on the 8-bit grid; allow a rare one-level flip from float rounding
    assert r["frame"] <= 2 / 255 + 1e-6
    assert r["frame_levels_off"] <= 0.001 * r["pixels_checked"]
    assert r["sb_state_mismatch"] == 0
    assert r["sb_reward"] < 1e-4 and r["sb_end"] < 1e-4


def test_random_dream_is_not_identity(exported):
    """With random weights the change must be non-zero, otherwise parity would be trivially exact."""
    from dreamcrafter.export.dream_onnx import example_inputs
    from dreamcrafter.world_model.model import sample_next

    den, _, _ = exported
    x = example_inputs(den.cfg)
    f = sample_next(den, x["obs"], x["act"], x["state"], generator=torch.Generator().manual_seed(0))
    assert (f - x["obs"][:, -3:]).abs().max() > 0.05


def test_model_json(exported):
    import json

    _, _, out = exported
    info = json.loads((out / "model.json").read_text())
    assert info["residual"] is True and info["context"] == 4 and info["steps"] == 3 and info["sigma_max"] == 5.0


def test_first_conv_is_padded_to_a_multiple_of_4_channels(exported):
    """WebGPU Conv is wrong for input channel counts that are not multiples of 4 (see pad_conv_channels)."""
    import onnx

    _, _, out = exported
    for f in ("denoiser.onnx", "scoreboard.onnx"):
        m = onnx.shape_inference.infer_shapes(onnx.load(str(out / f)))
        dims = {i.name: list(i.dims) for i in m.graph.initializer}
        dims.update({v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in m.graph.value_info})
        convs = [n for n in m.graph.node if n.op_type == "Conv"]
        assert convs
        for n in convs:   # weights shared between convs are not initializers; shape inference covers them
            assert dims[n.input[1]][1] % 4 == 0, (f, n.name, dims[n.input[1]])


@pytest.fixture(scope="module")
def exported_memory(tmp_path_factory):
    from dreamcrafter.export.dream_onnx import export, random_dream

    den, sb = random_dream(0, memory=True)
    out = tmp_path_factory.mktemp("onnx_mem")
    export(den, sb, out)
    return den, sb, out


def test_memory_model_parity(exported_memory):
    """Step 6 map-memory denoiser: obs carries the 4 memory channels first; the scoreboard also returns the move."""
    import json

    from dreamcrafter.export.dream_onnx import parity

    den, sb, out = exported_memory
    r = parity(den, sb, out)
    print(r)
    assert r["denoise"] < 1e-4
    assert r["frame"] <= 2 / 255 + 1e-6 and r["frame_levels_off"] <= 0.001 * r["pixels_checked"]
    assert r["sb_state_mismatch"] == 0
    info = json.loads((out / "model.json").read_text())
    assert info["memory"] is True and info["context"] == 4 and info["sb_context"] == 4


def test_memory_channels_change_the_output(exported_memory):
    """The memory input must reach the network (else the page could feed it anything)."""
    import numpy as np
    import onnxruntime as ort

    from dreamcrafter.export.dream_onnx import example_inputs

    den, _, out = exported_memory
    s = ort.InferenceSession(str(out / "denoiser.onnx"), providers=["CPUExecutionProvider"])
    x = {k: v.numpy() for k, v in example_inputs(den.cfg).items()}
    feed = {"noisy_next": np.zeros((1, 3, 63, 63), np.float32), "sigma": np.array([1.0], np.float32),
            "obs": x["obs"], "act": x["act"], "state": x["state"], "aug": x["aug"]}
    a = s.run(None, feed)[0]
    feed["obs"] = x["obs"].copy()
    feed["obs"][:, :4] = 0
    b = s.run(None, feed)[0]
    assert np.abs(a - b).max() > 1e-3
