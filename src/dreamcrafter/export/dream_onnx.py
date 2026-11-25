"""Export the Step 4 dream (denoiser + scoreboard) to ONNX for the browser play page.

What goes in ONNX and what stays in JavaScript:

  denoiser.onnx  = one call of DreamDenoiser.denoise(): EDM preconditioning (c_in, c_skip, c_out,
                   c_noise), the U-Net, and the residual clamp to [-2, 2]. Graph inputs are exactly
                   denoise()'s arguments, so the browser cannot get the preconditioning wrong.
  scoreboard.onnx = Scoreboard.predict(): next 16 HUD numbers (argmax), reward, P(game over).

  JavaScript (web/play/dream.js) = the Euler sampler from sample_next() (3 steps, sigma_max 5,
                   or a lower sigma_max as "warm start"), the noise draw, adding the change to the
                   last context frame and quantizing to 8 bit, pasting the HUD drawn from the
                   scoreboard numbers, and shifting the context window. These are a few scalar
                   loops per frame, and keeping them in JS lets the page change steps/sigma live.

Shapes are fixed at batch 1 (one player). All images are float32 in [-1, 1], channels first,
63x63; obs is the K context frames stacked oldest first ([1, 3K, 63, 63]). With the Step 6 map memory
the denoiser's obs starts with 4 more channels, the remembered view at the next position (picture + seen
mask, world_model/memory.py; the page keeps the memory in JavaScript), so it is [1, 4 + 3K, 63, 63]. The
scoreboard always sees its own (last 4) frames without the memory.

  denoiser.onnx   inputs  noisy_next f32 [1,3,63,63], sigma f32 [1], obs f32 [1,(4+)3K,63,63],
                          act i64 [1,4] (the last 4 actions, newest last), state i64 [1,16] (HUD
                          numbers at the last context frame), aug f32 [1] (context-noise level, 0)
                  output  denoised f32 [1,3,63,63]  (the predicted change in residual mode)
  scoreboard.onnx inputs  obs f32 [1,12,63,63], act i64 [1] (the newest action), state i64 [1,16]
                  outputs next_state i64 [1,16], reward f32 [1], end f32 [1] (probability),
                          move i64 [1] (position change class, index into memory.MOVES)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from dreamcrafter.world_model.hud import N_SLOTS
from dreamcrafter.world_model.model import DreamConfig, DreamDenoiser, build_sigmas
from dreamcrafter.world_model.scoreboard import Scoreboard, load_scoreboard

H = W = 63
OPSET = 17
DEN_INPUTS = ["noisy_next", "sigma", "obs", "act", "state", "aug"]
SB_INPUTS = ["obs", "act", "state"]


class DenoiseStep(nn.Module):
    def __init__(self, den: DreamDenoiser):
        super().__init__()
        self.den = den

    def forward(self, noisy_next, sigma, obs, act, state, aug):
        return self.den.denoise(noisy_next, sigma, obs, act, state, aug)


class ScoreboardStep(nn.Module):
    def __init__(self, sb: Scoreboard):
        super().__init__()
        self.sb = sb

    def forward(self, obs, act, state):
        o = self.sb(obs, act, state)
        return o["next_state"].argmax(-1), o["reward"], torch.sigmoid(o["end"]), o["move"].argmax(-1)


def random_dream(seed: int = 0, memory: bool = False) -> tuple[DreamDenoiser, Scoreboard]:
    """Randomly initialised residual dream, for wiring things up before real weights exist.
    DreamDenoiser zero-initialises its output conv (the network starts as "no change"); here it gets
    small random weights instead, so the output depends on every input and parity checks mean something.
    memory=True: the Step 6 map-memory denoiser (4 more input channels)."""
    torch.manual_seed(seed)
    cfg = DreamConfig(residual=True, sigma_offset_noise=0.0, memory=memory)
    den, sb = DreamDenoiser(cfg), Scoreboard(cfg.context, cfg.num_actions)
    nn.init.normal_(den.inner.conv_out.weight, std=0.05)
    return den.eval(), sb.eval()


def load_dream(weights: str | Path) -> tuple[DreamDenoiser, Scoreboard, dict]:
    """Load a training checkpoint (weights_<step>.pt from world_model/train.py)."""
    st = torch.load(weights, map_location="cpu", weights_only=False)
    cfg = DreamConfig(**st["config"]["dream"])
    den, sb = DreamDenoiser(cfg), Scoreboard(min(cfg.context, 4), cfg.num_actions)
    den.load_state_dict(st["den"])
    load_scoreboard(sb, st["sb"], log=lambda m: None)
    return den.eval(), sb.eval(), {"step": st.get("step"), "dream": st["config"]["dream"]}


def example_inputs(cfg: DreamConfig, seed: int = 0, sb_context: int = 4) -> dict:
    """Plausible inputs: frames on the 8-bit grid in [-1, 1], valid actions and HUD numbers. "obs" is the
    denoiser's input (memory channels first, if any: a picture in [-1, 1] and a 0/1 seen mask); "obs_sb" is
    the scoreboard's (its last sb_context frames)."""
    g = torch.Generator().manual_seed(seed)
    K = cfg.context
    frames = torch.randint(0, 256, (1, 3 * K, H, W), generator=g).float() / 127.5 - 1
    obs = frames
    if cfg.memory:
        pic = torch.randint(0, 256, (1, 3, H, W), generator=g).float() / 127.5 - 1
        seen = (torch.rand(1, 1, H, W, generator=g) > 0.5).float()
        obs = torch.cat([pic * seen, seen, frames], 1)
    return {
        "obs": obs,
        "obs_sb": frames[:, -3 * sb_context:],
        "act": torch.randint(0, 17, (1, K), generator=g),
        "state": torch.randint(0, 10, (1, N_SLOTS), generator=g),
        "aug": torch.zeros(1),
    }


def pad_conv_channels(path: str | Path, multiple: int = 4) -> list[str]:
    """Pad every Conv whose input channel count is not a multiple of `multiple` with zero channels (a Pad node on
    its input and zero weights for the new channels), in place. The output is mathematically unchanged.

    Why: ONNX Runtime Web's WebGPU Conv (onnxruntime-web 1.2x) returns wrong values when the input channel count
    is not a multiple of 4. Measured on one 3x3 Conv: 15 channels -> max relative error 1.6 vs WASM, at 63x63 and
    64x64 alike; 12, 16 and 64 channels -> ~1e-6. The denoiser's first conv has 4 context frames + the noisy
    frame = 15 channels, which turned every WebGPU dream frame into noise. Returns the padded nodes' names."""
    import onnx
    from onnx import helper, numpy_helper

    m = onnx.load(str(path))
    inits = {i.name: i for i in m.graph.initializer}
    padded, new_nodes = [], []
    for node in m.graph.node:
        w = inits.get(node.input[1]) if node.op_type == "Conv" and len(node.input) > 1 else None
        if w is None or w.dims[1] % multiple == 0:
            new_nodes.append(node)
            continue
        if any(a.name == "group" and a.i != 1 for a in node.attribute):
            raise ValueError(f"{node.name}: grouped conv, not padded")
        wa = numpy_helper.to_array(w)
        extra = -wa.shape[1] % multiple
        w.CopyFrom(numpy_helper.from_array(np.concatenate([wa, np.zeros((wa.shape[0], extra, *wa.shape[2:]), wa.dtype)], 1), w.name))
        pads_name, out_name = f"{node.name}/channel_pads", f"{node.name}/channel_padded"
        m.graph.initializer.append(numpy_helper.from_array(np.array([0, 0, 0, 0, 0, extra, 0, 0], np.int64), pads_name))
        new_nodes.append(helper.make_node("Pad", [node.input[0], pads_name], [out_name], name=f"{node.name}/channel_pad"))
        node.input[0] = out_name
        new_nodes.append(node)
        padded.append(node.name)
    del m.graph.node[:]
    m.graph.node.extend(new_nodes)
    onnx.checker.check_model(m)
    onnx.save(m, str(path))
    return padded


def export(den: DreamDenoiser, sb: Scoreboard, out_dir: str | Path, meta: dict | None = None) -> dict:
    """Write denoiser.onnx, scoreboard.onnx and model.json (config the page needs) to out_dir."""
    if not den.cfg.residual:
        raise ValueError("the play page implements the residual sampler only (DreamConfig(residual=True))")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    den, sb = den.eval().cpu(), sb.eval().cpu()
    x = example_inputs(den.cfg, sb_context=sb.context)
    noisy = torch.randn(1, 3, H, W)
    sigma = torch.tensor([1.0])
    with torch.no_grad():
        torch.onnx.export(DenoiseStep(den), (noisy, sigma, x["obs"], x["act"], x["state"], x["aug"]),
                          str(out / "denoiser.onnx"), input_names=DEN_INPUTS, output_names=["denoised"],
                          opset_version=OPSET, dynamo=False)
        torch.onnx.export(ScoreboardStep(sb), (x["obs_sb"], x["act"][:, -1], x["state"]), str(out / "scoreboard.onnx"),
                          input_names=SB_INPUTS, output_names=["next_state", "reward", "end", "move"],
                          opset_version=OPSET, dynamo=False)
    padded = {f: pad_conv_channels(out / f) for f in ("denoiser.onnx", "scoreboard.onnx")}
    info = {"context": den.cfg.context, "sb_context": sb.context, "num_actions": den.cfg.num_actions,
            "residual": den.cfg.residual, "memory": den.cfg.memory, "mem_mode": den.cfg.mem_mode,
            "sigma_data": den.cfg.sigma_data, "sigma_offset_noise": den.cfg.sigma_offset_noise,
            "steps": 3, "sigma_min": 2e-3, "sigma_max": 5.0, "rho": 7.0,
            "webgpu_conv_channel_padding": padded, **(meta or {})}
    (out / "model.json").write_text(json.dumps(info, indent=1))
    return info


# ---------------------------------------------------------------- parity: PyTorch vs ONNX Runtime

def ort_sample_next(sess, obs: np.ndarray, act: np.ndarray, state: np.ndarray, noise: np.ndarray,
                    steps: int = 3, sigma_max: float = 5.0) -> np.ndarray:
    """The residual Euler sampler exactly as web/play/dream.js runs it, driving denoiser.onnx.
    noise is the standard-normal draw [1, 3, 63, 63]."""
    sigmas = build_sigmas(steps, sigma_max=sigma_max).numpy().astype(np.float32)
    x = noise.astype(np.float32) * sigmas[0]
    aug = np.zeros(1, np.float32)
    for s, s_next in zip(sigmas[:-1], sigmas[1:]):
        den = sess.run(None, {"noisy_next": x, "sigma": np.array([s], np.float32), "obs": obs, "act": act,
                              "state": state, "aug": aug})[0]
        x = x + (x - den) / s * (s_next - s)
    base = obs[:, -3:]
    return (np.round((np.clip(base + x, -1, 1) + 1) * 127.5) / 127.5 - 1).astype(np.float32)


def parity(den: DreamDenoiser, sb: Scoreboard, out_dir: str | Path, seeds=(0, 1, 2)) -> dict:
    """Same inputs and noise through PyTorch and ONNX Runtime (CPU). Returns max abs diffs:
    one denoise() call, the full 3-step frame (on the 8-bit grid, so 1 level = 2/255), and the
    scoreboard outputs."""
    import onnxruntime as ort

    from dreamcrafter.world_model.model import sample_next

    out = Path(out_dir)
    so = ort.SessionOptions()
    so.log_severity_level = 3
    s_den = ort.InferenceSession(str(out / "denoiser.onnx"), so, providers=["CPUExecutionProvider"])
    s_sb = ort.InferenceSession(str(out / "scoreboard.onnx"), so, providers=["CPUExecutionProvider"])
    r = {"denoise": 0.0, "frame": 0.0, "frame_levels_off": 0, "sb_state_mismatch": 0, "sb_reward": 0.0, "sb_end": 0.0}
    for seed in seeds:
        x = example_inputs(den.cfg, seed, sb_context=sb.context)
        npx = {k: v.numpy() for k, v in x.items()}
        g = torch.Generator().manual_seed(1000 + seed)
        noisy = torch.randn(1, 3, H, W, generator=g) * 2
        sigma = torch.tensor([0.7])
        with torch.no_grad():
            ref = den.denoise(noisy, sigma, x["obs"], x["act"], x["state"], x["aug"]).numpy()
        got = s_den.run(None, {"noisy_next": noisy.numpy(), "sigma": sigma.numpy(), **{k: npx[k] for k in ("obs", "act", "state", "aug")}})[0]
        r["denoise"] = max(r["denoise"], float(np.abs(ref - got).max()))

        # full frame: sample_next draws its noise with torch.randn(generator); draw the same here
        noise = torch.randn(1, 3, H, W, generator=torch.Generator().manual_seed(2000 + seed))
        ref_f = sample_next(den, x["obs"], x["act"], x["state"], steps=3,
                            generator=torch.Generator().manual_seed(2000 + seed)).numpy()
        got_f = ort_sample_next(s_den, npx["obs"], npx["act"], npx["state"], noise.numpy())
        d = np.abs(ref_f - got_f)
        r["frame"] = max(r["frame"], float(d.max()))
        r["frame_levels_off"] += int((d > 1e-4).sum())

        with torch.no_grad():
            ns, rew, end, mv = ScoreboardStep(sb)(x["obs_sb"], x["act"][:, -1], x["state"])
        g_ns, g_rew, g_end, g_mv = s_sb.run(None, {"obs": npx["obs_sb"], "act": npx["act"][:, -1], "state": npx["state"]})
        r["sb_state_mismatch"] += int((ns.numpy() != g_ns).sum()) + int((mv.numpy() != g_mv).sum())
        r["sb_reward"] = max(r["sb_reward"], float(np.abs(rew.numpy() - g_rew).max()))
        r["sb_end"] = max(r["sb_end"], float(np.abs(end.numpy() - g_end).max()))
    r["pixels_checked"] = len(seeds) * 3 * H * W
    return r

