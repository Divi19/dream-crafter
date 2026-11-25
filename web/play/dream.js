// The dream loop in the browser: Euler sampler (residual mode) + scoreboard + HUD, driving the two
// ONNX graphs exported by scripts/export_dream_onnx.py. Mirrors sample_next() and DreamModel.dream()
// in src/dreamcrafter/world_model/; ort_sample_next() in export/dream_onnx.py is the Python twin
// used for the parity check.
(() => {
"use strict";

const H = 63, W = 63, PIX = 3 * H * W;

// Craftax-Classic's own play script (craftax_classic/play_craftax_classic.py, KEY_MAPPING)
const KEYS = {
  KeyQ: [0, "Q", "noop"], KeyA: [1, "A", "left"], KeyD: [2, "D", "right"], KeyW: [3, "W", "up"],
  KeyS: [4, "S", "down"], Space: [5, "Space", "do (interact)"], Tab: [6, "Tab", "sleep"],
  KeyR: [7, "R", "place stone"], KeyT: [8, "T", "place table"], KeyF: [9, "F", "place furnace"],
  KeyP: [10, "P", "place sapling"], Digit1: [11, "1", "make wood pickaxe"], Digit2: [12, "2", "make stone pickaxe"],
  Digit3: [13, "3", "make iron pickaxe"], Digit4: [14, "4", "make wood sword"], Digit5: [15, "5", "make stone sword"],
  Digit6: [16, "6", "make iron sword"],
};
const ACTION_NAMES = [];
for (const [, [a, , name]] of Object.entries(KEYS)) ACTION_NAMES[a] = name;
// Dream controls (src/dreamcrafter/env/dream_controls.py): extra actions recorded in the real game as state edits,
// so the model learned them like any other key. Exposed as buttons on the page.
const CONTROLS = [[17, "make night"], [18, "spawn zombie"], [19, "drop diamond"]];
for (const [a, name] of CONTROLS) ACTION_NAMES[a] = name;

function b64ToU8(s) {
  const bin = atob(s);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

// uint8 HWC [63,63,3] -> float CHW in [-1, 1]
function hwcToChw(u8, off = 0) {
  const out = new Float32Array(PIX);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) for (let c = 0; c < 3; c++)
    out[c * H * W + y * W + x] = u8[off + (y * W + x) * 3 + c] / 127.5 - 1;
  return out;
}

// EDM / Karras schedule, as build_sigmas() in model.py (float32 like torch)
function buildSigmas(steps, sigmaMin, sigmaMax, rho) {
  const s = [];
  const a = Math.pow(sigmaMax, 1 / rho), b = Math.pow(sigmaMin, 1 / rho);
  for (let i = 0; i < steps; i++) {
    const lin = steps === 1 ? 0 : i / (steps - 1);
    s.push(Math.fround(Math.pow(a + lin * (b - a), rho)));
  }
  s.push(0);
  return s;
}

function gaussian(n) {
  const out = new Float32Array(n);
  for (let i = 0; i < n; i += 2) {
    const u = 1 - Math.random(), v = Math.random();
    const r = Math.sqrt(-2 * Math.log(u));
    out[i] = r * Math.cos(2 * Math.PI * v);
    if (i + 1 < n) out[i + 1] = r * Math.sin(2 * Math.PI * v);
  }
  return out;
}

const quantize = (v) => Math.round((Math.min(1, Math.max(-1, v)) + 1) * 127.5) / 127.5 - 1;

class Hud {
  constructor(h) {
    this.base = b64ToU8(h.base);        // [14, 63, 3]
    this.tiles = b64ToU8(h.tiles);      // [16, 10, 7, 7, 3]
    this.positions = h.positions;       // [[row, col], ...] tile positions per slot
    this.t = h.tile;
  }
  // HUD rows drawn from the 16 numbers into a CHW float frame (rows hudTop..62), as compose_hud()
  paste(frame, values, hudTop) {
    const t = this.t, rows = H - hudTop;
    const hud = this.base.slice();
    for (let slot = 0; slot < 16; slot++) {
      const v = Math.max(0, Math.min(9, Number(values[slot])));
      const [r, c] = this.positions[slot];
      const src = (slot * 10 + v) * t * t * 3;
      for (let y = 0; y < t; y++) for (let x = 0; x < t; x++) for (let ch = 0; ch < 3; ch++)
        hud[((r * t + y) * W + c * t + x) * 3 + ch] = this.tiles[src + (y * t + x) * 3 + ch];
    }
    for (let y = 0; y < rows; y++) for (let x = 0; x < W; x++) for (let ch = 0; ch < 3; ch++)
      frame[ch * H * W + (hudTop + y) * W + x] = hud[(y * W + x) * 3 + ch] / 127.5 - 1;
  }
}

class Dream {
  static async create(ep, cfg, assets) {
    const opts = { executionProviders: [ep], graphOptimizationLevel: "all" };
    const t0 = performance.now();
    const den = await ort.InferenceSession.create("model/denoiser.onnx", opts);
    const sb = await ort.InferenceSession.create("model/scoreboard.onnx", opts);
    const d = new Dream(ep, cfg, assets, den, sb);
    d.loadSeconds = (performance.now() - t0) / 1000;
    // warm up (shader compilation / first-run allocation), so the first ticks are not dropped
    const t1 = performance.now();
    for (let i = 0; i < 2; i++) await d.step(0);
    d.warmupSeconds = (performance.now() - t1) / 1000;
    d.reset(0);
    return d;
  }

  constructor(ep, cfg, assets, den, sb) {
    Object.assign(this, { ep, cfg, assets, den, sb });
    this.K = cfg.context;
    this.hud = new Hud(assets.hud);
    this.steps = cfg.steps;
    this.sigmaMax = cfg.sigma_max;
    this.reset(0);
  }

  reset(i) {
    const s = this.assets.starts[i];
    this.resetFrom(b64ToU8(s.frames), s.actions, s.state);
  }

  // Start from K real frames (uint8 HWC, back to back), the K-1 actions between them and the 16 HUD numbers.
  resetFrom(u8, actions, state) {
    this.frames = [];
    for (let k = 0; k < this.K; k++) this.frames.push(hwcToChw(u8, k * PIX));
    this.actions = actions.slice(0, this.K - 1);        // the K-1 actions before the next one
    this.state = BigInt64Array.from(state.map(BigInt));
    this.t = 0;
    this.reward = 0;
    this.pEnd = 0;
  }

  obsTensor() {
    const obs = new Float32Array(this.K * PIX);
    this.frames.forEach((f, k) => obs.set(f, k * PIX));
    return new ort.Tensor("float32", obs, [1, 3 * this.K, H, W]);
  }

  // One dream frame for action a. Returns timings in ms.
  async step(a) {
    const K = this.K;
    const obs = this.obsTensor();
    const acts = [...this.actions.slice(-(K - 1)), a];
    const act = new ort.Tensor("int64", BigInt64Array.from(acts.map(BigInt)), [1, K]);
    const state = new ort.Tensor("int64", this.state, [1, 16]);
    const aug = new ort.Tensor("float32", new Float32Array([0]), [1]);

    const t0 = performance.now();
    const so = await this.sb.run({ obs, act: new ort.Tensor("int64", BigInt64Array.from([BigInt(a)]), [1]), state });
    const t1 = performance.now();

    // residual Euler sampler (sample_next with cfg.residual): x is the change from the last frame
    const sig = buildSigmas(this.steps, this.cfg.sigma_min, this.sigmaMax, this.cfg.rho);
    const x = gaussian(PIX);
    for (let i = 0; i < PIX; i++) x[i] *= sig[0];
    for (let i = 0; i < this.steps; i++) {
      const s = sig[i], sn = sig[i + 1];
      const out = await this.den.run({
        noisy_next: new ort.Tensor("float32", x.slice(), [1, 3, H, W]),
        sigma: new ort.Tensor("float32", new Float32Array([s]), [1]), obs, act, state, aug,
      });
      const d = out.denoised.data;
      const k = (sn - s) / s;
      for (let j = 0; j < PIX; j++) x[j] = x[j] + (x[j] - d[j]) * k;
    }
    const t2 = performance.now();

    const base = this.frames[K - 1];
    const next = new Float32Array(PIX);
    for (let j = 0; j < PIX; j++) next[j] = quantize(base[j] + x[j]);
    const nextState = so.next_state.data;
    this.hud.paste(next, nextState, this.assets.hud_top);

    this.frames = [...this.frames.slice(1), next];
    this.actions = [...this.actions.slice(1), a];
    this.state = BigInt64Array.from(nextState);
    this.reward = so.reward.data[0];
    this.pEnd = so.end.data[0];
    this.t += 1;
    return { sb: t1 - t0, den: t2 - t1, total: performance.now() - t0 };
  }

  draw(ctx) {
    const img = ctx.createImageData(W, H);
    const f = this.frames[this.K - 1];
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const p = (y * W + x) * 4;
      for (let c = 0; c < 3; c++) img.data[p + c] = Math.round((f[c * H * W + y * W + x] + 1) * 127.5);
      img.data[p + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }
}

window.DreamCrafter = { Dream, KEYS, CONTROLS, ACTION_NAMES, buildSigmas };
})();
