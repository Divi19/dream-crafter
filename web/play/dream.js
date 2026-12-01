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

// Step 6 map memory, as MapMemory in src/dreamcrafter/world_model/memory.py: a pixel map of the world built from the
// frames the dream has seen or drawn, indexed by the player's map position. The view's map part is 7 x 9 tiles of 7 px
// (rows 0..48) centred on the player's tile (3, 4); one step moves it by exactly one tile.
const TILE = 7, MAP_H = 49, MAP_W = 63, CENTER_ROW = 3, CENTER_COL = 4, WORLD = 64, PAD = 6;
const MOVES = [[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]];   // scoreboard move classes: none, row-1, row+1, col-1, col+1
const clampPos = (p) => [Math.min(WORLD - 1, Math.max(0, p[0])), Math.min(WORLD - 1, Math.max(0, p[1]))];

class MapMemory {
  constructor(mode = "newest") {
    this.mode = mode;
    this.size = (WORLD + 2 * PAD) * TILE;
    this.canvas = new Float32Array(3 * this.size * this.size);
    this.seen = new Float32Array(this.size * this.size);
  }
  origin(pos) {
    const [r, c] = clampPos(pos);
    return [(r - CENTER_ROW + PAD) * TILE, (c - CENTER_COL + PAD) * TILE];
  }
  // Paste the map rows of a CHW frame at pos. "keep": only pixels never seen, plus the 3 x 3 tiles around the player.
  write(frame, pos) {
    const [y0, x0] = this.origin(pos), S = this.size, plane = S * S;
    const r0 = (CENTER_ROW - 1) * TILE, c0 = (CENTER_COL - 1) * TILE, n = 3 * TILE;
    for (let y = 0; y < MAP_H; y++) for (let x = 0; x < MAP_W; x++) {
      const i = (y0 + y) * S + x0 + x;
      const near = y >= r0 && y < r0 + n && x >= c0 && x < c0 + n;
      if (this.mode === "keep" && this.seen[i] >= 0.5 && !near) continue;
      for (let c = 0; c < 3; c++) this.canvas[c * plane + i] = frame[c * H * W + y * W + x];
      this.seen[i] = 1;
    }
  }
  // The remembered view at pos: 4 channels (picture, seen mask) of 63 x 63, HUD rows zero.
  read(pos, out = new Float32Array(4 * H * W)) {
    out.fill(0);
    const [y0, x0] = this.origin(pos), S = this.size, plane = S * S;
    for (let y = 0; y < MAP_H; y++) for (let x = 0; x < MAP_W; x++) {
      const i = (y0 + y) * S + x0 + x, o = y * W + x;
      for (let c = 0; c < 3; c++) out[c * H * W + o] = this.canvas[c * plane + i];
      out[3 * H * W + o] = this.seen[i];
    }
    return out;
  }
}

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
    this.Ksb = cfg.sb_context || cfg.context;      // the scoreboard sees its own (last 4) frames
    this.memory = !!cfg.memory;                    // Step 6 map memory: kept here, read into the denoiser's obs
    this.hud = new Hud(assets.hud);
    this.steps = cfg.steps;
    this.sigmaMax = cfg.sigma_max;
    this.reset(0);
  }

  reset(i) {
    const s = this.assets.starts[i];
    this.resetFrom(b64ToU8(s.frames), s.actions, s.state, s.positions);
  }

  // Start from real frames (uint8 HWC, back to back; the last K are used, a longer context is padded with the
  // first), the K-1 actions between them, the 16 HUD numbers and (map memory) each frame's map position.
  resetFrom(u8, actions, state, positions) {
    const n = Math.floor(u8.length / PIX);
    const real = [];
    for (let k = 0; k < n; k++) real.push(hwcToChw(u8, k * PIX));
    this.frames = [];
    for (let k = 0; k < this.K; k++) this.frames.push(real[Math.max(0, n - this.K + k)]);
    if (this.memory) {
      if (!positions || positions.length < n) throw new Error("the map-memory model needs the start positions");
      this.mem = new MapMemory(this.cfg.mem_mode || "newest");
      for (let k = 0; k < n; k++) this.mem.write(real[k], positions[k]);
      this.pos = clampPos(positions[n - 1]);
    }
    this.actions = actions.slice(0, this.K - 1);        // the K-1 actions before the next one
    this.state = BigInt64Array.from(state.map(BigInt));
    this.t = 0;
    this.reward = 0;
    this.pEnd = 0;
  }

  // The last k frames stacked oldest first, after `extra` (the memory's 4 channels) if given.
  obsTensor(k = this.K, extra = null) {
    const pre = extra ? extra.length : 0;
    const obs = new Float32Array(pre + k * PIX);
    if (extra) obs.set(extra, 0);
    this.frames.slice(-k).forEach((f, i) => obs.set(f, pre + i * PIX));
    return new ort.Tensor("float32", obs, [1, pre / (H * W) + 3 * k, H, W]);
  }

  // One dream frame for action a. Returns timings in ms.
  async step(a) {
    const K = this.K;
    const acts = [...this.actions.slice(-(K - 1)), a];
    const act = new ort.Tensor("int64", BigInt64Array.from(acts.map(BigInt)), [1, K]);
    const state = new ort.Tensor("int64", this.state, [1, 16]);
    const aug = new ort.Tensor("float32", new Float32Array([0]), [1]);

    const t0 = performance.now();
    const so = await this.sb.run({ obs: this.obsTensor(this.Ksb),
                                   act: new ort.Tensor("int64", BigInt64Array.from([BigInt(a)]), [1]), state });
    let obs;
    if (this.memory) {          // where the player will be, from the move head; read the remembered view there
      const m = MOVES[Number(so.move.data[0])] || MOVES[0];
      this.pos = clampPos([this.pos[0] + m[0], this.pos[1] + m[1]]);
      obs = this.obsTensor(K, this.mem.read(this.pos));
    } else {
      obs = this.obsTensor(K);
    }
    const t1 = performance.now();

    // residual Euler sampler (sample_next with cfg.residual): x is the change from the last frame
    const sig = buildSigmas(this.steps, this.cfg.sigma_min, this.sigmaMax, this.cfg.rho);
    const x = gaussian(PIX);
    for (let i = 0; i < PIX; i++) x[i] *= sig[0];
    const base = this.frames[K - 1];
    // optional, for the page's "how a frame is drawn" strip: the picture after each pass (display only, no effect on the dream)
    const passes = this.recordPasses ? [{ sigma: sig[0], frame: this._picture(base, x) }] : null;
    for (let i = 0; i < this.steps; i++) {
      const s = sig[i], sn = sig[i + 1];
      const out = await this.den.run({
        noisy_next: new ort.Tensor("float32", x.slice(), [1, 3, H, W]),
        sigma: new ort.Tensor("float32", new Float32Array([s]), [1]), obs, act, state, aug,
      });
      const d = out.denoised.data;
      const k = (sn - s) / s;
      for (let j = 0; j < PIX; j++) x[j] = x[j] + (x[j] - d[j]) * k;
      if (passes) passes.push({ sigma: sn, frame: this._picture(base, x) });
    }
    this.passes = passes;
    const t2 = performance.now();

    const next = new Float32Array(PIX);
    for (let j = 0; j < PIX; j++) next[j] = quantize(base[j] + x[j]);
    const nextState = so.next_state.data;
    this.hud.paste(next, nextState, this.assets.hud_top);
    if (this.memory) this.mem.write(next, this.pos);

    this.frames = [...this.frames.slice(1), next];
    this.actions = [...this.actions.slice(1), a];
    this.state = BigInt64Array.from(nextState);
    this.reward = so.reward.data[0];
    this.pEnd = so.end.data[0];
    this.t += 1;
    return { sb: t1 - t0, den: t2 - t1, total: performance.now() - t0 };
  }

  // last frame + change x, as 8-bit RGBA for display (map rows only; the HUD rows are added after sampling)
  _picture(base, x) {
    const img = new Uint8ClampedArray(W * H * 4);
    for (let y = 0; y < H; y++) for (let xx = 0; xx < W; xx++) {
      const p = (y * W + xx) * 4, o = y * W + xx;
      for (let c = 0; c < 3; c++) img[p + c] = (Math.min(1, Math.max(-1, base[c * H * W + o] + x[c * H * W + o])) + 1) * 127.5;
      img[p + 3] = 255;
    }
    return img;
  }

  // the current frame as 8-bit RGBA
  rgba() {
    const out = new Uint8ClampedArray(W * H * 4), f = this.frames[this.K - 1];
    for (let o = 0; o < W * H; o++) {
      for (let c = 0; c < 3; c++) out[o * 4 + c] = Math.round((f[c * H * W + o] + 1) * 127.5);
      out[o * 4 + 3] = 255;
    }
    return out;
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

window.DreamCrafter = { Dream, MapMemory, KEYS, CONTROLS, ACTION_NAMES, buildSigmas, TILE, WORLD, PAD, MAP_H, MAP_W, CENTER_ROW, CENTER_COL };
})();
