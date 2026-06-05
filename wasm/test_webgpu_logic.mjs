// test_webgpu_logic.mjs -- headless validation of the WebGPU engine's MATH.
//
// WebGPU can't run in Node here, so this re-implements each WGSL shader on the CPU with
// the *exact same index arithmetic and buffer interpretation* (Q8/Q4 unpack, RoPE, GQA
// attention, the embed dequant) over the real quantized blob, and compares the resulting
// logits against the fp32 HuggingFace reference. If the shader logic is wrong (transpose,
// packing, RoPE, uniform encoding), this diverges exactly as the GPU would.
//   node wasm/test_webgpu_logic.mjs q4
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { parseManifest } from "../web/webgpu_engine.js";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ART = path.join(HERE, "..", "reference", "artifacts");
const TAG = process.argv[2] || "q4";
const SCHEME = TAG === "q8" ? 1 : 2;

const cfg = { hidden_size: 576, num_layers: 30, num_heads: 9, num_kv_heads: 3,
  head_dim: 64, intermediate: 1536, vocab_size: 49152, rope_theta: 100000.0, rms_eps: 1e-5 };
const H = cfg.hidden_size, QD = cfg.num_heads * cfg.head_dim, KVD = cfg.num_kv_heads * cfg.head_dim,
      I = cfg.intermediate, V = cfg.vocab_size, HD = cfg.head_dim, n_rep = cfg.num_heads / cfg.num_kv_heads;

const manText = fs.readFileSync(path.join(ART, `weights_${TAG}.manifest`), "utf8");
const blob = fs.readFileSync(path.join(ART, `weights_${TAG}.bin`));
const ab = blob.buffer, base = blob.byteOffset;
const man = parseManifest(manText, true);
const i8 = new Int8Array(ab);

function W(name) {
  const t = man[name];
  return {
    type: t.type, group: t.group, shape: t.shape,
    q_i8: t.q_off,                                          // byte offset of int data
    scales: t.type !== 0 ? new Float32Array(ab, base + t.s_off, t.s_bytes / 4) : null,
    f32: t.type === 0 ? new Float32Array(ab, base + t.q_off, t.q_bytes / 4) : null,
  };
}

// Dequantized weight element (n-th row, k-th col) — mirrors the WGSL unpackers.
function wElem(w, n, K, k) {
  if (w.type === 0) return w.f32[n * K + k];
  const g = (k / w.group) | 0;
  if (w.type === 1) {                                       // Q8
    const v = i8[base + w.q_i8 + n * K + k];
    return v * w.scales[n * (K / w.group) + g];
  } else {                                                  // Q4: byte n*(K/2)+k/2, lo=even
    const byte = blob[w.q_i8 + n * (K / 2) + (k >> 1)];
    let nib = (k & 1) ? (byte >> 4) : (byte & 0x0f);
    if (nib >= 8) nib -= 16;
    return nib * w.scales[n * (K / w.group) + g];
  }
}
// y[M,N] = x[M,K] @ W[N,K]^T  (W = quantized weight)
function linear(x, w, M, K, N) {
  const y = new Float32Array(M * N);
  for (let m = 0; m < M; m++)
    for (let nn = 0; nn < N; nn++) {
      let acc = 0;
      for (let k = 0; k < K; k++) acc += x[m * K + k] * wElem(w, nn, K, k);
      y[m * N + nn] = acc;
    }
  return y;
}
function rmsnorm(x, wF32, M, D, eps) {
  const o = new Float32Array(M * D);
  for (let m = 0; m < M; m++) {
    let ss = 0; for (let d = 0; d < D; d++) ss += x[m * D + d] ** 2;
    const inv = 1 / Math.sqrt(ss / D + eps);
    for (let d = 0; d < D; d++) o[m * D + d] = x[m * D + d] * inv * wF32[d];
  }
  return o;
}
function rope(x, rows, nheads, hd, pos0, theta) {
  const half = hd / 2;
  for (let r = 0; r < rows; r++) for (let h = 0; h < nheads; h++) {
    const off = (r * nheads + h) * hd;
    for (let i = 0; i < half; i++) {
      const a = (pos0 + r) * Math.pow(theta, -i / half), c = Math.cos(a), s = Math.sin(a);
      const x0 = x[off + i], x1 = x[off + i + half];
      x[off + i] = x0 * c - x1 * s; x[off + i + half] = x1 * c + x0 * s;
    }
  }
}

const norm = (name) => W(name).f32;
const tokens = [504, 3575, 282, 4649, 314];
const n = tokens.length;

// embed (Q8 dequant)
const wEmb = W("model.embed_tokens.weight");
let hidden = new Float32Array(n * H);
for (let i = 0; i < n; i++) for (let d = 0; d < H; d++) hidden[i * H + d] = wElem(wEmb, tokens[i], H, d);

// KV caches
const kC = Array.from({ length: cfg.num_layers }, () => new Float32Array(n * KVD));
const vC = Array.from({ length: cfg.num_layers }, () => new Float32Array(n * KVD));

for (let l = 0; l < cfg.num_layers; l++) {
  const L = `model.layers.${l}`;
  let normed = rmsnorm(hidden, norm(`${L}.input_layernorm.weight`), n, H, cfg.rms_eps);
  const q = linear(normed, W(`${L}.self_attn.q_proj.weight`), n, H, QD);
  const k = linear(normed, W(`${L}.self_attn.k_proj.weight`), n, H, KVD);
  const v = linear(normed, W(`${L}.self_attn.v_proj.weight`), n, H, KVD);
  rope(q, n, cfg.num_heads, HD, 0, cfg.rope_theta);
  rope(k, n, cfg.num_kv_heads, HD, 0, cfg.rope_theta);
  kC[l].set(k); vC[l].set(v);
  // GQA attention
  const attn = new Float32Array(n * QD);
  for (let m = 0; m < n; m++) for (let h = 0; h < cfg.num_heads; h++) {
    const kv = (h / n_rep) | 0, qoff = m * QD + h * HD, scale = 1 / Math.sqrt(HD);
    const sc = new Float32Array(m + 1); let mx = -1e38;
    for (let j = 0; j <= m; j++) { let dot = 0; for (let d = 0; d < HD; d++) dot += q[qoff + d] * kC[l][j * KVD + kv * HD + d]; dot *= scale; sc[j] = dot; if (dot > mx) mx = dot; }
    let sum = 0; for (let j = 0; j <= m; j++) { sc[j] = Math.exp(sc[j] - mx); sum += sc[j]; }
    for (let d = 0; d < HD; d++) { let val = 0; for (let j = 0; j <= m; j++) val += sc[j] / sum * vC[l][j * KVD + kv * HD + d]; attn[m * QD + h * HD + d] = val; }
  }
  const proj = linear(attn, W(`${L}.self_attn.o_proj.weight`), n, QD, H);
  for (let i = 0; i < n * H; i++) hidden[i] += proj[i];
  normed = rmsnorm(hidden, norm(`${L}.post_attention_layernorm.weight`), n, H, cfg.rms_eps);
  const gate = linear(normed, W(`${L}.mlp.gate_proj.weight`), n, H, I);
  const up = linear(normed, W(`${L}.mlp.up_proj.weight`), n, H, I);
  const act = new Float32Array(n * I);
  for (let i = 0; i < n * I; i++) { const g = gate[i]; act[i] = (g / (1 + Math.exp(-g))) * up[i]; }
  const down = linear(act, W(`${L}.mlp.down_proj.weight`), n, I, H);
  for (let i = 0; i < n * H; i++) hidden[i] += down[i];
}

const fnorm = rmsnorm(hidden, norm("model.norm.weight"), n, H, cfg.rms_eps);
const lastRow = fnorm.subarray((n - 1) * H, n * H);
const logits = linear(lastRow, wEmb, 1, H, V);

const ref = new Float32Array(fs.readFileSync(path.join(ART, "activations", "logits.bin")).buffer);
const refLast = ref.subarray((n - 1) * V, n * V);
let dot = 0, na = 0, nb = 0, am = 0;
for (let i = 0; i < V; i++) { dot += logits[i] * refLast[i]; na += logits[i] ** 2; nb += refLast[i] ** 2; if (logits[i] > logits[am]) am = i; }
let refAm = 0; for (let i = 0; i < V; i++) if (refLast[i] > refLast[refAm]) refAm = i;
const cos = dot / Math.sqrt(na * nb);
console.log(`WebGPU-logic (${TAG}): argmax=${am} (ref ${refAm}) match=${am === refAm}  logits_cos=${cos.toFixed(4)}`);
process.exit(am === refAm ? 0 : 1);
