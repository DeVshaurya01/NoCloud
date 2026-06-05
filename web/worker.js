// worker.js -- runs the inference engine off the main thread so the UI never blocks.
//
// Lifecycle:
//   main -> {type:'init', weightsUrl, scheme}      load engine + weights (cached)
//   worker -> {type:'progress', ...}               streaming download progress
//   worker -> {type:'ready', vocab, loadMs, fromCache}
//   main -> {type:'generate', prompt, maxTokens, sampler}
//   worker -> {type:'token', text, id} (streamed) then {type:'done', stats}
//   main -> {type:'stop'}                           cooperative cancel
//
// All math runs in WASM (engine.js); tokenization is the hand-written BPE in tokenizer.js.
import NoCloudModule from "./engine.js";
import { BPETokenizer } from "./tokenizer.js";
import { WebGPUEngine } from "./webgpu_engine.js";

const CACHE = "nocloud-weights-v1";
let Module = null;
let tok = null;
let vocab = 0;
let stopFlag = false;

let webgpuEngine = null;
let activeBackend = "wasm";

// Fetch with Cache API persistence + streamed progress
async function fetchCached(url, label) {
  const cache = await caches.open(CACHE);
  let resp = await cache.match(url);
  const fromCache = !!resp;
  if (!resp) {
    const net = await fetch(url);
    if (!net.ok) throw new Error(`fetch ${url} -> ${net.status}`);
    await cache.put(url, net.clone());
    resp = net;
  }
  const total = Number(resp.headers.get("content-length")) || 0;
  const reader = resp.body.getReader();
  const chunks = [];
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.length;
    postMessage({ type: "progress", label, received, total, fromCache });
  }
  const buf = new Uint8Array(received);
  let off = 0;
  for (const c of chunks) { buf.set(c, off); off += c.length; }
  return { bytes: buf, fromCache };
}

async function init({ weightsUrl, manifestUrl, tokenizerDir, scheme, backend }) {
  const t0 = performance.now();
  if (!tok) tok = await BPETokenizer.load(tokenizerDir);

  activeBackend = backend || "wasm";

  const man = await fetchCached(manifestUrl, "manifest");
  const blob = await fetchCached(weightsUrl, "weights");

  if (activeBackend === "webgpu") {
    const decoder = new TextDecoder("utf-8");
    const manifestText = decoder.decode(man.bytes);
    
    // config params for WebGPUEngine (SmolLM2-135M layout)
    const cfg = {
      hidden_size: 576,
      num_layers: 30,
      num_heads: 9,
      num_kv_heads: 3,
      head_dim: 64,
      intermediate: 1536,
      vocab_size: 49152,
      max_pos: 8192,
      rope_theta: 100000.0,
      rms_eps: 1e-5,
      q_dim() { return this.num_heads * this.head_dim; },
      kv_dim() { return this.num_kv_heads * this.head_dim; }
    };
    
    webgpuEngine = new WebGPUEngine(cfg);
    await webgpuEngine.init();
    
    const quantized = (scheme === 1 || scheme === 2);
    await webgpuEngine.loadWeights(manifestText, blob.bytes, quantized, scheme);
    vocab = cfg.vocab_size;
  } else {
    if (!Module) Module = await NoCloudModule();
    const manPtr = Module._malloc(man.bytes.length);
    Module.HEAPU8.set(man.bytes, manPtr);
    const blobPtr = Module._malloc(blob.bytes.length);
    Module.HEAPU8.set(blob.bytes, blobPtr);
    const rc = Module._nc_load(manPtr, man.bytes.length, blobPtr, blob.bytes.length,
                               1, scheme);
    Module._free(manPtr);
    Module._free(blobPtr);
    if (rc !== 0) throw new Error("engine nc_load failed");
    vocab = Module._nc_vocab();
  }

  postMessage({
    type: "ready",
    vocab,
    loadMs: performance.now() - t0,
    fromCache: blob.fromCache,
    bytes: blob.bytes.length,
  });
}

function forwardWASM(tokens) {
  const ptr = Module._malloc(tokens.length * 4);
  Module.HEAP32.set(Int32Array.from(tokens), ptr >> 2);
  const lptr = Module._nc_forward(ptr, tokens.length);
  Module._free(ptr);
  if (lptr === 0) throw new Error("forward null");
  return lptr;
}

function sampleGreedy(logits) {
  let best = 0;
  let bv = logits[0];
  for (let i = 1; i < logits.length; ++i) {
    if (logits[i] > bv) { bv = logits[i]; best = i; }
  }
  return best;
}

function sampleJS(logits, temperature, topK, topP) {
  if (temperature <= 0.0) return sampleGreedy(logits);

  const idx = Array.from({ length: logits.length }, (_, i) => i);
  const k = (topK > 0 && topK < logits.length) ? topK : logits.length;

  idx.sort((a, b) => logits[b] - logits[a]);
  const topIdx = idx.slice(0, k);

  const maxl = logits[topIdx[0]];
  const prob = new Float32Array(k);
  let sum = 0.0;
  for (let i = 0; i < k; ++i) {
    const p = Math.exp((logits[topIdx[i]] - maxl) / temperature);
    prob[i] = p;
    sum += p;
  }
  for (let i = 0; i < k; ++i) prob[i] /= sum;

  let m = k;
  if (topP > 0.0 && topP < 1.0) {
    let cum = 0.0;
    for (let i = 0; i < k; ++i) {
      cum += prob[i];
      if (cum >= topP) { m = i + 1; break; }
    }
  }

  let psum = 0.0;
  for (let i = 0; i < m; ++i) psum += prob[i];
  
  const r = Math.random() * psum;
  let acc = 0.0;
  for (let i = 0; i < m; ++i) {
    acc += prob[i];
    if (r <= acc) return topIdx[i];
  }
  return topIdx[m - 1];
}

async function generate({ prompt, maxTokens, temperature, topK, topP, seed }) {
  stopFlag = false;

  if (activeBackend === "webgpu") {
    webgpuEngine.reset(2048);
  } else {
    Module._nc_reset(2048);
    Module._nc_seed(seed >>> 0);
  }

  const ids = tok.encode(prompt);
  if (ids.length === 0) { postMessage({ type: "done", stats: null }); return; }

  // Prefill -> TTFT
  const tStart = performance.now();
  let cur = 0;
  if (activeBackend === "webgpu") {
    const logits = await webgpuEngine.forward(ids);
    cur = sampleJS(logits, temperature, topK, topP);
  } else {
    forwardWASM(ids);
    cur = Module._nc_sample(temperature, topK, topP);
  }
  const ttftMs = performance.now() - tStart;

  let produced = 0;
  const tDecode = performance.now();
  for (let i = 0; i < maxTokens && !stopFlag; i++) {
    if (cur === 0) break;
    const text = tok.decode([cur]);
    postMessage({ type: "token", text, id: cur });
    produced++;
    
    if (activeBackend === "webgpu") {
      const logits = await webgpuEngine.forward([cur]);
      cur = sampleJS(logits, temperature, topK, topP);
    } else {
      forwardWASM([cur]);
      cur = Module._nc_sample(temperature, topK, topP);
    }
    
    if ((i & 7) === 0) await Promise.resolve();
  }
  const decodeMs = performance.now() - tDecode;
  postMessage({
    type: "done",
    stats: {
      ttftMs,
      promptTokens: ids.length,
      genTokens: produced,
      decodeTokPerSec: produced > 0 ? produced / (decodeMs / 1000) : 0,
      msPerTok: produced > 0 ? decodeMs / produced : 0,
    },
  });
}

onmessage = async (e) => {
  const m = e.data;
  try {
    if (m.type === "init") await init(m);
    else if (m.type === "generate") await generate(m);
    else if (m.type === "stop") stopFlag = true;
  } catch (err) {
    postMessage({ type: "error", message: String(err && err.message || err) });
  }
};
