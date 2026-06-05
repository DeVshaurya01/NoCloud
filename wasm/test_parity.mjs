// test_parity.mjs -- prove the WASM-SIMD engine matches the native engine.
// Loads the INT4 weights, runs a greedy rollout, and compares token-for-token against
// the native nocloud.exe output (and the fp32 HuggingFace reference first token).
//
//   node wasm/test_parity.mjs
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import NoCloudModule from "../web/engine.js";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ART = path.join(HERE, "..", "reference", "artifacts");
const TAG = process.argv[2] || "q4";              // q4 | q8
const SCHEME = TAG === "q8" ? 1 : 2;

const PROMPT = [504, 3575, 282, 4649, 314];        // "The capital of France is"
// Native engine greedy rollouts (from nocloud.exe), the ground truth to match:
const NATIVE = {
  q8: [260, 3575, 282, 260, 1798, 30, 198, 198, 504, 3575, 282, 4649],
  q4: [260, 3432, 1789, 30, 657, 314, 253, 8196, 282, 3432, 28, 5671],
};

const Module = await NoCloudModule();

// --- copy manifest text + weight blob into the WASM heap ---
const manifest = fs.readFileSync(path.join(ART, `weights_${TAG}.manifest`));
const blob = fs.readFileSync(path.join(ART, `weights_${TAG}.bin`));

const manPtr = Module._malloc(manifest.length);
Module.HEAPU8.set(manifest, manPtr);
const blobPtr = Module._malloc(blob.length);
Module.HEAPU8.set(blob, blobPtr);

const rc = Module._nc_load(manPtr, manifest.length, blobPtr, blob.length, 1, SCHEME);
Module._free(manPtr);
Module._free(blobPtr);
if (rc !== 0) { console.error("nc_load failed:", rc); process.exit(1); }
const V = Module._nc_vocab();
console.log(`[wasm] loaded ${TAG}, vocab=${V}, blob=${(blob.length/1e6).toFixed(1)} MB`);

function forward(tokens) {
  const ptr = Module._malloc(tokens.length * 4);
  Module.HEAP32.set(Int32Array.from(tokens), ptr >> 2);
  const lptr = Module._nc_forward(ptr, tokens.length);
  Module._free(ptr);
  if (lptr === 0) throw new Error("forward returned null");
  return Module.HEAPF32.subarray(lptr >> 2, (lptr >> 2) + V);
}
function argmax(a) { let b = 0; for (let i = 1; i < a.length; i++) if (a[i] > a[b]) b = i; return b; }

// prefill
let logits = forward(PROMPT);
let next = argmax(logits);
console.log(`[wasm] first token after prompt -> ${next} (ref expects 260)`);

// greedy rollout
const out = [];
let cur = next;
for (let s = 0; s < NATIVE[TAG].length; s++) {
  out.push(cur);
  logits = forward([cur]);
  cur = argmax(logits);
}
const exp = NATIVE[TAG];
const match = out.length === exp.length && out.every((v, i) => v === exp[i]);
console.log(`[wasm] rollout : ${out.join(" ")}`);
console.log(`[native]       : ${exp.join(" ")}`);
console.log(match ? "\nPARITY OK — WASM matches native token-for-token ✓"
                  : "\nPARITY FAIL — divergence vs native ✗");
process.exit(match ? 0 : 1);
