// test_e2e.mjs -- full pipeline in Node: text prompt -> BPE encode -> WASM engine ->
// sample -> BPE decode -> text. Proves the browser path end-to-end minus the DOM.
//   node wasm/test_e2e.mjs "Once upon a time" 40 q8
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import NoCloudModule from "../web/engine.js";
import { BPETokenizer } from "../web/tokenizer.js";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ART = path.join(HERE, "..", "reference", "artifacts");
const TDIR = path.join(HERE, "..", "web", "tokenizer");

const PROMPT = process.argv[2] || "The capital of France is";
const N = parseInt(process.argv[3] || "40", 10);
const TAG = process.argv[4] || "q8";
const SCHEME = TAG === "q8" ? 1 : 2;

const vocabJson = JSON.parse(fs.readFileSync(path.join(TDIR, "vocab.json"), "utf8"));
const merges = fs.readFileSync(path.join(TDIR, "merges.txt"), "utf8")
  .split("\n").slice(1).filter((l) => l && !l.startsWith("#"));
const tok = new BPETokenizer(vocabJson, merges);

const M = await NoCloudModule();
const man = fs.readFileSync(path.join(ART, `weights_${TAG}.manifest`));
const blob = fs.readFileSync(path.join(ART, `weights_${TAG}.bin`));
const mp = M._malloc(man.length); M.HEAPU8.set(man, mp);
const bp = M._malloc(blob.length); M.HEAPU8.set(blob, bp);
if (M._nc_load(mp, man.length, bp, blob.length, 1, SCHEME) !== 0) throw new Error("load failed");
M._free(mp); M._free(bp);
const V = M._nc_vocab();
M._nc_seed(42);

function forward(tokens) {
  const p = M._malloc(tokens.length * 4);
  M.HEAP32.set(Int32Array.from(tokens), p >> 2);
  const l = M._nc_forward(p, tokens.length);
  M._free(p);
  return l;
}

const ids = tok.encode(PROMPT);
const t0 = performance.now();
forward(ids);
let cur = M._nc_sample(0.0, 0, 1.0);     // greedy
const ttft = performance.now() - t0;

let text = "";
const t1 = performance.now();
for (let i = 0; i < N; i++) {
  if (cur === 0) break;
  text += tok.decode([cur]);
  forward([cur]);
  cur = M._nc_sample(0.0, 0, 1.0);
}
const dt = performance.now() - t1;

console.log(`prompt   : ${JSON.stringify(PROMPT)}  (${ids.length} tokens, scheme ${TAG})`);
console.log(`generated: ${JSON.stringify(text)}`);
console.log(`\nfull     : ${PROMPT}${text}`);
console.log(`\nTTFT=${ttft.toFixed(0)}ms  decode=${(N / (dt / 1000)).toFixed(1)} tok/s`);
