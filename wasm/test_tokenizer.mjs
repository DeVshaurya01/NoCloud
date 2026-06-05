// test_tokenizer.mjs -- validate the JS BPE tokenizer against transformers oracles.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { BPETokenizer } from "../web/tokenizer.js";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const TDIR = path.join(HERE, "..", "web", "tokenizer");
const vocab = JSON.parse(fs.readFileSync(path.join(TDIR, "vocab.json"), "utf8"));
const mergesTxt = fs.readFileSync(path.join(TDIR, "merges.txt"), "utf8");
const merges = mergesTxt.split("\n").slice(1).filter((l) => l && !l.startsWith("#"));
const tok = new BPETokenizer(vocab, merges);

// Oracle: transformers AutoTokenizer(SmolLM2-135M) on the same strings.
const ORACLE = {
  "The capital of France is": [504, 3575, 282, 4649, 314],
  "Hello, world!": [19556, 28, 905, 17],
  "  leading spaces": [216, 2899, 5600],
  "line1\nline2": [1311, 33, 198, 1311, 34],
  "a1b2 123 4567": [81, 33, 82, 34, 216, 33, 34, 35, 216, 36, 37, 38, 39],
  "def func(x): return x*2": [1604, 16689, 24, 104, 727, 1003, 1792, 26, 34],
  "naïve café 日本語": [3546, 46494, 37366, 17097, 241, 115, 40993, 179, 120, 248],
  "100% sure": [33, 32, 32, 21, 2090],
  "": [],
};

let pass = 0, fail = 0;
for (const [text, expected] of Object.entries(ORACLE)) {
  const got = tok.encode(text);
  const ok = got.length === expected.length && got.every((v, i) => v === expected[i]);
  // round-trip decode check
  const round = tok.decode(got);
  const rtOk = round === text;
  if (ok && rtOk) { pass++; }
  else {
    fail++;
    console.log(`FAIL ${JSON.stringify(text)}`);
    console.log(`  enc got: ${got.join(",")}`);
    console.log(`  enc exp: ${expected.join(",")}`);
    if (!rtOk) console.log(`  decode round-trip: ${JSON.stringify(round)}`);
  }
}
console.log(`\n${pass}/${pass + fail} passed`);
process.exit(fail ? 1 : 0);
