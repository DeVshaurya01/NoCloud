// tokenizer.js -- byte-level BPE for SmolLM2, hand-written to match HF exactly.
//
// Pipeline (mirrors the tokenizer.json config):
//   1. pre-tokenize: split each digit individually (Digits rule), then apply the GPT-2
//      ByteLevel regex (add_prefix_space=false) to the remaining pieces.
//   2. byte-level encode each piece (256 bytes -> a reversible unicode alphabet).
//   3. BPE-merge by rank using merges.txt; map subwords -> ids via vocab.json.
// Decode reverses it: ids -> byte-level strings -> raw bytes -> UTF-8 text.
//
// Validated token-for-token against transformers on a battery of inputs (see
// wasm/test_tokenizer.mjs).

function buildByteEncoder() {
  const bs = [];
  for (let i = 33; i <= 126; i++) bs.push(i);
  for (let i = 161; i <= 172; i++) bs.push(i);
  for (let i = 174; i <= 255; i++) bs.push(i);
  const cs = bs.slice();
  let n = 0;
  for (let b = 0; b < 256; b++) {
    if (!bs.includes(b)) { bs.push(b); cs.push(256 + n); n++; }
  }
  const enc = new Array(256), dec = {};
  for (let i = 0; i < bs.length; i++) {
    const ch = String.fromCharCode(cs[i]);
    enc[bs[i]] = ch;
    dec[ch] = bs[i];
  }
  return { enc, dec };
}

// GPT-2 pre-tokenizer regex (unicode-aware). Digits are pre-split to single chars
// upstream, so \p{N}+ only ever sees one digit at a time.
const GPT2_RE =
  /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;

export class BPETokenizer {
  constructor(vocab, merges) {
    const { enc, dec } = buildByteEncoder();
    this.byteEnc = enc;
    this.byteDec = dec;
    this.vocab = vocab;                       // token string -> id
    this.inv = {};                            // id -> token string
    for (const k in vocab) this.inv[vocab[k]] = k;
    this.ranks = new Map();                   // "a b" -> rank
    merges.forEach((m, i) => this.ranks.set(m, i));
    this.cache = new Map();
    this.utf8enc = new TextEncoder();
    this.utf8dec = new TextDecoder();
  }

  static async load(dir) {
    const [vocab, mergesTxt] = await Promise.all([
      fetch(`${dir}/vocab.json`).then((r) => r.json()),
      fetch(`${dir}/merges.txt`).then((r) => r.text()),
    ]);
    const merges = mergesTxt.split("\n").slice(1).filter((l) => l && !l.startsWith("#"));
    return new BPETokenizer(vocab, merges);
  }

  _bpe(token) {
    if (this.cache.has(token)) return this.cache.get(token);
    let word = Array.from(token);
    if (word.length < 2) { this.cache.set(token, word); return word; }
    while (true) {
      let minRank = Infinity, pairIdx = -1;
      for (let i = 0; i < word.length - 1; i++) {
        const r = this.ranks.get(word[i] + " " + word[i + 1]);
        if (r !== undefined && r < minRank) { minRank = r; pairIdx = i; }
      }
      if (pairIdx === -1) break;
      const merged = word[pairIdx] + word[pairIdx + 1];
      word.splice(pairIdx, 2, merged);
    }
    this.cache.set(token, word);
    return word;
  }

  // Split each ascii digit into its own piece (HF Digits individual_digits rule).
  _splitDigits(text) {
    return text.split(/(\d)/).filter((s) => s.length > 0);
  }

  encode(text) {
    const ids = [];
    for (const piece of this._splitDigits(text)) {
      const matches = piece.match(GPT2_RE);
      if (!matches) continue;
      for (const chunk of matches) {
        // raw bytes -> byte-level unicode alphabet
        const bytes = this.utf8enc.encode(chunk);
        let mapped = "";
        for (const b of bytes) mapped += this.byteEnc[b];
        for (const sub of this._bpe(mapped)) {
          const id = this.vocab[sub];
          if (id !== undefined) ids.push(id);
        }
      }
    }
    return ids;
  }

  decode(ids) {
    let mapped = "";
    for (const id of ids) {
      const s = this.inv[id];
      if (s !== undefined) mapped += s;
    }
    const bytes = new Uint8Array(Array.from(mapped, (ch) => this.byteDec[ch] ?? 0));
    return this.utf8dec.decode(bytes);
  }
}
