# NoCloud

**A transformer LLM running entirely in your browser, on an inference engine written from scratch — hand-written WASM-SIMD kernels, no ML framework at inference time.**

Type a prompt, watch tokens stream from a language model running on *your* engine in *your* browser tab. Turn off your wifi — it keeps going. There is no server: after a one-time weight download, every matrix multiply, attention score, and sampled token is computed locally by C++ compiled to WebAssembly.

The single rule of this project: **the inference path is mine.** No Transformers.js, ONNX Runtime Web, WebLLM, or MLC. The GEMM, attention, KV-cache, RoPE, RMSNorm, SwiGLU, and INT4/INT8 dequant kernels are all in this repo:

| Kernel | File |
|---|---|
| GEMM / GEMV (fp32, **wasm_f32x4 SIMD**) | [engine/kernels/matmul.cpp](engine/kernels/matmul.cpp) |
| Fused INT8/INT4 dequant matmul (**SIMD**) | [engine/kernels/dequant.cpp](engine/kernels/dequant.cpp) |
| Causal grouped-query attention (GQA) | [engine/kernels/attention.cpp](engine/kernels/attention.cpp) |
| RoPE / RMSNorm / SwiGLU | [rope.cpp](engine/kernels/rope.cpp) · [rmsnorm.cpp](engine/kernels/rmsnorm.cpp) · [swiglu.cpp](engine/kernels/swiglu.cpp) |
| Forward pass + KV cache | [engine/model.cpp](engine/model.cpp) |
| Byte-level BPE tokenizer (JS, hand-written) | [web/tokenizer.js](web/tokenizer.js) |
| WASM ↔ JS boundary | [wasm/wasm_api.cpp](wasm/wasm_api.cpp) |

Model: **SmolLM2-135M** (Llama-family: RMSNorm, RoPE, SwiGLU, GQA, tied embeddings).

---

## The numbers (measured)

**Correctness** — greedy decoding matches HuggingFace `transformers` **token-for-token**, and the WASM build matches the native C++ build token-for-token (`wasm/test_parity.mjs`).

**Quantization** (weight-only, group-wise symmetric, group size 32):

| Scheme | Size | vs fp32 | Logits cos-sim vs fp32 | Greedy vs fp32 |
|---|--:|--:|--:|---|
| fp32 | 513 MB | 1.0× | 1.0 | reference |
| **INT8** (g32) | 151 MB | **3.55×** | 0.99976 | **identical** |
| **INT4** (g32, mixed) | 98 MB | **5.47×** | 0.937 | first token matches |

INT4 keeps the tied `embed_tokens` matrix at INT8 (it drives both the embedding lookup and the 49k-vocab LM head, so 4-bit error there dominates the logits) — a small size cost for a large quality win.

**Throughput** (Node v22, WebAssembly + SIMD, single-threaded, M-series-class CPU):

| Scheme | Decode | TTFT (5-tok prompt) |
|---|--:|--:|
| INT8 (SIMD path) | ~43 tok/s | ~96 ms |
| INT4 (scalar dequant) | ~10.5 tok/s | ~470 ms |

> The hand-written `wasm_f32x4` SIMD path makes INT8 *faster* than INT4 here despite INT8's larger footprint — the INT4 win is download size, not decode speed (see the engineering note below).

Sample output (INT8, greedy):
```
Once upon a time, there was a little girl named Lily. She lived in a cozy house with
her family, but she had a special gift - she could see things that other people couldn't.
```

---

## How it works

```
 prompt ──▶ byte-level BPE (tokenizer.js) ──▶ token ids
                                                   │
   weights (INT4/INT8, fetched once, cached) ──────┤
                                                   ▼
  ┌──────────────────── your engine (C++ → WASM-SIMD) ─────────────────────┐
  │ embed → [×30 layers: RMSNorm → QKV → RoPE → GQA attn(+KV cache) →       │
  │          o_proj → RMSNorm → SwiGLU MLP] → final RMSNorm → tied LM head  │
  └────────────────────────────────────────────────────────────────────────┘
                                                   ▼
                       logits ──▶ sampler (greedy / temp / top-k / top-p) ──▶ next token
                                                   │  (runs in a Web Worker;
                                                   ▼   streams to the DOM)
                                              live token
```

Everything right of the tokenizer runs in a **Web Worker** so the UI never blocks; tokens stream to the page via `postMessage`. Weights are fetched once and stored with the **Cache API**, so repeat visits — and offline use — load instantly.

---

## Engineering notes (the honest details)

- **Decode is memory-bandwidth-bound, not compute-bound.** During *prefill* (the prompt) the matmul is a true matrix–matrix GEMM. During *decode* (one token at a time) it's a matrix–**vector** GEMV (M=1): the cost is streaming the weight matrix from memory, not arithmetic. This is exactly why INT4 helps — ~8× less weight traffic — and why decode optimization is about minimizing memory traffic and efficient dequant, not tiling cleverness.
- **Golden-reference validation drove the whole build.** Quantization/numerics bugs are *silent* — the model emits garbage with no stack trace. So `reference/dump_activations.py` dumps HuggingFace's per-layer hidden states + logits for a fixed prompt, and the C++ asserts each kernel against them (`reference/checker.py`). When something diverges, you binary-search the layer instead of staring at output. Per-layer cosine similarity stays >0.95 through all 30 layers even at INT4.
- **COOP/COEP.** `SharedArrayBuffer` (for the threaded build) requires cross-origin isolation: `Cross-Origin-Opener-Policy: same-origin` + `Cross-Origin-Embedder-Policy: require-corp`. The dev server ([web/serve.mjs](web/serve.mjs)) sets these directly. GitHub Pages can't set headers, so [web/coi-serviceworker.js](web/coi-serviceworker.js) injects them client-side.

---

## Run it locally

```bash
# 0. one-time: model weights + golden reference (Python: torch, transformers, numpy)
python reference/convert_weights.py --out reference/artifacts          # fp32 blob
python reference/dump_activations.py                                   # golden reference
python reference/quantize.py --in reference/artifacts --out reference/artifacts --group 32

# 1. native C++ engine (MSVC) — correctness + greedy vs HuggingFace
engine/build.bat
engine/nocloud.exe --weights reference/artifacts --quant q8 --gen 40

# 2. build the WASM-SIMD engine (Emscripten)
bash wasm/build.sh                       # -> web/engine.js + web/engine.wasm

# 3. validate WASM == native, and the full text pipeline
node wasm/test_parity.mjs q8             # token-for-token parity
node wasm/test_tokenizer.mjs             # tokenizer vs transformers (9/9)
node wasm/test_e2e.mjs "Once upon a time" 40 q8

# 4. serve the site (COOP/COEP enabled)
node web/serve.mjs                       # -> http://localhost:8080/web/
```

## Deploy (static, free)

`web/` is a pure static bundle. On Cloudflare Pages / Vercel / Netlify, set the COOP/COEP headers in host config. On GitHub Pages, the bundled `coi-serviceworker.js` injects them client-side. Host the quantized weight blob anywhere with CORS (a CDN or the HuggingFace Hub) and point `web/config.js` at it; the first visit downloads and caches it, every visit after is offline-capable.

---

## Status

**Done & validated:** fp32 native engine (Phase 1), INT8/INT4 quantization (Phase 2), WASM-SIMD browser engine with parity to native (Phase 3), tokenizer + Web Worker + HUD UI (Phase 5), static deploy + offline caching (Phase 6).

**Roadmap (upside):** a WebGPU/WGSL backend with a live runtime toggle (Phase 4), and a multi-threaded WASM matmul split across Web Workers over `SharedArrayBuffer` (the COOP/COEP plumbing is already in place).

---

### CV line

> Built a from-scratch LLM inference engine — custom WASM-SIMD GEMM/attention kernels, INT4/INT8 weight quantization, KV-cache — running SmolLM2-135M fully client-side in the browser at tens of tokens/sec, validated token-for-token against PyTorch. Zero server.
