<p align="center">
  <img src="https://img.shields.io/badge/Engine-From%20Scratch-black?style=for-the-badge&labelColor=1a1a2e&color=e94560" alt="Engine">
  <img src="https://img.shields.io/badge/Runtime-Browser%20(WASM%20+%20WebGPU)-black?style=for-the-badge&labelColor=1a1a2e&color=0f3460" alt="Runtime">
  <img src="https://img.shields.io/badge/Framework-None-black?style=for-the-badge&labelColor=1a1a2e&color=16213e" alt="Framework">
  <img src="https://img.shields.io/badge/Server-Zero-black?style=for-the-badge&labelColor=1a1a2e&color=533483" alt="Server">
</p>

<h1 align="center">NoCloud</h1>

<p align="center">
  <strong>A transformer LLM running entirely in your browser, on an inference engine written from scratch.</strong><br>
  Hand-written WASM-SIMD + WebGPU compute kernels. No ML framework. No server. No cloud.
</p>

<p align="center">
  <a href="#-architecture">Architecture</a> •
  <a href="#-performance">Performance</a> •
  <a href="#-kernel-inventory">Kernels</a> •
  <a href="#-quantization-engine">Quantization</a> •
  <a href="#-validation-methodology">Validation</a> •
  <a href="#-quickstart">Quickstart</a> •
  <a href="#-deployment">Deploy</a>
</p>

---

## What is this?

**NoCloud** is a production-grade, from-scratch LLM inference engine that runs a 135M-parameter transformer model **entirely client-side** in a standard browser tab. There is no server, no API key, no cloud dependency. After a one-time weight download (cached permanently), every matrix multiply, attention score, RoPE rotation, and sampled token is computed locally.

**The one rule:** the inference path is mine. No `transformers.js`, no ONNX Runtime Web, no WebLLM, no MLC-Web. Every GEMM, every fused dequant, every attention head — hand-written C++ compiled to WASM-SIMD, or hand-written WGSL compute shaders on the GPU.

> *Turn off your WiFi. It keeps going.*

---

## 🏗 Architecture

```
                                    ┌─────────────────────────────┐
                                    │         Browser Tab         │
                                    │                             │
   User Prompt ──────────────────►  │  ┌───────────────────────┐  │
                                    │  │      Main Thread       │  │
                                    │  │  index.html + app.js   │  │
                                    │  │  HUD / Token Stream    │  │
                                    │  └────────┬──────────────┘  │
                                    │           │ postMessage      │
                                    │           ▼                  │
                                    │  ┌───────────────────────┐  │
                                    │  │      Web Worker        │  │
                                    │  │  worker.js             │  │
                                    │  │  ┌──────────────────┐  │  │
                                    │  │  │  BPE Tokenizer   │  │  │
                                    │  │  │  (tokenizer.js)  │  │  │
                                    │  │  └────────┬─────────┘  │  │
                                    │  │           │ token ids   │  │
                                    │  │           ▼             │  │
                                    │  │  ┌─────────────────────┐│  │
                                    │  │  │  Backend Selector   ││  │
                                    │  │  │                     ││  │
                                    │  │  │  ┌──────┐ ┌──────┐ ││  │
                                    │  │  │  │ WASM │ │WebGPU│ ││  │
                                    │  │  │  │ SIMD │ │ WGSL │ ││  │
                                    │  │  │  └──┬───┘ └──┬───┘ ││  │
                                    │  │  └─────┼────────┼─────┘│  │
                                    │  │        ▼        ▼       │  │
                                    │  │     logits (Float32)    │  │
                                    │  │        │                │  │
                                    │  │        ▼                │  │
                                    │  │  ┌──────────────────┐   │  │
                                    │  │  │  Sampler          │  │  │
                                    │  │  │  greedy / temp /  │  │  │
                                    │  │  │  top-k / top-p    │  │  │
                                    │  │  └──────────────────┘   │  │
                                    │  └───────────────────────┘  │
                                    │         ▲                    │
                                    │         │ Cache API          │
                                    │  ┌──────┴──────────────┐    │
                                    │  │  Weight Store        │    │
                                    │  │  INT4: 98 MB         │    │
                                    │  │  INT8: 151 MB        │    │
                                    │  │  (download once,     │    │
                                    │  │   offline forever)   │    │
                                    │  └─────────────────────┘    │
                                    └─────────────────────────────┘
```

### Data Flow — Single Token Decode

```
token id ──► embed_tokens (dequant Q8 row)
                    │
                    ▼
          ╔═══════════════════════════════════════════════════════╗
          ║  ×30 Transformer Layers                              ║
          ║                                                       ║
          ║  RMSNorm ──► Q/K/V Projection (fused dequant GEMV)   ║
          ║      │                                                ║
          ║      ├──► RoPE (rotary position embedding)           ║
          ║      │                                                ║
          ║      ├──► KV Cache Append                            ║
          ║      │                                                ║
          ║      ├──► GQA Causal Attention (9Q / 3KV heads)      ║
          ║      │                                                ║
          ║      ├──► O Projection + Residual                    ║
          ║      │                                                ║
          ║      └──► RMSNorm ──► SwiGLU MLP ──► Residual       ║
          ╚═══════════════════════════════════════════════════════╝
                    │
                    ▼
          Final RMSNorm ──► Tied LM Head (49,152-vocab) ──► logits
                    │
                    ▼
          Sampler (greedy | temperature | top-k | nucleus) ──► next token
```

---

## ⚡ Performance

All numbers measured, not estimated. Validation methodology documented below.

### Throughput — WASM-SIMD (Single-Threaded)

| Metric | INT8 (SIMD) | INT4 (Mixed) |
|:---|:---:|:---:|
| **Decode Speed** | **~43 tok/s** | ~10.5 tok/s |
| **Time to First Token** (5-tok prompt) | **~96 ms** | ~470 ms |
| **Weight Blob Size** | 151 MB | **98 MB** |
| **Compression vs fp32** | 3.55× | **5.47×** |

> **Why INT8 is faster despite being larger:** Decode is a memory-bandwidth-bound **GEMV** (M=1). The INT8 SIMD path uses hand-written `wasm_f32x4` intrinsics with 4 independent accumulators and fused group-scale dequantization. INT4's 2× smaller footprint is offset by more complex nibble unpacking that currently lacks SIMD coverage. The INT4 win is download size, not decode throughput.

### Numerical Fidelity

| Scheme | Logits Cos-Sim vs fp32 | Greedy Match vs fp32 | Per-Layer Hidden Cos-Sim |
|:---|:---:|:---:|:---:|
| **INT8** (g32) | **0.99976** | ✅ Identical | >0.999 |
| **INT4** (g32, mixed) | 0.937 | First token matches | **>0.95 through all 30 layers** |

---

## 🔧 Kernel Inventory

Every kernel is hand-written. No cuBLAS, no Eigen, no BLAS abstraction.

### CPU Kernels — C++ / WASM-SIMD

| Kernel | File | SIMD | Description |
|:---|:---|:---:|:---|
| `matmul` | [`engine/kernels/matmul.cpp`](engine/kernels/matmul.cpp) | ✅ | fp32 GEMM/GEMV. 4× `wasm_f32x4` accumulators, unrolled ×16, scalar tail for non-aligned K. |
| `matmul_q8` | [`engine/kernels/dequant.cpp`](engine/kernels/dequant.cpp) | ✅ | Fused INT8 dequant GEMV. Widens 16 `int8` → 4× `f32x4` lanes, group-scale applied per block. |
| `matmul_q4` | [`engine/kernels/dequant.cpp`](engine/kernels/dequant.cpp) | — | INT4 nibble-packed dequant GEMV. Sign-extends 4-bit → scalar, group-scale per block. |
| `attention` | [`engine/kernels/attention.cpp`](engine/kernels/attention.cpp) | — | Causal GQA scaled-dot-product. 9 query heads / 3 KV heads (`n_rep=3`). Stable max-subtracted softmax. |
| `rmsnorm` | [`engine/kernels/rmsnorm.cpp`](engine/kernels/rmsnorm.cpp) | — | Per-row root-mean-square normalization with learned affine weight. |
| `rope` | [`engine/kernels/rope.cpp`](engine/kernels/rope.cpp) | — | Non-interleaved (NeoX/HF) rotary position embedding. `θ=100,000`. |
| `swiglu` | [`engine/kernels/swiglu.cpp`](engine/kernels/swiglu.cpp) | — | Fused `SiLU(gate) ⊙ up` activation for the MLP block. |
| `dequant_row` | [`engine/kernels/dequant.cpp`](engine/kernels/dequant.cpp) | — | Single-row dequantization for embedding lookup (Q8 and Q4). |

### GPU Kernels — WGSL Compute Shaders

| Shader | Entry Point | Workgroup | Description |
|:---|:---|:---:|:---|
| RMSNorm | `rmsnorm_main` | 64 | Per-row vectorized normalization. |
| RoPE | `rope_main` | 256 | Parallel rotary embedding across all (row, head, dim/2) tuples. |
| KV Cache Update | `update_kv_main` | 256 | Direct scatter of K/V projections into layer cache buffers. |
| GQA Attention | `attention_main` | 64 | Per-(query, head) causal attention with register-file `scores[2048]`. |
| Matmul fp32 | `matmul_f32_main` | 16×16 | 2D tiled GEMM for fp32 weights. |
| Matmul Q8 | `matmul_q8_main` | 16×16 | Fused INT8 → fp32 dequant GEMM with byte-unpacking. |
| Matmul Q4 | `matmul_q4_main` | 16×16 | Fused INT4 → fp32 dequant GEMM with nibble-unpacking. |
| SwiGLU | `swiglu_main` | 256 | Parallel `silu(gate) * up` across all elements. |
| Residual Add | `add_main` | 256 | Element-wise vector addition for skip connections. |
| Embedding (Q8) | `embed_q8_main` | 256 | GPU-side dequantizing lookup from the tied INT8 embed matrix. |

All 10 shaders live in a single module: [`web/webgpu_engine.js`](web/webgpu_engine.js).

---

## 📦 Quantization Engine

### Design

| Property | Value |
|:---|:---|
| **Scheme** | Weight-only, group-wise symmetric (W8A16 / W4A16) |
| **Group size** | 32 elements along the in-features (K) axis |
| **Scale formula** | `scale_g = max(|w ∈ group|) / QMAX` |
| **INT8 range** | `[-127, +127]`, stored as `int8` (1 byte/elem) |
| **INT4 range** | `[-7, +7]`, packed as 2 signed nibbles per `uint8` (0.5 byte/elem) |
| **Mixed precision** | INT4 build keeps `embed_tokens` at INT8 (drives both embedding lookup + 49k-vocab LM head — 4-bit error there dominates logits) |
| **1-D tensors** | RMSNorm weights kept fp32 (tiny, sensitivity-critical) |

### Implementation

```
reference/quantize.py
├── read_fp32_blob()         # Load weights.bin + manifest
├── quantize_group()         # Symmetric group-wise quantization [N, K] → (q, scales)
├── pack_int4()              # Nibble packing: two signed 4-bit per uint8
└── main()                   # Produces weights_q8.bin/manifest + weights_q4.bin/manifest
```

### Manifest Format

```
<tensor_count> <group_size>
<name> <dtype:0|1|2> <ndim> <d0..dn> <q_offset_bytes> <q_bytes> <scale_offset> <scale_bytes>
```

Self-contained: the manifest + one `.bin` blob are everything needed to reconstruct all weights.

---

## ✅ Validation Methodology

Quantization and low-level numerical bugs are **silent** — the model emits garbage with no stack trace. NoCloud uses a multi-layer validation pipeline that catches divergence at every level:

### Layer 0: Golden Reference (Python)

[`reference/dump_activations.py`](reference/dump_activations.py) runs the HuggingFace `transformers` model on a fixed prompt and dumps every intermediate activation as a binary file:

```
reference/artifacts/activations/
├── embed.bin           # embedding output
├── l0_q.bin            # layer 0 Q projection (pre-RoPE)
├── l0_k.bin            # layer 0 K projection (pre-RoPE)
├── l0_v.bin            # layer 0 V projection
├── l0_attn_in.bin      # attention output (before O proj)
├── l0_gate.bin         # MLP gate projection
├── l0_up.bin           # MLP up projection
├── l0_down.bin         # MLP down projection
├── layer0_hidden.bin   # full hidden state after layer 0
│   ...
├── layer29_hidden.bin  # full hidden state after layer 29
├── final_norm.bin      # output of final RMSNorm
├── logits.bin          # [5, 49152] logits matrix
└── greedy.json         # expected greedy rollout token ids
```

[`reference/checker.py`](reference/checker.py) computes per-tensor cosine similarity against this golden reference. When something diverges, you binary-search by layer instead of staring at output.

### Layer 1: Native C++ vs HuggingFace

```bash
engine/nocloud.exe --weights reference/artifacts --quant q8 --gen 40
# Greedy rollout matches HF transformers token-for-token ✓
```

### Layer 2: WASM vs Native (Token-for-Token Parity)

[`wasm/test_parity.mjs`](wasm/test_parity.mjs) — loads the WASM-SIMD engine, runs a greedy rollout on a fixed prompt, and asserts **token-for-token identity** with the native C++ output. Passes for both `q8` and `q4`.

```bash
node wasm/test_parity.mjs q8   # PARITY OK — WASM matches native token-for-token ✓
node wasm/test_parity.mjs q4   # PARITY OK — WASM matches native token-for-token ✓
```

### Layer 3: WebGPU Shader Logic Validation

[`wasm/test_webgpu_logic.mjs`](wasm/test_webgpu_logic.mjs) — re-implements every WGSL shader's index arithmetic on the CPU (Q8/Q4 unpack, RoPE, GQA attention, embedding dequant) over the real quantized blob, and compares the resulting logits against the fp32 HuggingFace reference. If any shader logic is wrong (transpose, packing, uniform encoding), this diverges exactly as the GPU would.

```bash
node wasm/test_webgpu_logic.mjs q4   # argmax match ✓, logits cos-sim = 0.937
```

### Layer 4: Tokenizer vs `transformers`

[`wasm/test_tokenizer.mjs`](wasm/test_tokenizer.mjs) — 9-case battery including digits, CJK/accented Unicode, punctuation, newlines, multi-space, and empty string. Validates both encode and decode round-trip.

```bash
node wasm/test_tokenizer.mjs   # 9/9 passed ✓
```

### Layer 5: End-to-End Text Pipeline

[`wasm/test_e2e.mjs`](wasm/test_e2e.mjs) — full pipeline: text prompt → BPE encode → WASM engine → sample → BPE decode → text. Proves the browser path end-to-end minus the DOM.

```bash
node wasm/test_e2e.mjs "The meaning of life is" 40 q8
# "The meaning of life is to live for the sake of others."
```

---

## 🧱 Project Structure

```
NoCloud/
├── engine/                          # C++ inference engine (compiles native + WASM)
│   ├── config.h                     # SmolLM2-135M architecture constants
│   ├── model.{h,cpp}               # Forward pass: embed → ×30 layers → logits
│   ├── qweights.{h,cpp}            # Unified fp32 / INT8 / INT4 weight store
│   ├── sampler.{h,cpp}             # Greedy + temperature + top-k + top-p
│   ├── main.cpp                     # Native CLI entry point
│   └── kernels/
│       ├── matmul.cpp               # GEMM/GEMV (fp32, wasm_f32x4 SIMD)
│       ├── dequant.cpp              # Fused INT8/INT4 dequant matmul (SIMD)
│       ├── attention.cpp            # Causal GQA scaled-dot-product
│       ├── rmsnorm.cpp              # RMSNorm
│       ├── rope.cpp                 # Rotary position embedding
│       ├── swiglu.cpp               # SwiGLU activation
│       ├── kernels.h                # Kernel declarations
│       └── simd.h                   # WASM 128-bit SIMD helpers
│
├── wasm/                            # WebAssembly build + validation
│   ├── wasm_api.cpp                 # C boundary: JS host ↔ C++ engine
│   ├── build.sh                     # Emscripten compile script (-O3 -msimd128)
│   ├── test_parity.mjs              # WASM == native parity (q4, q8)
│   ├── test_tokenizer.mjs           # BPE vs transformers (9/9)
│   ├── test_e2e.mjs                 # Full text pipeline validation
│   ├── test_webgpu_logic.mjs        # GPU shader logic CPU re-impl validation
│   └── bench.mjs                    # Throughput benchmark
│
├── web/                             # Browser application (pure static)
│   ├── index.html                   # UI: prompt input, token stream, HUD
│   ├── app.js                       # DOM orchestration + HUD controls
│   ├── worker.js                    # Web Worker: non-blocking inference
│   ├── tokenizer.js                 # Hand-written byte-level BPE
│   ├── webgpu_engine.js             # WebGPU backend (10 WGSL compute shaders)
│   ├── config.js                    # Weight URLs + scheme selection
│   ├── engine.{js,wasm}             # Emscripten-compiled WASM module
│   ├── serve.mjs                    # Dev server (COOP/COEP headers)
│   ├── coi-serviceworker.js         # GitHub Pages COI header shim
│   └── tokenizer/                   # BPE vocabulary + merge rules
│
├── reference/                       # Python toolchain + golden reference
│   ├── convert_weights.py           # HuggingFace → flat fp32 blob
│   ├── dump_activations.py          # Per-layer golden activations
│   ├── quantize.py                  # INT8/INT4 quantization
│   ├── checker.py                   # Cosine-similarity validation
│   ├── model_config.md              # Architecture documentation
│   └── artifacts/                   # Weights + activations (gitignored)
│
└── project_status.md                # Validation evidence + measured numbers
```

---

## 🚀 Quickstart

### Prerequisites

| Tool | Purpose |
|:---|:---|
| Python 3.10+ | Weight conversion + quantization |
| `torch`, `transformers`, `numpy` | Golden reference generation |
| Emscripten (emsdk) | WASM-SIMD compilation |
| Node.js 22+ | Validation tests + dev server |
| MSVC / Clang | Native C++ build (optional) |

### Build

```bash
# 0. Golden reference + quantized weights
python reference/convert_weights.py --out reference/artifacts
python reference/dump_activations.py
python reference/quantize.py --in reference/artifacts --out reference/artifacts --group 32

# 1. Native C++ (optional — for validation only)
engine/build.bat                     # MSVC
engine/nocloud.exe --weights reference/artifacts --quant q8 --gen 40

# 2. WASM-SIMD engine
bash wasm/build.sh                   # → web/engine.js + web/engine.wasm

# 3. Validate
node wasm/test_parity.mjs q8         # WASM == native, token-for-token
node wasm/test_parity.mjs q4         # WASM == native, token-for-token
node wasm/test_tokenizer.mjs         # BPE 9/9
node wasm/test_e2e.mjs "Once upon a time" 40 q8

# 4. Run
node web/serve.mjs                   # → http://localhost:8080/web/
```

---

## 🌐 Deployment

`web/` is a **pure static bundle**. No server logic, no build step, no bundler.

### Static Hosting (Cloudflare Pages / Vercel / Netlify)

Set these response headers in your host config:
```
Cross-Origin-Opener-Policy: same-origin
Cross-Origin-Embedder-Policy: require-corp
```

### GitHub Pages

Headers can't be set directly — the bundled [`coi-serviceworker.js`](web/coi-serviceworker.js) injects them client-side on first visit, then the page reloads with full `SharedArrayBuffer` support.

### Weight Hosting

Host the quantized weight blob (98 MB for INT4, 151 MB for INT8) anywhere with CORS — a CDN, Cloudflare R2, or the HuggingFace Hub. Point [`web/config.js`](web/config.js) at the URL. The first visit downloads and caches it via the Cache API; every subsequent visit (including offline) loads instantly from local storage.

---

## 🔬 Engineering Notes

### Decode is memory-bandwidth-bound, not compute-bound

During **prefill** (processing the prompt), the matmul is a true matrix–matrix GEMM. During **decode** (one token at a time), it degenerates to a matrix–**vector** GEMV (M=1): the cost is streaming the weight matrix from memory, not FLOPs. This is exactly why quantization helps (less weight traffic) and why decode optimization is about minimizing memory bandwidth, not tiling cleverness.

### Golden-reference-driven development

Quantization and numerical bugs are *silent* — the model outputs garbage with no stack trace or crash. The entire development cycle was driven by dumping HuggingFace's per-layer hidden states and asserting each kernel against them. When something diverges, you binary-search the layer instead of guessing. Per-layer cosine similarity stays >0.95 through all 30 layers even at INT4, confirming the nibble packing is correct and the logit drop is amplified small error, not a bug.

### COOP/COEP and SharedArrayBuffer

`SharedArrayBuffer` (needed for the threaded WASM build roadmap) requires cross-origin isolation. The dev server sets `Cross-Origin-Opener-Policy: same-origin` + `Cross-Origin-Embedder-Policy: require-corp` directly. For hosts that can't set headers (like GitHub Pages), `coi-serviceworker.js` intercepts fetch responses and injects them client-side.

### Why "mixed precision" in INT4

The tied `embed_tokens` weight matrix is used for **both** the embedding lookup (input) and the LM head (output over 49,152 tokens). 4-bit quantization error on this single matrix dominates the logits vector. Keeping it at INT8 — a marginal size increase — gives a disproportionate quality improvement. This is why the INT4 build has `cos_sim = 0.937` instead of something much worse.

---

## 📊 Model Card

| Property | Value |
|:---|:---|
| **Model** | SmolLM2-135M (HuggingFace `HuggingFaceTB/SmolLM2-135M`) |
| **Architecture** | Llama-family decoder-only transformer |
| **Parameters** | ~135M |
| **Hidden size** | 576 |
| **Layers** | 30 |
| **Attention** | Grouped-Query (9 Q-heads, 3 KV-heads, `n_rep=3`) |
| **Head dimension** | 64 |
| **MLP** | SwiGLU (intermediate = 1536) |
| **Normalization** | RMSNorm (ε = 1e-5) |
| **Position encoding** | RoPE (θ = 100,000, non-interleaved/NeoX) |
| **Vocabulary** | 49,152 tokens (byte-level BPE) |
| **Max context** | 8,192 (inference: 2,048 default, configurable) |
| **Tied embeddings** | Yes (LM head reuses `embed_tokens.weight`) |

---

## 🗺 Roadmap

- [x] Phase 0 — Setup + golden reference pipeline
- [x] Phase 1 — fp32 native C++ engine (validated token-for-token vs HF)
- [x] Phase 2 — INT8 + INT4 quantization (3.55× / 5.47× compression)
- [x] Phase 3 — WASM-SIMD browser engine (parity with native)
- [x] Phase 4 — WebGPU/WGSL GPU backend (10 compute shaders)
- [x] Phase 5 — Tokenizer + Web Worker + HUD UI
- [x] Phase 6 — Static deploy + offline caching (COOP/COEP)
- [ ] Phase 7 — Multi-threaded WASM matmul via `SharedArrayBuffer` + Web Workers
- [ ] Phase 8 — Tiled/workgroup-shared WGSL GEMM for GPU perf parity
- [ ] Phase 9 — KV-cache quantization (INT8 cache for longer context at lower memory)

---

## 🧮 Tech Stack

| Layer | Technology | Role |
|:---|:---|:---|
| **Inference Engine** | C++17 | Core forward pass, KV cache, all kernels |
| **SIMD** | `wasm_f32x4` (128-bit) | Vectorized fp32 + INT8 matmul |
| **WASM Compiler** | Emscripten (`-O3 -msimd128`) | C++ → WebAssembly + JS glue |
| **GPU Compute** | WebGPU + WGSL | 10 hand-written compute shaders |
| **Tokenizer** | JavaScript (hand-written) | Byte-level BPE (encode + decode) |
| **Quantization** | Python + NumPy | Group-wise symmetric INT8/INT4 |
| **Validation** | Python (PyTorch + transformers) | Golden reference + per-layer assertion |
| **Web Frontend** | Vanilla HTML/CSS/JS | Zero-dependency UI |
| **Concurrency** | Web Workers | Non-blocking inference |
| **Caching** | Cache API + Service Worker | Offline-capable weight persistence |
| **Headers** | COOP/COEP | `SharedArrayBuffer` readiness |

---

<p align="center">
  <sub>Built from scratch. No framework. No server. No cloud. Just math.</sub>
</p>
