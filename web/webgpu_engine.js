// webgpu_engine.js -- WebGPU inference engine for NoCloud (Phase 4).
//
// Implements weight parsing, WGSL compute shaders, and the host orchestration
// for SmolLM2-135M inference running entirely on the GPU.

// --- Helper: parse manifest text ---
export function parseManifest(manifestText, quantized) {
  const lines = manifestText.split("\n");
  const firstLine = lines[0].trim().split(/\s+/);
  const count = parseInt(firstLine[0]);
  const group = (quantized && firstLine.length > 1) ? parseInt(firstLine[1]) : 0;
  
  const index = {};
  for (let i = 1; i <= count; i++) {
    const line = lines[i].trim();
    if (!line) continue;
    const parts = line.split(/\s+/);
    const name = parts[0];
    let code = 0;
    let ndim = 0;
    let shape = [];
    let q_off = 0;
    let q_bytes = 0;
    let s_off = 0;
    let s_bytes = 0;
    
    if (!quantized) {
      ndim = parseInt(parts[1]);
      for (let d = 0; d < ndim; d++) {
        shape.push(parseInt(parts[2 + d]));
      }
      const idx = 2 + ndim;
      q_off = parseInt(parts[idx]) * 4; // C++ convert_weights manifest offsets are in floats
      q_bytes = parseInt(parts[idx + 1]) * 4;
      code = 0; // FP32
    } else {
      code = parseInt(parts[1]);
      ndim = parseInt(parts[2]);
      for (let d = 0; d < ndim; d++) {
        shape.push(parseInt(parts[3 + d]));
      }
      const idx = 3 + ndim;
      q_off = parseInt(parts[idx]); // Quantized offsets are already in bytes
      q_bytes = parseInt(parts[idx + 1]);
      s_off = parseInt(parts[idx + 2]);
      s_bytes = parseInt(parts[idx + 3]);
    }
    
    index[name] = {
      type: code, // 0 = F32, 1 = Q8, 2 = Q4
      shape,
      group,
      q_off,
      q_bytes,
      s_off,
      s_bytes
    };
  }
  return index;
}

// --- WGSL Compute Shaders ---
const WGSL_SHADERS = `
// 1. RMSNorm
struct RMSNormParams {
  M: u32,
  D: u32,
  eps: f32,
  pad: u32,
};
@group(0) @binding(0) var<uniform> rms_params: RMSNormParams;
@group(0) @binding(1) var<storage, read> rms_x: array<f32>;
@group(0) @binding(2) var<storage, read> rms_w: array<f32>;
@group(0) @binding(3) var<storage, read_write> rms_out: array<f32>;

@compute @workgroup_size(64)
fn rmsnorm_main(@builtin(global_invocation_id) id: vec3<u32>) {
  let row = id.x;
  if (row >= rms_params.M) { return; }
  let D = rms_params.D;
  let row_offset = row * D;

  var ss: f32 = 0.0;
  for (var d: u32 = 0u; d < D; d++) {
    let val = rms_x[row_offset + d];
    ss += val * val;
  }
  let inv = 1.0 / sqrt(ss / f32(D) + rms_params.eps);
  for (var d: u32 = 0u; d < D; d++) {
    rms_out[row_offset + d] = rms_x[row_offset + d] * inv * rms_w[d];
  }
}

// 2. RoPE
struct RoPEParams {
  rows: u32,
  nheads: u32,
  head_dim: u32,
  pos0: u32,
  theta: f32,
};
@group(0) @binding(0) var<uniform> rope_params: RoPEParams;
@group(0) @binding(1) var<storage, read_write> rope_x: array<f32>;

@compute @workgroup_size(256)
fn rope_main(@builtin(global_invocation_id) id: vec3<u32>) {
  let idx = id.x;
  let half = rope_params.head_dim / 2u;
  let total_threads = rope_params.rows * rope_params.nheads * half;
  if (idx >= total_threads) { return; }

  let i = idx % half;
  let temp1 = idx / half;
  let h = temp1 % rope_params.nheads;
  let r = temp1 / rope_params.nheads;

  let pos = rope_params.pos0 + r;
  let head_dim = rope_params.head_dim;
  let nheads = rope_params.nheads;

  let inv_freq = pow(rope_params.theta, -f32(i) / f32(half));
  let a = f32(pos) * inv_freq;
  let c = cos(a);
  let s = sin(a);

  let xv_offset = (r * nheads + h) * head_dim;
  let x0 = rope_x[xv_offset + i];
  let x1 = rope_x[xv_offset + i + half];

  rope_x[xv_offset + i]        = x0 * c - x1 * s;
  rope_x[xv_offset + i + half] = x1 * c + x0 * s;
}

// 3. Update KV Cache
struct KVParams {
  M: u32,
  pos0: u32,
  KVD: u32,
  pad: u32,
};
@group(0) @binding(0) var<uniform> kv_params: KVParams;
@group(0) @binding(1) var<storage, read> kv_k: array<f32>;
@group(0) @binding(2) var<storage, read> kv_v: array<f32>;
@group(0) @binding(3) var<storage, read_write> kv_k_cache: array<f32>;
@group(0) @binding(4) var<storage, read_write> kv_v_cache: array<f32>;

@compute @workgroup_size(256)
fn update_kv_main(@builtin(global_invocation_id) id: vec3<u32>) {
  let idx = id.x;
  let total = kv_params.M * kv_params.KVD;
  if (idx >= total) { return; }

  let d = idx % kv_params.KVD;
  let i = idx / kv_params.KVD;

  let cache_offset = (kv_params.pos0 + i) * kv_params.KVD + d;
  kv_k_cache[cache_offset] = kv_k[idx];
  kv_v_cache[cache_offset] = kv_v[idx];
}

// 4. GQA Attention Core
struct AttnParams {
  Mq: u32,
  q_pos0: u32,
  kv_len: u32,
  num_heads: u32,
  head_dim: u32,
  num_kv_heads: u32,
  max_ctx: u32,
  pad: u32,
};
@group(0) @binding(0) var<uniform> attn_params: AttnParams;
@group(0) @binding(1) var<storage, read> attn_q: array<f32>;
@group(0) @binding(2) var<storage, read> attn_k_cache: array<f32>;
@group(0) @binding(3) var<storage, read> attn_v_cache: array<f32>;
@group(0) @binding(4) var<storage, read_write> attn_out: array<f32>;

@compute @workgroup_size(64)
fn attention_main(@builtin(global_invocation_id) id: vec3<u32>) {
  let idx = id.x;
  let H = attn_params.num_heads;
  let total_tasks = attn_params.Mq * H;
  if (idx >= total_tasks) { return; }

  let h = idx % H;
  let m = idx / H;

  let qpos = attn_params.q_pos0 + m;
  let HD = attn_params.head_dim;
  let QD = H * HD;
  let KVD = attn_params.num_kv_heads * HD;
  let n_rep = H / attn_params.num_kv_heads;
  let scale = 1.0 / sqrt(f32(HD));

  let kv = h / n_rep;
  let q_offset = m * QD + h * HD;

  // Per-invocation scratch for this (query, head)'s causal scores. Sized to max context
  // (2048) so it never overflows regardless of how many query rows prefill processes.
  var scores: array<f32, 2048>;

  // 1. dot products  q · k_j  for j <= qpos (causal)
  var maxs: f32 = -1e38;
  for (var j: u32 = 0u; j <= qpos; j++) {
    let k_offset = j * KVD + kv * HD;
    var dot: f32 = 0.0;
    for (var d: u32 = 0u; d < HD; d++) {
      dot += attn_q[q_offset + d] * attn_k_cache[k_offset + d];
    }
    dot *= scale;
    scores[j] = dot;
    if (dot > maxs) { maxs = dot; }
  }

  // 2. softmax (max-subtracted)
  var sum: f32 = 0.0;
  for (var j: u32 = 0u; j <= qpos; j++) {
    let e = exp(scores[j] - maxs);
    scores[j] = e;
    sum += e;
  }
  let inv_sum = 1.0 / sum;

  // 3. weighted sum of values
  let out_offset = m * QD + h * HD;
  for (var d: u32 = 0u; d < HD; d++) {
    var val: f32 = 0.0;
    for (var j: u32 = 0u; j <= qpos; j++) {
      let v_offset = j * KVD + kv * HD;
      val += scores[j] * inv_sum * attn_v_cache[v_offset + d];
    }
    attn_out[out_offset + d] = val;
  }
}

// 5. Matmul FP32
struct MatmulParams {
  M: u32,
  K: u32,
  N: u32,
  x_offset: u32,
};
@group(0) @binding(0) var<uniform> mm_params: MatmulParams;
@group(0) @binding(1) var<storage, read> mm_x: array<f32>;
@group(0) @binding(2) var<storage, read> mm_W: array<f32>;
@group(0) @binding(3) var<storage, read_write> mm_y: array<f32>;

@compute @workgroup_size(16, 16)
fn matmul_f32_main(@builtin(global_invocation_id) global_id: vec3<u32>) {
  let m = global_id.x;
  let n = global_id.y;
  if (m >= mm_params.M || n >= mm_params.N) { return; }

  let K = mm_params.K;
  let N = mm_params.N;
  var acc: f32 = 0.0;
  let x_offset = mm_params.x_offset + m * K;
  let w_offset = n * K;
  for (var k: u32 = 0u; k < K; k++) {
    acc += mm_x[x_offset + k] * mm_W[w_offset + k];
  }
  mm_y[m * N + n] = acc;
}

// 6. Matmul Q8 (INT8)
struct MatmulQ8Params {
  M: u32,
  K: u32,
  N: u32,
  group: u32,
  x_offset: u32,
  pad0: u32,
  pad1: u32,
  pad2: u32,
};
@group(0) @binding(0) var<uniform> q8_params: MatmulQ8Params;
@group(0) @binding(1) var<storage, read> q8_x: array<f32>;
@group(0) @binding(2) var<storage, read> q8_W: array<u32>;
@group(0) @binding(3) var<storage, read> q8_scales: array<f32>;
@group(0) @binding(4) var<storage, read_write> q8_y: array<f32>;

@compute @workgroup_size(16, 16)
fn matmul_q8_main(@builtin(global_invocation_id) global_id: vec3<u32>) {
  let m = global_id.x;
  let n = global_id.y;
  if (m >= q8_params.M || n >= q8_params.N) { return; }

  let K = q8_params.K;
  let N = q8_params.N;
  let group = q8_params.group;
  let ng = K / group;

  let x_offset = q8_params.x_offset + m * K;
  let w_row_u32 = K / 4u;
  let w_offset = n * w_row_u32;
  let s_offset = n * ng;

  var acc: f32 = 0.0;
  var k: u32 = 0u;
  for (var g: u32 = 0u; g < ng; g++) {
    var ga: f32 = 0.0;
    for (var j: u32 = 0u; j < group; j++) {
      let curr_k = k + j;
      let u32_idx = curr_k / 4u;
      let byte_idx = curr_k % 4u;
      let packed_val = q8_W[w_offset + u32_idx];
      
      let shift = byte_idx * 8u;
      let byte_val = (packed_val >> shift) & 0xFFu;
      var w_val = i32(byte_val);
      if (w_val >= 128) { w_val -= 256; }
      
      ga += q8_x[x_offset + curr_k] * f32(w_val);
    }
    acc += ga * q8_scales[s_offset + g];
    k += group;
  }
  q8_y[m * N + n] = acc;
}

// 7. Matmul Q4 (INT4)
struct MatmulQ4Params {
  M: u32,
  K: u32,
  N: u32,
  group: u32,
  x_offset: u32,
  pad0: u32,
  pad1: u32,
  pad2: u32,
};
@group(0) @binding(0) var<uniform> q4_params: MatmulQ4Params;
@group(0) @binding(1) var<storage, read> q4_x: array<f32>;
@group(0) @binding(2) var<storage, read> q4_W: array<u32>;
@group(0) @binding(3) var<storage, read> q4_scales: array<f32>;
@group(0) @binding(4) var<storage, read_write> q4_y: array<f32>;

@compute @workgroup_size(16, 16)
fn matmul_q4_main(@builtin(global_invocation_id) global_id: vec3<u32>) {
  let m = global_id.x;
  let n = global_id.y;
  if (m >= q4_params.M || n >= q4_params.N) { return; }

  let K = q4_params.K;
  let N = q4_params.N;
  let group = q4_params.group;
  let ng = K / group;

  let x_offset = q4_params.x_offset + m * K;
  let w_row_u32 = K / 8u;
  let w_offset = n * w_row_u32;
  let s_offset = n * ng;

  var acc: f32 = 0.0;
  var k: u32 = 0u;
  for (var g: u32 = 0u; g < ng; g++) {
    var ga: f32 = 0.0;
    for (var j: u32 = 0u; j < group; j++) {
      let curr_k = k + j;
      let u32_idx = curr_k / 8u;
      let nibble_idx = curr_k % 8u;
      let packed_val = q4_W[w_offset + u32_idx];
      
      let byte_idx = nibble_idx / 2u;
      let is_high = (nibble_idx % 2u) == 1u;
      let byte_shift = byte_idx * 8u;
      let byte_val = (packed_val >> byte_shift) & 0xFFu;
      
      var nibble: u32 = 0u;
      if (is_high) {
        nibble = byte_val >> 4u;
      } else {
        nibble = byte_val & 0x0Fu;
      }
      var w_val = i32(nibble);
      if (w_val >= 8) { w_val -= 16; }
      
      ga += q4_x[x_offset + curr_k] * f32(w_val);
    }
    acc += ga * q4_scales[s_offset + g];
    k += group;
  }
  q4_y[m * N + n] = acc;
}

// 8. SwiGLU
struct SwiGLUParams {
  M: u32,
  I: u32,
};
@group(0) @binding(0) var<uniform> swi_params: SwiGLUParams;
@group(0) @binding(1) var<storage, read> swi_gate: array<f32>;
@group(0) @binding(2) var<storage, read> swi_up: array<f32>;
@group(0) @binding(3) var<storage, read_write> swi_out: array<f32>;

@compute @workgroup_size(256)
fn swiglu_main(@builtin(global_invocation_id) id: vec3<u32>) {
  let idx = id.x;
  let n = swi_params.M * swi_params.I;
  if (idx >= n) { return; }

  let g = swi_gate[idx];
  let silu = g / (1.0 + exp(-g));
  swi_out[idx] = silu * swi_up[idx];
}

// 9. Add
struct AddParams {
  size: u32,
};
@group(0) @binding(0) var<uniform> add_params: AddParams;
@group(0) @binding(1) var<storage, read_write> add_x: array<f32>;
@group(0) @binding(2) var<storage, read> add_y: array<f32>;

@compute @workgroup_size(256)
fn add_main(@builtin(global_invocation_id) id: vec3<u32>) {
  let idx = id.x;
  if (idx >= add_params.size) { return; }
  add_x[idx] += add_y[idx];
}

// 10. Embedding Lookup (Q8-dequantizing).
// The tied embed_tokens matrix is stored INT8 (group-wise symmetric) in both the q8 and
// q4 builds, so the lookup must dequantize: hidden[i,d] = int8(W[tok,d]) * scale[tok, d/group].
struct EmbedParams {
  n: u32,
  H: u32,
  group: u32,
  pad: u32,
};
@group(0) @binding(0) var<uniform> emb_params: EmbedParams;
@group(0) @binding(1) var<storage, read> emb_tokens: array<i32>;
@group(0) @binding(2) var<storage, read> emb_weight: array<u32>;   // packed int8
@group(0) @binding(3) var<storage, read> emb_scales: array<f32>;
@group(0) @binding(4) var<storage, read_write> emb_hidden: array<f32>;

@compute @workgroup_size(256)
fn embed_q8_main(@builtin(global_invocation_id) id: vec3<u32>) {
  let idx = id.x;
  let H = emb_params.H;
  let total = emb_params.n * H;
  if (idx >= total) { return; }

  let d = idx % H;
  let i = idx / H;
  let tok = emb_tokens[i];
  if (tok < 0) { emb_hidden[idx] = 0.0; return; }

  let ng = H / emb_params.group;
  let elem = u32(tok) * H + d;                  // int8 element index (row-major [V,H])
  let packed = emb_weight[elem / 4u];
  let byte_val = (packed >> ((elem % 4u) * 8u)) & 0xFFu;
  var w_val = i32(byte_val);
  if (w_val >= 128) { w_val -= 256; }
  let scale = emb_scales[u32(tok) * ng + d / emb_params.group];
  emb_hidden[idx] = f32(w_val) * scale;
}
`;

// --- WebGPU Engine Implementation Class ---
export class WebGPUEngine {
  constructor(cfg) {
    this.cfg = cfg;
    this.device = null;
    this.max_ctx = 2048;
    this.cache_len = 0;
    this.weights = {};
    
    // Pipelines
    this.pipelines = {};
    
    // Intermediate buffers
    this.buffers = {};
    
    // KV Cache
    this.k_caches = [];
    this.v_caches = [];
    
    // Uniforms
    this.uniforms = {
      embed: null,
      final_norm: null,
      logits: null,
      layers: [],
    };
  }

  async init() {
    if (!navigator.gpu) throw new Error("WebGPU not supported in this browser.");
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) throw new Error("No WebGPU adapter found.");
    this.device = await adapter.requestDevice();

    const shaderModule = this.device.createShaderModule({ code: WGSL_SHADERS });

    // Helper: compile compute pipeline
    const createPipeline = (entryPoint) => {
      return this.device.createComputePipeline({
        layout: "auto",
        compute: { module: shaderModule, entryPoint }
      });
    };

    this.pipelines.rmsnorm = createPipeline("rmsnorm_main");
    this.pipelines.rope = createPipeline("rope_main");
    this.pipelines.update_kv = createPipeline("update_kv_main");
    this.pipelines.attention = createPipeline("attention_main");
    this.pipelines.matmul_f32 = createPipeline("matmul_f32_main");
    this.pipelines.matmul_q8 = createPipeline("matmul_q8_main");
    this.pipelines.matmul_q4 = createPipeline("matmul_q4_main");
    this.pipelines.swiglu = createPipeline("swiglu_main");
    this.pipelines.add = createPipeline("add_main");
    this.pipelines.embed = createPipeline("embed_q8_main");

    // Pre-allocate intermediate activation buffers for maximum context size
    const createStorageBuffer = (size) => {
      return this.device.createBuffer({
        size: Math.ceil(size / 4) * 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC
      });
    };

    const H = this.cfg.hidden_size;
    const QD = this.cfg.q_dim();
    const KVD = this.cfg.kv_dim();
    const I = this.cfg.intermediate;
    const V = this.cfg.vocab_size;

    this.buffers.tokens = createStorageBuffer(this.max_ctx * 4); // i32
    this.buffers.hidden_states = createStorageBuffer(this.max_ctx * H * 4);
    this.buffers.normed_states = createStorageBuffer(this.max_ctx * H * 4);
    this.buffers.q = createStorageBuffer(this.max_ctx * QD * 4);
    this.buffers.k = createStorageBuffer(this.max_ctx * KVD * 4);
    this.buffers.v = createStorageBuffer(this.max_ctx * KVD * 4);
    this.buffers.attn_out = createStorageBuffer(this.max_ctx * QD * 4);
    
    // mlp intermediates
    this.buffers.gate = createStorageBuffer(this.max_ctx * I * 4);
    this.buffers.up = createStorageBuffer(this.max_ctx * I * 4);
    this.buffers.act = createStorageBuffer(this.max_ctx * I * 4);
    this.buffers.proj_out = createStorageBuffer(this.max_ctx * H * 4);
    
    // final outputs
    this.buffers.logits = createStorageBuffer(V * 4);
    this.buffers.temp_scores = createStorageBuffer(this.cfg.num_heads * this.max_ctx * 4);

    // Pre-allocate KV cache buffers for 30 layers
    this.k_caches = [];
    this.v_caches = [];
    for (let l = 0; l < this.cfg.num_layers; l++) {
      this.k_caches.push(createStorageBuffer(this.max_ctx * KVD * 4));
      this.v_caches.push(createStorageBuffer(this.max_ctx * KVD * 4));
    }

    // Allocate uniform buffers
    const createUniformBuffer = (size) => {
      return this.device.createBuffer({
        size: Math.max(16, Math.ceil(size / 16) * 16),
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
    };

    this.uniforms.embed = createUniformBuffer(16);   // n, H, group, pad
    this.uniforms.final_norm = createUniformBuffer(16);
    this.uniforms.logits = createUniformBuffer(32);
    
    this.uniforms.layers = [];
    for (let l = 0; l < this.cfg.num_layers; l++) {
      this.uniforms.layers.push({
        input_norm: createUniformBuffer(16),
        post_attn_norm: createUniformBuffer(16),
        q_proj: createUniformBuffer(32),
        k_proj: createUniformBuffer(32),
        v_proj: createUniformBuffer(32),
        o_proj: createUniformBuffer(32),
        gate_proj: createUniformBuffer(32),
        up_proj: createUniformBuffer(32),
        down_proj: createUniformBuffer(32),
        rope: createUniformBuffer(32),
        update_kv: createUniformBuffer(16),
        attention: createUniformBuffer(32),
        swiglu: createUniformBuffer(8),
        add_attn: createUniformBuffer(4),
        add_mlp: createUniformBuffer(4),
      });
    }
  }

  async loadWeights(manifestText, blobBytes, quantized, scheme) {
    const manifest = parseManifest(manifestText, quantized);
    
    const createWeightBuffer = (name, q_off, q_bytes, s_off, s_bytes, type) => {
      const qAligned = Math.ceil(q_bytes / 4) * 4;
      const qBuffer = this.device.createBuffer({
        label: name + "_q",
        size: qAligned,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
      });
      this.device.queue.writeBuffer(qBuffer, 0, blobBytes.buffer, blobBytes.byteOffset + q_off, q_bytes);
      
      let sBuffer = null;
      if (type !== 0) {
        const sAligned = Math.ceil(s_bytes / 4) * 4;
        sBuffer = this.device.createBuffer({
          label: name + "_s",
          size: sAligned,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
        });
        this.device.queue.writeBuffer(sBuffer, 0, blobBytes.buffer, blobBytes.byteOffset + s_off, s_bytes);
      }
      return { q: qBuffer, s: sBuffer, type };
    };

    this.weights = {};
    for (const name of Object.keys(manifest)) {
      const t = manifest[name];
      this.weights[name] = createWeightBuffer(
        name,
        t.q_off,
        t.q_bytes,
        t.s_off,
        t.s_bytes,
        t.type
      );
    }
  }

  reset(max_ctx) {
    this.max_ctx = max_ctx;
    this.cache_len = 0;
  }

  // Write a uniform buffer. `floatIdx` lists the value indices that are f32 fields in the
  // WGSL struct; everything else is written as u32. We must NOT guess by Number.isInteger:
  // rope_theta = 100000.0 is integer-valued but is an f32 field, and writing it as the
  // integer 100000 reinterprets to a denormal in the shader (silent garbage).
  writeUniform(buffer, values, floatIdx = []) {
    const u32 = new Uint32Array(buffer.size / 4);
    const f32 = new Float32Array(u32.buffer);
    const floats = new Set(floatIdx);
    for (let i = 0; i < values.length; i++) {
      if (floats.has(i)) f32[i] = values[i];
      else u32[i] = values[i] >>> 0;
    }
    this.device.queue.writeBuffer(buffer, 0, u32);
  }

  // Helper: dispatch a pipeline
  dispatch(commandEncoder, pipeline, bindGroup, x, y = 1, z = 1) {
    const pass = commandEncoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(x, y, z);
    pass.end();
  }

  // Create bind groups for linear/matmul layers
  getMatmulBindGroup(xBuffer, wInfo, yBuffer) {
    const entries = [
      { binding: 1, resource: { buffer: xBuffer } },
      { binding: 2, resource: { buffer: wInfo.q } },
      { binding: 4, resource: { buffer: yBuffer } }
    ];
    if (wInfo.type !== 0) {
      entries.push({ binding: 3, resource: { buffer: wInfo.s } });
    }
    
    // Choose correct layout based on weight QType
    const pipeline = wInfo.type === 2 ? this.pipelines.matmul_q4
                   : wInfo.type === 1 ? this.pipelines.matmul_q8
                   : this.pipelines.matmul_f32;
                   
    return this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries
    });
  }

  async forward(tokens) {
    const n = tokens.length;
    const pos0 = this.cache_len;
    if (pos0 + n > this.max_ctx) throw new Error("Context limit exceeded");

    const H = this.cfg.hidden_size;
    const QD = this.cfg.q_dim();
    const KVD = this.cfg.kv_dim();
    const I = this.cfg.intermediate;
    const V = this.cfg.vocab_size;

    // 1. Upload tokens
    const tokensArray = new Int32Array(tokens);
    this.device.queue.writeBuffer(this.buffers.tokens, 0, tokensArray);

    const commandEncoder = this.device.createCommandEncoder();

    // 2. Embedding lookup (dequantizes the Q8 embed_tokens rows)
    const wEmbedTok = this.weights["model.embed_tokens.weight"];
    this.writeUniform(this.uniforms.embed, [n, H, wEmbedTok.group, 0]);
    const embedBG = this.device.createBindGroup({
      layout: this.pipelines.embed.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.uniforms.embed } },
        { binding: 1, resource: { buffer: this.buffers.tokens } },
        { binding: 2, resource: { buffer: wEmbedTok.q } },
        { binding: 3, resource: { buffer: wEmbedTok.s } },
        { binding: 4, resource: { buffer: this.buffers.hidden_states } },
      ]
    });
    this.dispatch(commandEncoder, this.pipelines.embed, embedBG, Math.ceil((n * H) / 256));

    // 3. Layer Loop
    for (let l = 0; l < this.cfg.num_layers; l++) {
      const u = this.uniforms.layers[l];
      const layerName = `model.layers.${l}`;

      // --- RMSNorm (input) ---
      this.writeUniform(u.input_norm, [n, H, this.cfg.rms_eps, 0], [2]);
      const ln1BG = this.device.createBindGroup({
        layout: this.pipelines.rmsnorm.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u.input_norm } },
          { binding: 1, resource: { buffer: this.buffers.hidden_states } },
          { binding: 2, resource: { buffer: this.weights[`${layerName}.input_layernorm.weight`].q } },
          { binding: 3, resource: { buffer: this.buffers.normed_states } },
        ]
      });
      this.dispatch(commandEncoder, this.pipelines.rmsnorm, ln1BG, Math.ceil(n / 64));

      // --- QKV Projections ---
      // Q
      const wQ = this.weights[`${layerName}.self_attn.q_proj.weight`];
      this.writeUniform(u.q_proj, [n, H, QD, wQ.group, 0]);
      // WebGPU auto layouts are derived, so we construct bind group manually
      const createMMBindGroup = (uniformBuf, xBuf, wInfo, yBuffer) => {
        const pipeline = wInfo.type === 2 ? this.pipelines.matmul_q4
                       : wInfo.type === 1 ? this.pipelines.matmul_q8
                       : this.pipelines.matmul_f32;
        const entries = [
          { binding: 0, resource: { buffer: uniformBuf } },
          { binding: 1, resource: { buffer: xBuf } },
          { binding: 2, resource: { buffer: wInfo.q } },
          { binding: 4, resource: { buffer: yBuffer } }
        ];
        if (wInfo.type !== 0) entries.push({ binding: 3, resource: { buffer: wInfo.s } });
        return this.device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries });
      };

      this.dispatch(commandEncoder, wQ.type === 2 ? this.pipelines.matmul_q4 : wQ.type === 1 ? this.pipelines.matmul_q8 : this.pipelines.matmul_f32,
                    createMMBindGroup(u.q_proj, this.buffers.normed_states, wQ, this.buffers.q),
                    Math.ceil(n / 16), Math.ceil(QD / 16));

      // K
      const wK = this.weights[`${layerName}.self_attn.k_proj.weight`];
      this.writeUniform(u.k_proj, [n, H, KVD, wK.group, 0]);
      this.dispatch(commandEncoder, wK.type === 2 ? this.pipelines.matmul_q4 : wK.type === 1 ? this.pipelines.matmul_q8 : this.pipelines.matmul_f32,
                    createMMBindGroup(u.k_proj, this.buffers.normed_states, wK, this.buffers.k),
                    Math.ceil(n / 16), Math.ceil(KVD / 16));

      // V
      const wV = this.weights[`${layerName}.self_attn.v_proj.weight`];
      this.writeUniform(u.v_proj, [n, H, KVD, wV.group, 0]);
      this.dispatch(commandEncoder, wV.type === 2 ? this.pipelines.matmul_q4 : wV.type === 1 ? this.pipelines.matmul_q8 : this.pipelines.matmul_f32,
                    createMMBindGroup(u.v_proj, this.buffers.normed_states, wV, this.buffers.v),
                    Math.ceil(n / 16), Math.ceil(KVD / 16));

      // --- RoPE ---
      this.writeUniform(u.rope, [n, this.cfg.num_heads, this.cfg.head_dim, pos0, this.cfg.rope_theta], [4]);
      const ropeQBG = this.device.createBindGroup({
        layout: this.pipelines.rope.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u.rope } },
          { binding: 1, resource: { buffer: this.buffers.q } }
        ]
      });
      this.dispatch(commandEncoder, this.pipelines.rope, ropeQBG, Math.ceil((n * this.cfg.num_heads * (this.cfg.head_dim / 2)) / 256));

      this.writeUniform(u.rope, [n, this.cfg.num_kv_heads, this.cfg.head_dim, pos0, this.cfg.rope_theta], [4]);
      const ropeKBG = this.device.createBindGroup({
        layout: this.pipelines.rope.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u.rope } },
          { binding: 1, resource: { buffer: this.buffers.k } }
        ]
      });
      this.dispatch(commandEncoder, this.pipelines.rope, ropeKBG, Math.ceil((n * this.cfg.num_kv_heads * (this.cfg.head_dim / 2)) / 256));

      // --- Update KV Cache ---
      this.writeUniform(u.update_kv, [n, pos0, KVD, 0]);
      const updateBG = this.device.createBindGroup({
        layout: this.pipelines.update_kv.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u.update_kv } },
          { binding: 1, resource: { buffer: this.buffers.k } },
          { binding: 2, resource: { buffer: this.buffers.v } },
          { binding: 3, resource: { buffer: this.k_caches[l] } },
          { binding: 4, resource: { buffer: this.v_caches[l] } },
        ]
      });
      this.dispatch(commandEncoder, this.pipelines.update_kv, updateBG, Math.ceil((n * KVD) / 256));

      // --- GQA Attention Core ---
      const kv_len = pos0 + n;
      this.writeUniform(u.attention, [n, pos0, kv_len, this.cfg.num_heads, this.cfg.head_dim, this.cfg.num_kv_heads, this.max_ctx]);
      const attnBG = this.device.createBindGroup({
        layout: this.pipelines.attention.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u.attention } },
          { binding: 1, resource: { buffer: this.buffers.q } },
          { binding: 2, resource: { buffer: this.k_caches[l] } },
          { binding: 3, resource: { buffer: this.v_caches[l] } },
          { binding: 4, resource: { buffer: this.buffers.attn_out } },
        ]
      });
      this.dispatch(commandEncoder, this.pipelines.attention, attnBG, Math.ceil((n * this.cfg.num_heads) / 64));

      // --- O Projection ---
      const wO = this.weights[`${layerName}.self_attn.o_proj.weight`];
      this.writeUniform(u.o_proj, [n, QD, H, wO.group, 0]);
      this.dispatch(commandEncoder, wO.type === 2 ? this.pipelines.matmul_q4 : wO.type === 1 ? this.pipelines.matmul_q8 : this.pipelines.matmul_f32,
                    createMMBindGroup(u.o_proj, this.buffers.attn_out, wO, this.buffers.proj_out),
                    Math.ceil(n / 16), Math.ceil(H / 16));

      // --- Residual 1 (Attn) ---
      this.writeUniform(u.add_attn, [n * H]);
      const addAttnBG = this.device.createBindGroup({
        layout: this.pipelines.add.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u.add_attn } },
          { binding: 1, resource: { buffer: this.buffers.hidden_states } },
          { binding: 2, resource: { buffer: this.buffers.proj_out } },
        ]
      });
      this.dispatch(commandEncoder, this.pipelines.add, addAttnBG, Math.ceil((n * H) / 256));

      // --- RMSNorm (post_attention) ---
      this.writeUniform(u.post_attn_norm, [n, H, this.cfg.rms_eps, 0], [2]);
      const ln2BG = this.device.createBindGroup({
        layout: this.pipelines.rmsnorm.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u.post_attn_norm } },
          { binding: 1, resource: { buffer: this.buffers.hidden_states } },
          { binding: 2, resource: { buffer: this.weights[`${layerName}.post_attention_layernorm.weight`].q } },
          { binding: 3, resource: { buffer: this.buffers.normed_states } },
        ]
      });
      this.dispatch(commandEncoder, this.pipelines.rmsnorm, ln2BG, Math.ceil(n / 64));

      // --- MLP block ---
      // Gate
      const wG = this.weights[`${layerName}.mlp.gate_proj.weight`];
      this.writeUniform(u.gate_proj, [n, H, I, wG.group, 0]);
      this.dispatch(commandEncoder, wG.type === 2 ? this.pipelines.matmul_q4 : wG.type === 1 ? this.pipelines.matmul_q8 : this.pipelines.matmul_f32,
                    createMMBindGroup(u.gate_proj, this.buffers.normed_states, wG, this.buffers.gate),
                    Math.ceil(n / 16), Math.ceil(I / 16));

      // Up
      const wU = this.weights[`${layerName}.mlp.up_proj.weight`];
      this.writeUniform(u.up_proj, [n, H, I, wU.group, 0]);
      this.dispatch(commandEncoder, wU.type === 2 ? this.pipelines.matmul_q4 : wU.type === 1 ? this.pipelines.matmul_q8 : this.pipelines.matmul_f32,
                    createMMBindGroup(u.up_proj, this.buffers.normed_states, wU, this.buffers.up),
                    Math.ceil(n / 16), Math.ceil(I / 16));

      // SwiGLU Activation
      this.writeUniform(u.swiglu, [n, I]);
      const swiBG = this.device.createBindGroup({
        layout: this.pipelines.swiglu.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u.swiglu } },
          { binding: 1, resource: { buffer: this.buffers.gate } },
          { binding: 2, resource: { buffer: this.buffers.up } },
          { binding: 3, resource: { buffer: this.buffers.act } },
        ]
      });
      this.dispatch(commandEncoder, this.pipelines.swiglu, swiBG, Math.ceil((n * I) / 256));

      // Down
      const wD = this.weights[`${layerName}.mlp.down_proj.weight`];
      this.writeUniform(u.down_proj, [n, I, H, wD.group, 0]);
      this.dispatch(commandEncoder, wD.type === 2 ? this.pipelines.matmul_q4 : wD.type === 1 ? this.pipelines.matmul_q8 : this.pipelines.matmul_f32,
                    createMMBindGroup(u.down_proj, this.buffers.act, wD, this.buffers.proj_out),
                    Math.ceil(n / 16), Math.ceil(H / 16));

      // --- Residual 2 (MLP) ---
      this.writeUniform(u.add_mlp, [n * H]);
      const addMlpBG = this.device.createBindGroup({
        layout: this.pipelines.add.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u.add_mlp } },
          { binding: 1, resource: { buffer: this.buffers.hidden_states } },
          { binding: 2, resource: { buffer: this.buffers.proj_out } },
        ]
      });
      this.dispatch(commandEncoder, this.pipelines.add, addMlpBG, Math.ceil((n * H) / 256));
    }

    this.cache_len += n;

    // 4. Final RMSNorm
    this.writeUniform(this.uniforms.final_norm, [n, H, this.cfg.rms_eps, 0], [2]);
    const finalNormBG = this.device.createBindGroup({
      layout: this.pipelines.rmsnorm.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.uniforms.final_norm } },
        { binding: 1, resource: { buffer: this.buffers.hidden_states } },
        { binding: 2, resource: { buffer: this.weights["model.norm.weight"].q } },
        { binding: 3, resource: { buffer: this.buffers.normed_states } },
      ]
    });
    this.dispatch(commandEncoder, this.pipelines.rmsnorm, finalNormBG, Math.ceil(n / 64));

    // 5. Logits matmul (Single token prediction: only matmul the last row of normed_states)
    const wEmbed = this.weights["model.embed_tokens.weight"];
    // M = 1, x_offset = (n - 1) * H (specifies the last token row only)
    this.writeUniform(this.uniforms.logits, [1, H, V, wEmbed.group, (n - 1) * H, 0, 0, 0]);
    
    // Choose correct matmul for logits (tied embedding)
    const createLogitsBindGroup = (uniformBuf, xBuf, wInfo, yBuffer) => {
      const pipeline = wInfo.type === 2 ? this.pipelines.matmul_q4
                     : wInfo.type === 1 ? this.pipelines.matmul_q8
                     : this.pipelines.matmul_f32;
      const entries = [
        { binding: 0, resource: { buffer: uniformBuf } },
        { binding: 1, resource: { buffer: xBuf } },
        { binding: 2, resource: { buffer: wInfo.q } },
        { binding: 4, resource: { buffer: yBuffer } }
      ];
      if (wInfo.type !== 0) entries.push({ binding: 3, resource: { buffer: wInfo.s } });
      return this.device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries });
    };

    const logitsPipeline = wEmbed.type === 2 ? this.pipelines.matmul_q4 : wEmbed.type === 1 ? this.pipelines.matmul_q8 : this.pipelines.matmul_f32;
    this.dispatch(commandEncoder, logitsPipeline,
                  createLogitsBindGroup(this.uniforms.logits, this.buffers.normed_states, wEmbed, this.buffers.logits),
                  1, Math.ceil(V / 16));

    // 6. Submit queue
    this.device.queue.submit([commandEncoder.finish()]);

    // 7. Read logits back
    const size = V * 4;
    const stagingBuffer = this.device.createBuffer({
      size: size,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST
    });
    const readEncoder = this.device.createCommandEncoder();
    readEncoder.copyBufferToBuffer(this.buffers.logits, 0, stagingBuffer, 0, size);
    this.device.queue.submit([readEncoder.finish()]);
    
    await stagingBuffer.mapAsync(GPUMapMode.READ);
    const copyArrayBuffer = stagingBuffer.getMappedRange();
    const logitsData = new Float32Array(copyArrayBuffer.slice(0));
    stagingBuffer.unmap();
    stagingBuffer.destroy();
    
    return logitsData;
  }
}
