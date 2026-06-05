// config.js -- deployment knobs. Edit weightsUrl/manifestUrl to point at wherever the
// quantized weights are hosted (a CDN, HuggingFace Hub, or a relative path for local dev).
//
// scheme: 1 = INT8 (weights_q8.*), 2 = INT4 (weights_q4.*).
// The defaults point at the repo's reference/artifacts (works when the dev server is
// rooted at the project directory).
export const CONFIG = {
  scheme: 2,
  modelName: "SmolLM2-135M",
  weightsUrl:  "../reference/artifacts/weights_q4.bin",
  manifestUrl: "../reference/artifacts/weights_q4.manifest",
  tokenizerDir: "./tokenizer",
  backend: "wasm",
  backendLabel: "WASM-SIMD",
};
