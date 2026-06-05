// simd.h -- WASM 128-bit SIMD helpers (4 fp32 lanes), used by the hand-written
// kernels when compiled with Emscripten -msimd128. On native builds the macro is
// undefined and the kernels fall back to their scalar reference loops.
#pragma once

#ifdef __wasm_simd128__
#include <wasm_simd128.h>

// Horizontal sum of a v128 holding 4 f32 lanes -> scalar.
static inline float nc_hsum_f32x4(v128_t v) {
    return wasm_f32x4_extract_lane(v, 0) + wasm_f32x4_extract_lane(v, 1)
         + wasm_f32x4_extract_lane(v, 2) + wasm_f32x4_extract_lane(v, 3);
}
#endif
