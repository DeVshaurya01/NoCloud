#!/usr/bin/env bash
# build.sh -- compile the NoCloud engine to WASM + JS glue with Emscripten.
#
# Produces web/engine.js + web/engine.wasm (ES6 module factory `NoCloudModule`).
#   -msimd128   : enable the hand-written wasm_f32x4 kernel paths
#   -O3         : optimize the inner loops
#   growth/max  : the INT4 model blob (~98 MB) + a transient load copy need headroom
#
# Single-threaded build first (correctness); the pthreads/SharedArrayBuffer split is a
# separate flag set (see build-mt.sh) so we never debug threading and numerics at once.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
source "$HOME/emsdk/emsdk_env.sh" >/dev/null 2>&1
mkdir -p "$ROOT/web"

emcc -O3 -msimd128 -std=c++17 \
  "$HERE/wasm_api.cpp" \
  "$ROOT/engine/model.cpp" "$ROOT/engine/qweights.cpp" "$ROOT/engine/sampler.cpp" \
  "$ROOT/engine/kernels/matmul.cpp" "$ROOT/engine/kernels/rmsnorm.cpp" \
  "$ROOT/engine/kernels/rope.cpp" "$ROOT/engine/kernels/attention.cpp" \
  "$ROOT/engine/kernels/swiglu.cpp" "$ROOT/engine/kernels/dequant.cpp" \
  -I"$ROOT/engine" \
  -s MODULARIZE=1 -s EXPORT_ES6=1 -s EXPORT_NAME=NoCloudModule \
  -s ENVIRONMENT=web,worker,node \
  -s ALLOW_MEMORY_GROWTH=1 -s INITIAL_MEMORY=33554432 -s MAXIMUM_MEMORY=1073741824 \
  -s EXPORTED_FUNCTIONS='["_nc_load","_nc_forward","_nc_reset","_nc_vocab","_nc_loaded","_nc_sample","_nc_seed","_malloc","_free"]' \
  -s EXPORTED_RUNTIME_METHODS='["ccall","cwrap","getValue","HEAP32","HEAPU8","HEAPF32"]' \
  -o "$ROOT/web/engine.js"

ls -la "$ROOT/web/engine.js" "$ROOT/web/engine.wasm"
echo "[build] WASM-SIMD engine -> web/engine.js + web/engine.wasm"
