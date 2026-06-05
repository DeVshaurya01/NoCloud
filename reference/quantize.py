#!/usr/bin/env python
"""
quantize.py  -- Phase 2

Weight-only, group-wise *symmetric* quantization of the fp32 weight blob produced
by convert_weights.py.  Activations stay fp32 (this is W8A16 / W4A16 -- the standard
for an in-browser engine and far simpler than quantizing activations).

Scheme
------
Every 2-D weight (the nn.Linear matrices + tied embed_tokens) is quantized along its
*last* axis (the in_features / K axis -- the one the matmul dot-product walks) in
contiguous groups of `--group` elements.  Each group gets one fp32 scale:

    scale_g = max(|w in group|) / QMAX
    q       = clamp(round(w / scale_g), -QMAX, QMAX)

    INT8: QMAX = 127, stored 1 byte/elem (int8)
    INT4: QMAX = 7,   stored 0.5 byte/elem (two signed nibbles packed per byte)

1-D tensors (RMSNorm weights) are tiny and sensitivity-critical -> kept fp32.

Output  (in --out dir, one self-contained blob + manifest per dtype):
  weights_q8.bin / weights_q8.manifest
  weights_q4.bin / weights_q4.manifest

Manifest format (all offsets are BYTES into the blob):
  <tensor_count> <group_size>
  <name> <dtype> <ndim> <d0..dn> <q_off> <q_bytes> <s_off> <s_bytes>
    dtype: 0 = f32 (raw, s_* = 0), 1 = q8, 2 = q4

Run:
  python quantize.py --in ./artifacts --out ./artifacts --group 64
"""
import argparse
import os
import numpy as np


def read_fp32_blob(in_dir):
    """Load weights.bin + weights.manifest -> dict name -> (np.ndarray, shape)."""
    man_path = os.path.join(in_dir, "weights.manifest")
    bin_path = os.path.join(in_dir, "weights.bin")
    blob = np.fromfile(bin_path, dtype="<f4")
    tensors = {}
    order = []
    with open(man_path) as f:
        count = int(f.readline().split()[0])
        for _ in range(count):
            parts = f.readline().split()
            name = parts[0]
            ndim = int(parts[1])
            dims = [int(x) for x in parts[2:2 + ndim]]
            offset = int(parts[2 + ndim])
            n = int(parts[3 + ndim])
            arr = blob[offset:offset + n].reshape(dims)
            tensors[name] = arr
            order.append(name)
    return tensors, order


def quantize_group(arr2d, group, qmax):
    """Symmetric group-wise quant of a [N, K] array along K.
    Returns (q int8 array [N,K], scales fp32 [N, K//group])."""
    N, K = arr2d.shape
    assert K % group == 0, f"K={K} not divisible by group={group}"
    g = K // group
    w = arr2d.reshape(N, g, group)
    maxabs = np.max(np.abs(w), axis=2)                 # [N, g]
    scales = (maxabs / qmax).astype("<f4")
    safe = np.where(scales == 0.0, 1.0, scales)        # avoid /0 on all-zero groups
    q = np.round(w / safe[:, :, None])
    q = np.clip(q, -qmax, qmax).astype(np.int32)
    return q.reshape(N, K), scales.reshape(N, g)


def pack_int4(q2d):
    """Pack a [N,K] int array (values in [-7,7]) into uint8 nibbles, two per byte,
    row-major.  Low nibble = even index, high nibble = odd index."""
    flat = q2d.reshape(-1).astype(np.int8)
    assert flat.size % 2 == 0
    lo = (flat[0::2] & 0x0F).astype(np.uint8)
    hi = (flat[1::2] & 0x0F).astype(np.uint8)
    return (lo | (hi << 4)).astype(np.uint8)


def pad4(f, blob_len):
    """Pad blob to a 4-byte boundary so fp32 scale regions stay aligned."""
    pad = (-blob_len) % 4
    if pad:
        f.write(b"\x00" * pad)
    return blob_len + pad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_dir", default="./artifacts")
    ap.add_argument("--out", dest="out_dir", default="./artifacts")
    ap.add_argument("--group", type=int, default=64)
    args = ap.parse_args()

    tensors, order = read_fp32_blob(args.in_dir)
    print(f"[quantize] loaded {len(order)} tensors, group={args.group}")

    # Mixed precision for the INT4 build: the tied embed_tokens matrix feeds both the
    # embedding lookup and (transposed) the LM head over a 49k vocab, so 4-bit error
    # there dominates the logits. Keep it at INT8 -- a small size cost, large quality win.
    HP_INT8 = ("embed_tokens",)

    def pick(name, default_qmax, default_code):
        if default_code == 2 and any(s in name for s in HP_INT8):
            return 127, 1  # INT8 island inside the INT4 build
        return default_qmax, default_code

    for tag, def_qmax, def_code in (("q8", 127, 1), ("q4", 7, 2)):
        bin_path = os.path.join(args.out_dir, f"weights_{tag}.bin")
        man_path = os.path.join(args.out_dir, f"weights_{tag}.manifest")
        manifest = []
        off = 0
        orig_bytes = 0
        new_bytes = 0
        with open(bin_path, "wb") as f:
            for name in order:
                arr = tensors[name]
                orig_bytes += arr.size * 4
                if arr.ndim != 2:
                    # keep fp32 (norms, and any 1-D tensor)
                    off = pad4(f, off)
                    q_off = off
                    raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
                    f.write(raw)
                    off += len(raw)
                    new_bytes += len(raw)
                    dims = " ".join(str(d) for d in arr.shape)
                    manifest.append(
                        f"{name} 0 {arr.ndim} {dims} {q_off} {len(raw)} 0 0")
                    continue

                qmax, code = pick(name, def_qmax, def_code)
                q, scales = quantize_group(arr, args.group, qmax)
                if code == 1:
                    qbytes = q.astype(np.int8).tobytes()
                else:
                    qbytes = pack_int4(q).tobytes()
                q_off = off
                f.write(qbytes)
                off += len(qbytes)
                off = pad4(f, off)
                s_off = off
                sbytes = np.ascontiguousarray(scales, dtype="<f4").tobytes()
                f.write(sbytes)
                off += len(sbytes)
                new_bytes += len(qbytes) + len(sbytes)
                dims = " ".join(str(d) for d in arr.shape)
                manifest.append(
                    f"{name} {code} {arr.ndim} {dims} "
                    f"{q_off} {len(qbytes)} {s_off} {len(sbytes)}")

        with open(man_path, "w") as f:
            f.write(f"{len(manifest)} {args.group}\n")
            for line in manifest:
                f.write(line + "\n")

        print(f"[quantize] {tag}: {len(manifest)} tensors  "
              f"{orig_bytes/1e6:.1f} MB fp32 -> {new_bytes/1e6:.1f} MB  "
              f"({orig_bytes/new_bytes:.2f}x smaller) -> {bin_path}")


if __name__ == "__main__":
    main()
