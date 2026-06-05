#!/usr/bin/env python
"""
checker.py -- compare C++ engine debug dumps against the Phase 0 golden dumps.

The C++ engine, when run with --dump <dir>, writes raw little-endian fp32 .bin
files named exactly like the golden ones (embed.bin, l0_ln1.bin, layer5_hidden.bin,
logits.bin, ...). This script diffs each pair and prints max-abs-diff + pass/fail,
in forward order, so the FIRST failing checkpoint pinpoints the broken kernel.

Usage:
  python checker.py --golden artifacts/activations --cpp engine/dump
  python checker.py --golden artifacts/activations --cpp engine/dump --tol 2e-3
"""
import argparse
import glob
import json
import os
import numpy as np


def load_bin(path):
    side = path + ".json"
    arr = np.fromfile(path, dtype="<f4")
    if os.path.exists(side):
        shape = json.load(open(side))["shape"]
        arr = arr.reshape(shape)
    return arr


# checkpoint order: layer-0 sub-steps, then block-by-block residual stream, then head
def ordered_names(golden_dir, ncpp):
    seq = ["embed",
           "l0_ln1", "l0_q", "l0_k", "l0_v",
           "l0_attn_in", "l0_attn_out", "l0_ln2",
           "l0_gate", "l0_up", "l0_down",
           "layer0_hidden"]
    # remaining layer hidden states in order
    L = 1
    while os.path.exists(os.path.join(golden_dir, f"layer{L}_hidden.bin")):
        seq.append(f"layer{L}_hidden")
        L += 1
    seq += ["final_norm", "logits"]
    # keep only those the C++ actually produced
    return [n for n in seq if n in ncpp]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", default="artifacts/activations")
    ap.add_argument("--cpp", default="../engine/dump")
    ap.add_argument("--tol", type=float, default=2e-3)
    args = ap.parse_args()

    cpp_files = {os.path.basename(p)[:-4]
                 for p in glob.glob(os.path.join(args.cpp, "*.bin"))}
    names = ordered_names(args.golden, cpp_files)
    if not names:
        print(f"[checker] no matching .bin files in {args.cpp}")
        return

    print(f"[checker] tol={args.tol:g}  golden={args.golden}  cpp={args.cpp}")
    print(f"{'checkpoint':22s} {'shape':16s} {'max_abs':>11s} {'mean_abs':>11s}  result")
    print("-" * 78)
    first_fail = None
    for n in names:
        gp = os.path.join(args.golden, n + ".bin")
        cp = os.path.join(args.cpp, n + ".bin")
        g = load_bin(gp)
        c = np.fromfile(cp, dtype="<f4")
        if c.size != g.size:
            print(f"{n:22s} SIZE MISMATCH golden={g.size} cpp={c.size}")
            first_fail = first_fail or n
            continue
        c = c.reshape(g.shape)
        d = np.abs(g.astype(np.float64) - c.astype(np.float64))
        mx, mean = float(d.max()), float(d.mean())
        ok = mx < args.tol
        flag = "PASS" if ok else "**FAIL**"
        if not ok and first_fail is None:
            first_fail = n
        print(f"{n:22s} {str(list(g.shape)):16s} {mx:11.3e} {mean:11.3e}  {flag}")

    print("-" * 78)
    if first_fail is None:
        print("[checker] ALL CHECKPOINTS PASS")
    else:
        print(f"[checker] FIRST DIVERGENCE: {first_fail}  <-- debug this kernel")


if __name__ == "__main__":
    main()
