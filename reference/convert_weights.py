#!/usr/bin/env python
"""
convert_weights.py  -- Phase 0

Read SmolLM2-135M (HF safetensors, bf16) and emit a flat fp32 binary that the
C++ engine can load with no dependencies.

Output (in --out dir):
  weights.bin       raw little-endian fp32, all tensors concatenated in manifest order
  weights.manifest  line-based index, trivially parsable in C++:

      <tensor_count>
      <name> <ndim> <dim0> <dim1> ... <offset_in_floats> <num_floats>
      ...

  Offsets/counts are in *floats* (multiply by 4 for bytes). Row-major, exactly
  as PyTorch holds the tensor. nn.Linear weights are [out_features, in_features]
  (y = x @ W.T); we keep that layout and transpose in the kernel.

Run:
  python convert_weights.py --model HuggingFaceTB/SmolLM2-135M --out ./artifacts
"""
import argparse
import os
import numpy as np
import torch
from transformers import AutoModelForCausalLM


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M")
    ap.add_argument("--out", default="./artifacts")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)

    print(f"[convert] loading {args.model} (fp32 on CPU) ...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float32
    )
    model.eval()

    state = model.state_dict()

    # Deterministic, human-readable order: embeddings, then layers in order, then norm.
    names = list(state.keys())

    # lm_head.weight is tied to embed_tokens.weight. If it shows up duplicated,
    # drop it from the dump (C++ reuses embed_tokens for the LM head).
    names = [n for n in names if n != "lm_head.weight"]

    bin_path = os.path.join(args.out, "weights.bin")
    man_path = os.path.join(args.out, "weights.manifest")

    offset_floats = 0
    manifest_lines = []
    total_params = 0

    with open(bin_path, "wb") as f:
        for name in names:
            t = state[name]
            arr = t.detach().cpu().to(torch.float32).contiguous().numpy()
            arr = np.ascontiguousarray(arr, dtype="<f4")  # little-endian fp32
            flat = arr.reshape(-1)
            n = flat.size
            shape = list(arr.shape)
            dims = " ".join(str(d) for d in shape)
            manifest_lines.append(
                f"{name} {len(shape)} {dims} {offset_floats} {n}"
            )
            f.write(flat.tobytes())
            offset_floats += n
            total_params += n
            print(f"  {name:55s} {str(shape):20s} @{offset_floats - n}")

    with open(man_path, "w") as f:
        f.write(f"{len(manifest_lines)}\n")
        for line in manifest_lines:
            f.write(line + "\n")

    size_mb = offset_floats * 4 / (1024 * 1024)
    print(f"[convert] wrote {len(manifest_lines)} tensors, "
          f"{total_params:,} params, {size_mb:.1f} MB fp32 -> {bin_path}")
    print(f"[convert] manifest -> {man_path}")


if __name__ == "__main__":
    main()
