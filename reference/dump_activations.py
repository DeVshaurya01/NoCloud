#!/usr/bin/env python
"""
dump_activations.py  -- Phase 0 golden reference (granular)

Run SmolLM2-135M on ONE fixed prompt and dump every intermediate the C++ engine
must reproduce, including LAYER-0 SUB-STEPS so any kernel bug is localized to one
operation instead of "somewhere in the block".

Dumps (in --out/activations/), raw little-endian fp32 .bin + a .json sidecar
with shape:

  Top-level residual stream (validates whole blocks):
    tokens.json                 input ids + decoded pieces
    embed.bin                   [T,576]   token embeddings  (== hidden_states[0])
    layer{L}_hidden.bin         [T,576]   residual stream AFTER block L (L=0..29)
    final_norm.bin              [T,576]   after model.norm
    logits.bin                  [T,49152] final logits
    greedy.json                 argmax + greedy rollout for the parity gate

  Layer-0 sub-steps (validates individual kernels), captured via forward hooks:
    l0_ln1.bin        [T,576]    input_layernorm output (RMSNorm)
    l0_q.bin          [T,576]    q_proj output (pre-RoPE)   (9*64)
    l0_k.bin          [T,192]    k_proj output (pre-RoPE)   (3*64)
    l0_v.bin          [T,192]    v_proj output              (3*64)
    l0_attn_in.bin    [T,576]    o_proj INPUT  = concat attention heads (post-RoPE,
                                 GQA, softmax, *V) -- validates the whole attn core
    l0_attn_out.bin   [T,576]    o_proj OUTPUT
    l0_ln2.bin        [T,576]    post_attention_layernorm output
    l0_gate.bin       [T,1536]   gate_proj output
    l0_up.bin         [T,1536]   up_proj output
    l0_down.bin       [T,576]    down_proj output (== mlp block output, pre-residual)

  Independent numpy cross-check (NOT from HF -- recomputed from captured q/k/v with
  the exact formulas the C++ engine uses; if these match HF's l0_attn_in within
  ~1e-4, the RoPE/GQA/softmax math is proven correct before any C++ is written):
    l0_q_rope_np.bin  [T,9,64]
    l0_k_rope_np.bin  [T,3,64]
    l0_attn_in_np.bin [T,576]
    rope_check.json   max-abs-diff(numpy attn core vs HF l0_attn_in)

Run:
  python dump_activations.py --out ./artifacts --prompt "The capital of France is"
"""
import argparse
import json
import os
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# SmolLM2-135M config (see reference/model_config.md)
HID = 576
NL = 30
NH = 9
NKV = 3
HD = 64
ROPE_THETA = 100000.0
EPS = 1e-5


def save_bin(path, arr):
    arr = np.ascontiguousarray(np.asarray(arr, dtype="<f4"))
    arr.tofile(path)
    with open(path + ".json", "w") as f:
        json.dump({"shape": list(arr.shape), "dtype": "float32"}, f)
    return list(arr.shape)


def t2np(t):
    return t.detach().cpu().to(torch.float32).contiguous().numpy()


# ---- numpy reference of the attention core (the formulas C++ will use) ----
def rope_cos_sin(T):
    half = HD // 2
    inv_freq = ROPE_THETA ** (-(np.arange(0, half, dtype=np.float64) / half))  # [32]
    pos = np.arange(T, dtype=np.float64)[:, None]                              # [T,1]
    freqs = pos * inv_freq[None, :]                                            # [T,32]
    emb = np.concatenate([freqs, freqs], axis=-1)                             # [T,64]
    return np.cos(emb), np.sin(emb)                                            # [T,64] each


def apply_rope(x, cos, sin):
    # x: [T, nheads, 64]; cos/sin: [T,64]
    half = HD // 2
    x1, x2 = x[..., :half], x[..., half:]
    rot = np.concatenate([-x2, x1], axis=-1)                                   # rotate_half
    return x * cos[:, None, :] + rot * sin[:, None, :]


def numpy_attention_core(q, k, v):
    # q:[T,576] k:[T,192] v:[T,192] (pre-rope projections, as captured)
    T = q.shape[0]
    q = q.reshape(T, NH, HD)
    k = k.reshape(T, NKV, HD)
    v = v.reshape(T, NKV, HD)
    cos, sin = rope_cos_sin(T)
    qr = apply_rope(q, cos, sin)                                              # [T,9,64]
    kr = apply_rope(k, cos, sin)                                              # [T,3,64]
    scale = 1.0 / np.sqrt(HD)
    n_rep = NH // NKV
    out = np.zeros((T, NH, HD), dtype=np.float64)
    mask = np.triu(np.ones((T, T), dtype=bool), k=1)                          # True above diag
    for h in range(NH):
        kv = h // n_rep
        scores = (qr[:, h, :] @ kr[:, kv, :].T) * scale                      # [T,T]
        scores = np.where(mask, -np.inf, scores)
        scores = scores - scores.max(axis=-1, keepdims=True)
        e = np.exp(scores)
        p = e / e.sum(axis=-1, keepdims=True)
        out[:, h, :] = p @ v[:, kv, :]
    attn_in = out.reshape(T, NH * HD)                                         # concat heads
    return qr, kr, attn_in


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M")
    ap.add_argument("--out", default="./artifacts")
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--rollout", type=int, default=20)
    args = ap.parse_args()

    act_dir = os.path.join(args.out, "activations")
    os.makedirs(act_dir, exist_ok=True)
    P = lambda n: os.path.join(act_dir, n)

    torch.manual_seed(0)
    print(f"[dump] loading {args.model} ...")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32)
    model.eval()

    enc = tok(args.prompt, return_tensors="pt")
    input_ids = enc["input_ids"]
    attn_mask = torch.ones_like(input_ids)
    ids = input_ids[0].tolist()
    pieces = [tok.decode([i]) for i in ids]
    print(f"[dump] prompt={args.prompt!r}  tokens={ids}")

    with open(P("tokens.json"), "w") as f:
        json.dump({"prompt": args.prompt, "input_ids": ids, "pieces": pieces,
                   "bos": tok.bos_token_id, "eos": tok.eos_token_id}, f, indent=2)

    # ---- register hooks on layer-0 submodules ----
    cap = {}
    l0 = model.model.layers[0]
    llast = model.model.layers[NL - 1]

    def out_hook(name):
        def h(mod, inp, out):
            o = out[0] if isinstance(out, tuple) else out
            cap[name] = t2np(o)[0]   # drop batch
        return h

    def in_hook(name):
        def h(mod, inp, out):
            cap[name] = t2np(inp[0])[0]
        return h

    handles = [
        l0.input_layernorm.register_forward_hook(out_hook("l0_ln1")),
        l0.self_attn.q_proj.register_forward_hook(out_hook("l0_q")),
        l0.self_attn.k_proj.register_forward_hook(out_hook("l0_k")),
        l0.self_attn.v_proj.register_forward_hook(out_hook("l0_v")),
        l0.self_attn.o_proj.register_forward_hook(in_hook("l0_attn_in")),
        l0.self_attn.o_proj.register_forward_hook(out_hook("l0_attn_out")),
        l0.post_attention_layernorm.register_forward_hook(out_hook("l0_ln2")),
        l0.mlp.gate_proj.register_forward_hook(out_hook("l0_gate")),
        l0.mlp.up_proj.register_forward_hook(out_hook("l0_up")),
        l0.mlp.down_proj.register_forward_hook(out_hook("l0_down")),
        llast.register_forward_hook(out_hook("layer_last")),
    ]

    with torch.no_grad():
        out = model(input_ids, attention_mask=attn_mask,
                    output_hidden_states=True, use_cache=False)
    for h in handles:
        h.remove()

    hs = out.hidden_states          # len NL+1
    logits = out.logits[0]

    # top-level residual stream
    save_bin(P("embed.bin"), t2np(hs[0])[0])
    for L in range(NL - 1):
        save_bin(P(f"layer{L}_hidden.bin"), t2np(hs[L + 1])[0])
    save_bin(P(f"layer{NL - 1}_hidden.bin"), cap["layer_last"])
    save_bin(P("final_norm.bin"), t2np(hs[-1])[0])
    save_bin(P("logits.bin"), t2np(logits))

    # layer-0 sub-steps
    for name in ["l0_ln1", "l0_q", "l0_k", "l0_v", "l0_attn_in", "l0_attn_out",
                 "l0_ln2", "l0_gate", "l0_up", "l0_down"]:
        save_bin(P(name + ".bin"), cap[name])

    # independent numpy attention cross-check
    qr, kr, attn_in_np = numpy_attention_core(cap["l0_q"], cap["l0_k"], cap["l0_v"])
    save_bin(P("l0_q_rope_np.bin"), qr)
    save_bin(P("l0_k_rope_np.bin"), kr)
    save_bin(P("l0_attn_in_np.bin"), attn_in_np)
    diff = float(np.max(np.abs(attn_in_np - cap["l0_attn_in"])))
    with open(P("rope_check.json"), "w") as f:
        json.dump({"numpy_attn_core_vs_hf_max_abs_diff": diff}, f, indent=2)
    print(f"[dump] numpy attention-core vs HF max-abs-diff = {diff:.3e} "
          f"({'OK' if diff < 1e-3 else 'MISMATCH!'})")

    # greedy reference
    next_per_pos = logits.argmax(dim=-1).tolist()
    with torch.no_grad():
        gen = model.generate(input_ids, attention_mask=attn_mask,
                             max_new_tokens=args.rollout, do_sample=False,
                             num_beams=1, pad_token_id=tok.eos_token_id)
    gen_ids = gen[0].tolist()
    rollout_new = gen_ids[len(ids):]
    with open(P("greedy.json"), "w") as f:
        json.dump({"argmax_next_per_position": next_per_pos,
                   "first_next_token": next_per_pos[-1],
                   "first_next_piece": tok.decode([next_per_pos[-1]]),
                   "rollout_new_ids": rollout_new,
                   "rollout_text": tok.decode(rollout_new),
                   "full_text": tok.decode(gen_ids)}, f, indent=2)

    print(f"[dump] next token after prompt -> {next_per_pos[-1]} "
          f"{tok.decode([next_per_pos[-1]])!r}")
    print(f"[dump] greedy rollout: {tok.decode(rollout_new)!r}")
    print(f"[dump] wrote dumps -> {act_dir}")


if __name__ == "__main__":
    main()
