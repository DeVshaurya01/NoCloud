# SmolLM2-135M — exact architecture (transcribed from config.json)

Source: https://huggingface.co/HuggingFaceTB/SmolLM2-135M
Architecture: `LlamaForCausalLM` (Llama family: RMSNorm, RoPE, SwiGLU, GQA, tied embeddings)

| Param | Value | Notes |
|---|---|---|
| hidden_size (d_model) | 576 | |
| num_hidden_layers | 30 | |
| num_attention_heads | 9 | query heads |
| num_key_value_heads | 3 | GQA — each KV head serves 9/3 = **3** query heads |
| head_dim | 64 | = hidden_size / num_attention_heads = 576/9 |
| intermediate_size | 1536 | SwiGLU inner dim |
| vocab_size | 49152 | |
| max_position_embeddings | 8192 | |
| rope_theta | 100000.0 | |
| rope_interleaved | false | NeoX/HF-style: split halves, NOT interleaved pairs |
| rms_norm_eps | 1e-5 | |
| hidden_act | silu | SwiGLU gate uses SiLU |
| tie_word_embeddings | **true** | LM head reuses embedding matrix (transposed) |
| attention_bias | false | no bias on q/k/v/o projections |
| bos_token_id | 0 | |
| eos_token_id | 0 | |
| torch_dtype | bfloat16 | we convert to fp32 for the reference engine |

## Derived dimensions (per layer)
- q_proj: [576 -> 9*64 = 576]
- k_proj: [576 -> 3*64 = 192]
- v_proj: [576 -> 3*64 = 192]
- o_proj: [576 -> 576]
- gate_proj: [576 -> 1536]
- up_proj:   [576 -> 1536]
- down_proj: [1536 -> 576]
- input_layernorm (RMSNorm): [576]
- post_attention_layernorm (RMSNorm): [576]

## Top level
- model.embed_tokens.weight: [49152, 576]
- model.norm.weight (final RMSNorm): [576]
- lm_head: tied -> reuse embed_tokens.weight

## Attention scale
- 1 / sqrt(head_dim) = 1 / sqrt(64) = 0.125

## RoPE (non-interleaved / HF default)
For head_dim d=64, half = 32.
inv_freq[i] = rope_theta ** (-2i / d)  for i in [0, 32)
At position p: angles = p * inv_freq  (length 32)
cos/sin each broadcast to length 64 by concatenation [c, c] / [s, s].
rotate_half(x) = concat(-x[32:], x[:32])
x_rope = x * cos + rotate_half(x) * sin

## Weight layout note (PyTorch nn.Linear)
weight has shape [out_features, in_features]; y = x @ W.T.
We store weights row-major exactly as PyTorch holds them: [out, in].
