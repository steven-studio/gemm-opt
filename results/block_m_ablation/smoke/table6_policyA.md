# Single MoE FFN layer of two real models (real weights, real routing): CP vs padded cuBLAS vs expert loop

GPU NVIDIA GeForce RTX 2080 SUPER (7.6 GB), torch 2.12.0+cu130 (CUDA 13.0), triton 3.7.0, transformers 5.24.1, safetensors 0.8.0, python 3.13.9, fp32 IEEE (allow_tf32 = False). 2 interleaved rounds x 5 iterations, medians; CUDA events at the stage boundaries. Command: `.venv-moe/bin/python results/block_m_ablation/ablation_block_m_policy.py --out results/block_m_ablation/smoke --models qwen --tokens 128 --rounds 2 --iters 5 --name table6_policyA --graph-tokens 0`. The kernels' shape is not covered by a record (performance only).

Implementations: CP = ours_nosync (0 host syncs), Static-Pad = B_static (0), Dyn-Pad = B_dynamic (1 readback; under a CUDA graph its capacity is the measured routing's, an oracle), Loop (no-sync) = A_nosync (0).

## 1. Models: fields read from the official config.json, files loaded

| model | repo | block | E | top-k | d_model | d_ff | shared (width) | shared gate | norm_topk_prob | config fields |
|---|---|---|---|---|---|---|---|---|---|---|
| qwen | Qwen/Qwen1.5-MoE-A2.7B | model.layers.0.mlp | 60 | 4 | 2048 | 1408 | 1 (5632) | sigmoid(x w) | False | `{"hidden_size": 2048, "num_experts_per_tok": 4, "moe_intermediate_size": 1408, "hidden_act": "silu", "norm_topk_prob": false, "num_experts": 60, "shared_expert_intermediate_size": 5632}` |

| model | file | bytes | sha256 |
|---|---|---|---|
| qwen | config.json | 919 | `d0b1cd8f35beccb75211c06940da3274ea986363792ab0ececb60d4ec03dd8c6` |
| qwen | model-00001-of-00008.safetensors | 3,999,614,664 | `44f12f5b3d4e8eebeb55fa733e9dbbd7e119c9bf1502251638223e0dc2a926f0` |
| qwen | tokenizer.json | 7,028,015 | `f7c9b2dba4a296b1aa76c16a34b8225c0c118978400d4bb66bff0902d702f5b8` |
| (corpus) | Salesforce/wikitext: wikitext-2-raw-v1/test-00000-of-00001.parquet | 732,610 | `5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91` |

Real hidden states: the first N tokens of the WikiText-2 raw test text, through the real embedding and the real blocks before the MoE block (fp32, CPU); x = the block's input (post_attention_layernorm output).

- **qwen**: 128 tokens (tokenizer.json, no BOS (tokenizer_config.json has no add_bos_token)); front end: embedding + layers.0 attention + post_attention_layernorm. Cross-checked with transformers 5.24.1 Qwen2MoeModel (Qwen2MoeSparseMoeBlock): max abs difference of the block input 5.96e-06; its block output is the 'official' column.

## 2. Correctness

CP vs Loop = max abs difference of the two fp32 outputs before timing (required < 1e-3). f64 = the worst implementation against the float64 reference with the same routing; PASS = allclose(rtol 1e-4, atol 1e-4 * max|ref|). official = float64 reference vs the output of the library's own module on the same tokens (wikitext routing, where that module was run).

| model | routing | N | max abs ref | CP vs Loop | check | eager max abs err vs f64 | eager rel err | graph max abs err | top-k flips | f64 vs official | guard flag | f64 verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen | wikitext | 128 | 2.184e+00 | 1.43e-06 | PASS | 9.20e-07 | 8.32e-07 | - | 0 | 7.52e-07 | clear | PASS |
| qwen | zipf | 128 | 7.026e+00 | 9.83e-07 | PASS | 4.66e-06 | 8.07e-07 | - | 0 | - | clear | PASS |
| qwen | uniform | 128 | 6.522e+00 | 4.77e-07 | PASS | 4.51e-06 | 7.58e-07 | - | 0 | - | clear | PASS |

CP vs Loop check: **3/3 PASS** (max abs diff < 0.001).

## 3. End-to-end latency, eager (ms, CUDA-event total of the eight stages)

Speedup = baseline / CP.

| model | routing | N | max M_p | empty | CP | Static-Pad | Dyn-Pad | Loop (no-sync) | vs Static-Pad | vs Dyn-Pad | vs Loop |
|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen | wikitext | 128 | 19 | 0 | 9.162 | 15.395 | 7.126 | 17.022 | 1.68x | 0.78x | 1.86x |
| qwen | zipf | 128 | 119 | 29 | 7.317 | 14.988 | 14.931 | 16.951 | 2.05x | 2.04x | 2.32x |
| qwen | uniform | 128 | 15 | 0 | 8.661 | 15.008 | 16.530 | 16.960 | 1.73x | 1.91x | 1.96x |

## 4. Stage breakdown, eager (ms, medians)

S2 includes the guard for CP. S3-S5 = gate_proj + up_proj + SwiGLU act + down_proj. S7 = shared expert (+ sigmoid gate for qwen), the same code in every implementation.

| model | routing | N | impl | S1 router | S2 dispatch+guard | S3a gate | S3b up | S4 act | S5 down | S3-S5 | S6 combine | S7 shared | total |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen | wikitext | 128 | CP | 0.391 | 2.143 | 1.979 | 1.798 | 0.035 | 1.845 | 5.657 | 0.013 | 0.943 | 9.162 |
| qwen | wikitext | 128 | Static-Pad | 0.400 | 0.824 | 4.285 | 4.213 | 0.504 | 4.135 | 13.137 | 0.072 | 0.941 | 15.395 |
| qwen | wikitext | 128 | Dyn-Pad | 0.367 | 0.884 | 1.629 | 1.551 | 0.075 | 1.552 | 4.807 | 0.072 | 0.942 | 7.126 |
| qwen | wikitext | 128 | Loop (no-sync) | 0.436 | 0.166 | 4.946 | 4.867 | 0.473 | 4.918 | 15.204 | 0.282 | 0.938 | 17.022 |
| qwen | zipf | 128 | CP | 0.379 | 2.122 | 1.451 | 1.300 | 0.037 | 1.094 | 3.881 | 0.012 | 0.923 | 7.317 |
| qwen | zipf | 128 | Static-Pad | 0.361 | 0.813 | 4.184 | 4.111 | 0.504 | 4.031 | 12.830 | 0.072 | 0.921 | 14.988 |
| qwen | zipf | 128 | Dyn-Pad | 0.369 | 0.870 | 4.151 | 4.073 | 0.469 | 4.000 | 12.693 | 0.072 | 0.920 | 14.931 |
| qwen | zipf | 128 | Loop (no-sync) | 0.363 | 0.159 | 4.960 | 4.869 | 0.473 | 4.904 | 15.206 | 0.282 | 0.938 | 16.951 |
| qwen | uniform | 128 | CP | 0.378 | 2.085 | 1.815 | 1.651 | 0.036 | 1.748 | 5.251 | 0.013 | 0.922 | 8.661 |
| qwen | uniform | 128 | Static-Pad | 0.376 | 0.819 | 4.193 | 4.109 | 0.505 | 4.033 | 12.840 | 0.073 | 0.922 | 15.008 |
| qwen | uniform | 128 | Dyn-Pad | 0.362 | 0.884 | 4.625 | 4.552 | 0.058 | 5.092 | 14.328 | 0.072 | 0.919 | 16.530 |
| qwen | uniform | 128 | Loop (no-sync) | 0.386 | 0.159 | 4.959 | 4.872 | 0.473 | 4.913 | 15.217 | 0.282 | 0.939 | 16.960 |

## 5. Shared expert (+ gate) latency

in-layer = stage S7 of CP; isolated = the shared expert alone between two CUDA events; guard = CP's deferred guard alone.

| model | routing | N | S7 in-layer (ms) | isolated (ms) | share of CP total | CP guard (us) |
|---|---|---|---|---|---|---|
| qwen | wikitext | 128 | 0.943 | 0.976 | 10.3% | 347.2 |
| qwen | zipf | 128 | 0.923 | 0.970 | 12.6% | 363.9 |
| qwen | uniform | 128 | 0.922 | 0.973 | 10.6% | 381.0 |

## 6. CUDA-graph replay (ms, CUDA events around replay)

| model | routing | N | CP | Static-Pad | Dyn-Pad (oracle capacity) | Loop (no-sync) | vs Static-Pad | vs Dyn-Pad | vs Loop | CP eager / graph |
|---|---|---|---|---|---|---|---|---|---|---|
