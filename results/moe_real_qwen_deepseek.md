# Single MoE FFN layer of two real models (real weights, real routing): CP vs padded cuBLAS vs expert loop

GPU NVIDIA GeForce RTX 2080 SUPER (7.6 GB), torch 2.12.0+cu130 (CUDA 13.0), triton 3.7.0, transformers 5.24.1, safetensors 0.8.0, python 3.13.9, fp32 IEEE (allow_tf32 = False). 6 interleaved rounds x 10 iterations, medians; CUDA events at the stage boundaries. Command: `.venv-moe/bin/python tools/grouped-gemm-triton/bench/bench_moe_real.py --tokens 1,8,32,128,512 --graph-tokens 1,8,32 --rounds 6 --iters 10 --warmup 3`. The kernels' shape is not covered by a record (performance only).

Implementations: CP = ours_nosync (0 host syncs), Static-Pad = B_static (0), Dyn-Pad = B_dynamic (1 readback; under a CUDA graph its capacity is the measured routing's, an oracle), Loop (no-sync) = A_nosync (0).

## 1. Models: fields read from the official config.json, files loaded

| model | repo | block | E | top-k | d_model | d_ff | shared (width) | shared gate | norm_topk_prob | config fields |
|---|---|---|---|---|---|---|---|---|---|---|
| qwen | Qwen/Qwen1.5-MoE-A2.7B | model.layers.0.mlp | 60 | 4 | 2048 | 1408 | 1 (5632) | sigmoid(x w) | False | `{"hidden_size": 2048, "num_experts_per_tok": 4, "moe_intermediate_size": 1408, "hidden_act": "silu", "norm_topk_prob": false, "num_experts": 60, "shared_expert_intermediate_size": 5632}` |
| deepseek | deepseek-ai/deepseek-moe-16b-base | model.layers.1.mlp | 64 | 6 | 2048 | 1408 | 2 (2816) | none | False | `{"hidden_size": 2048, "num_experts_per_tok": 6, "moe_intermediate_size": 1408, "hidden_act": "silu", "norm_topk_prob": false, "n_routed_experts": 64, "n_shared_experts": 2, "scoring_func": "softmax"}` |

| model | file | bytes | sha256 |
|---|---|---|---|
| qwen | config.json | 919 | `d0b1cd8f35beccb75211c06940da3274ea986363792ab0ececb60d4ec03dd8c6` |
| qwen | model-00001-of-00008.safetensors | 3,999,614,664 | `44f12f5b3d4e8eebeb55fa733e9dbbd7e119c9bf1502251638223e0dc2a926f0` |
| qwen | tokenizer.json | 7,028,015 | `f7c9b2dba4a296b1aa76c16a34b8225c0c118978400d4bb66bff0902d702f5b8` |
| deepseek | config.json | 1,074 | `96acbeee8968ee87c96a6faf36b1a9f754aaa6f7a1c000d0d2f7b8078f1913b3` |
| deepseek | model-00001-of-00007.safetensors | 4,996,067,952 | `90b014e0c17f625e69057e97a7e7854e157f5213ba6e422f1bbbb4acf73b6ef1` |
| deepseek | tokenizer.json | 4,609,778 | `a08b02921f08548065a7b2ec13b2ffeed873231add60f9c3c7b08b04f2cc212a` |
| deepseek | modeling_deepseek.py | 72,728 | `c21ae68b8466d020cdfaa3a27acbd51acfe6664d8fc1d112902540b964816158` |
| (corpus) | Salesforce/wikitext: wikitext-2-raw-v1/test-00000-of-00001.parquet | 732,610 | `5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91` |

Real hidden states: the first N tokens of the WikiText-2 raw test text, through the real embedding and the real blocks before the MoE block (fp32, CPU); x = the block's input (post_attention_layernorm output).

- **qwen**: 512 tokens (tokenizer.json, no BOS (tokenizer_config.json has no add_bos_token)); front end: embedding + layers.0 attention + post_attention_layernorm. Cross-checked with transformers 5.24.1 Qwen2MoeModel (Qwen2MoeSparseMoeBlock): max abs difference of the block input 5.25e-06; its block output is the 'official' column.
- **deepseek**: 512 tokens (tokenizer.json, BOS 100000 prepended (tokenizer_config.json add_bos_token = true, = config.json bos_token_id)); front end: embedding + layers.0 (attention + dense MLP) + layers.1 attention + post_attention_layernorm. Cross-checked with the repository's unmodified modeling_deepseek.py (remote code) under transformers 4.36.2 (DeepseekMoE, DeepseekSdpaAttention): max abs difference of the block input 7.00e-07; its block output is the 'official' column.

## 2. Correctness

CP vs Loop = max abs difference of the two fp32 outputs before timing (required < 1e-3). f64 = the worst implementation against the float64 reference with the same routing; PASS = allclose(rtol 1e-4, atol 1e-4 * max|ref|). official = float64 reference vs the output of the library's own module on the same tokens (wikitext routing, where that module was run).

| model | routing | N | max abs ref | CP vs Loop | check | eager max abs err vs f64 | eager rel err | graph max abs err | top-k flips | f64 vs official | guard flag | f64 verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen | wikitext | 1 | 2.184e+00 | 1.43e-06 | PASS | 9.21e-07 | 4.96e-07 | 9.21e-07 | 0 | 2.06e-07 | clear | PASS |
| qwen | wikitext | 8 | 2.184e+00 | 1.67e-06 | PASS | 1.16e-06 | 7.51e-07 | 1.16e-06 | 0 | 8.28e-07 | clear | PASS |
| qwen | wikitext | 32 | 2.184e+00 | 1.67e-06 | PASS | 1.16e-06 | 7.99e-07 | 1.16e-06 | 0 | 8.28e-07 | clear | PASS |
| qwen | wikitext | 128 | 2.184e+00 | 1.91e-06 | PASS | 1.40e-06 | 8.28e-07 | - | 0 | 1.16e-06 | clear | PASS |
| qwen | wikitext | 512 | 2.184e+00 | 9.54e-07 | PASS | 1.40e-06 | 8.72e-07 | - | 0 | 1.16e-06 | clear | PASS |
| qwen | zipf | 1 | 1.491e+00 | 2.68e-07 | PASS | 4.10e-07 | 8.65e-07 | 4.10e-07 | 0 | - | clear | PASS |
| qwen | zipf | 8 | 5.400e+00 | 1.10e-06 | PASS | 2.39e-06 | 5.87e-07 | 2.39e-06 | 0 | - | clear | PASS |
| qwen | zipf | 32 | 4.993e+00 | 7.45e-07 | PASS | 1.47e-06 | 6.32e-07 | 1.47e-06 | 0 | - | clear | PASS |
| qwen | zipf | 128 | 7.026e+00 | 9.83e-07 | PASS | 4.66e-06 | 8.07e-07 | - | 0 | - | clear | PASS |
| qwen | zipf | 512 | 7.238e+00 | 9.54e-07 | PASS | 5.63e-06 | 8.61e-07 | - | 0 | - | clear | PASS |
| qwen | uniform | 1 | 1.450e+00 | 2.09e-07 | PASS | 3.91e-07 | 8.49e-07 | 3.91e-07 | 0 | - | clear | PASS |
| qwen | uniform | 8 | 5.083e+00 | 4.77e-07 | PASS | 2.48e-06 | 4.88e-07 | 2.48e-06 | 0 | - | clear | PASS |
| qwen | uniform | 32 | 4.937e+00 | 9.54e-07 | PASS | 1.30e-06 | 5.54e-07 | 1.30e-06 | 0 | - | clear | PASS |
| qwen | uniform | 128 | 6.522e+00 | 4.77e-07 | PASS | 4.51e-06 | 7.58e-07 | - | 0 | - | clear | PASS |
| qwen | uniform | 512 | 7.128e+00 | 9.54e-07 | PASS | 5.74e-06 | 8.18e-07 | - | 0 | - | clear | PASS |
| deepseek | wikitext | 1 | 4.547e+02 | 2.44e-04 | PASS | 2.46e-04 | 5.00e-07 | 2.46e-04 | 0 | 1.55e-04 | clear | PASS |
| deepseek | wikitext | 8 | 4.547e+02 | 2.14e-04 | PASS | 1.80e-04 | 3.83e-07 | 1.80e-04 | 0 | 1.55e-04 | clear | PASS |
| deepseek | wikitext | 32 | 4.547e+02 | 2.14e-04 | PASS | 1.80e-04 | 3.84e-07 | 1.80e-04 | 0 | 1.55e-04 | clear | PASS |
| deepseek | wikitext | 128 | 4.547e+02 | 2.14e-04 | PASS | 2.10e-04 | 4.31e-07 | - | 0 | 1.55e-04 | clear | PASS |
| deepseek | wikitext | 512 | 4.547e+02 | 2.44e-04 | PASS | 1.80e-04 | 3.91e-07 | - | 0 | 1.55e-04 | clear | PASS |
| deepseek | zipf | 1 | 4.794e+00 | 2.62e-06 | PASS | 2.58e-06 | 1.18e-06 | 2.58e-06 | 0 | - | clear | PASS |
| deepseek | zipf | 8 | 7.640e+00 | 4.29e-06 | PASS | 4.61e-06 | 1.19e-06 | 4.61e-06 | 0 | - | clear | PASS |
| deepseek | zipf | 32 | 2.147e+01 | 1.05e-05 | PASS | 1.06e-05 | 1.13e-06 | 1.06e-05 | 0 | - | clear | PASS |
| deepseek | zipf | 128 | 2.113e+01 | 8.58e-06 | PASS | 1.07e-05 | 1.19e-06 | - | 0 | - | clear | PASS |
| deepseek | zipf | 512 | 2.926e+01 | 9.06e-06 | PASS | 3.62e-05 | 1.24e-06 | - | 0 | - | clear | PASS |
| deepseek | uniform | 1 | 2.952e+00 | 1.68e-06 | PASS | 1.65e-06 | 1.18e-06 | 1.65e-06 | 0 | - | clear | PASS |
| deepseek | uniform | 8 | 6.932e+00 | 1.61e-06 | PASS | 3.20e-06 | 1.05e-06 | 3.20e-06 | 0 | - | clear | PASS |
| deepseek | uniform | 32 | 1.930e+01 | 3.34e-06 | PASS | 4.76e-06 | 9.41e-07 | 4.76e-06 | 0 | - | clear | PASS |
| deepseek | uniform | 128 | 1.817e+01 | 3.62e-06 | PASS | 1.02e-05 | 1.06e-06 | - | 0 | - | clear | PASS |
| deepseek | uniform | 512 | 2.944e+01 | 5.01e-06 | PASS | 3.44e-05 | 1.23e-06 | - | 0 | - | clear | PASS |

CP vs Loop check: **30/30 PASS** (max abs diff < 0.001).

## 3. End-to-end latency, eager (ms, CUDA-event total of the eight stages)

Speedup = baseline / CP.

| model | routing | N | max M_p | empty | CP | Static-Pad | Dyn-Pad | Loop (no-sync) | vs Static-Pad | vs Dyn-Pad | vs Loop |
|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen | wikitext | 1 | 1 | 56 | 1.643 | 5.487 | 5.546 | 6.042 | 3.34x | 3.37x | 3.68x |
| qwen | wikitext | 8 | 4 | 39 | 3.079 | 7.158 | 5.627 | 6.912 | 2.32x | 1.83x | 2.24x |
| qwen | wikitext | 32 | 7 | 12 | 5.408 | 5.924 | 7.104 | 7.798 | 1.10x | 1.31x | 1.44x |
| qwen | wikitext | 128 | 19 | 0 | 7.996 | 14.874 | 6.450 | 17.075 | 1.86x | 0.81x | 2.14x |
| qwen | wikitext | 512 | 58 | 0 | 12.799 | 56.848 | 11.485 | 58.463 | 4.44x | 0.90x | 4.57x |
| qwen | zipf | 1 | 1 | 56 | 1.468 | 5.436 | 5.478 | 5.759 | 3.70x | 3.73x | 3.92x |
| qwen | zipf | 8 | 7 | 47 | 2.251 | 7.058 | 7.080 | 6.990 | 3.14x | 3.15x | 3.11x |
| qwen | zipf | 32 | 30 | 42 | 3.527 | 5.897 | 5.917 | 7.844 | 1.67x | 1.68x | 2.22x |
| qwen | zipf | 128 | 119 | 29 | 6.235 | 14.820 | 14.781 | 17.209 | 2.38x | 2.37x | 2.76x |
| qwen | zipf | 512 | 470 | 18 | 12.871 | 56.955 | 56.298 | 58.694 | 4.42x | 4.37x | 4.56x |
| qwen | uniform | 1 | 1 | 56 | 1.498 | 5.436 | 5.505 | 5.759 | 3.63x | 3.67x | 3.84x |
| qwen | uniform | 8 | 3 | 36 | 3.165 | 7.101 | 5.542 | 6.983 | 2.24x | 1.75x | 2.21x |
| qwen | uniform | 32 | 6 | 8 | 5.667 | 5.885 | 7.042 | 7.825 | 1.04x | 1.24x | 1.38x |
| qwen | uniform | 128 | 15 | 0 | 7.553 | 14.961 | 16.071 | 17.231 | 1.98x | 2.13x | 2.28x |
| qwen | uniform | 512 | 46 | 0 | 12.745 | 57.253 | 11.250 | 58.896 | 4.49x | 0.88x | 4.62x |
| deepseek | wikitext | 1 | 1 | 58 | 1.481 | 5.581 | 5.619 | 5.880 | 3.77x | 3.80x | 3.97x |
| deepseek | wikitext | 8 | 4 | 36 | 3.329 | 7.437 | 5.717 | 7.211 | 2.23x | 1.72x | 2.17x |
| deepseek | wikitext | 32 | 9 | 12 | 5.567 | 6.086 | 7.670 | 8.090 | 1.09x | 1.38x | 1.45x |
| deepseek | wikitext | 128 | 27 | 0 | 8.021 | 15.321 | 6.438 | 17.666 | 1.91x | 0.80x | 2.20x |
| deepseek | wikitext | 512 | 92 | 0 | 13.503 | 59.046 | 16.708 | 60.585 | 4.37x | 1.24x | 4.49x |
| deepseek | zipf | 1 | 1 | 58 | 1.436 | 5.561 | 5.613 | 5.893 | 3.87x | 3.91x | 4.10x |
| deepseek | zipf | 8 | 8 | 47 | 2.456 | 7.375 | 7.499 | 7.238 | 3.00x | 3.05x | 2.95x |
| deepseek | zipf | 32 | 31 | 37 | 4.163 | 6.083 | 6.121 | 8.130 | 1.46x | 1.47x | 1.95x |
| deepseek | zipf | 128 | 125 | 22 | 6.613 | 15.397 | 15.353 | 17.758 | 2.33x | 2.32x | 2.69x |
| deepseek | zipf | 512 | 496 | 7 | 14.007 | 59.180 | 58.936 | 60.813 | 4.23x | 4.21x | 4.34x |
| deepseek | uniform | 1 | 1 | 58 | 1.439 | 5.566 | 5.607 | 5.900 | 3.87x | 3.90x | 4.10x |
| deepseek | uniform | 8 | 3 | 32 | 3.657 | 7.372 | 5.699 | 7.245 | 2.02x | 1.56x | 1.98x |
| deepseek | uniform | 32 | 7 | 5 | 6.095 | 6.092 | 7.361 | 8.140 | 1.00x | 1.21x | 1.34x |
| deepseek | uniform | 128 | 22 | 0 | 7.959 | 15.486 | 6.378 | 17.885 | 1.95x | 0.80x | 2.25x |
| deepseek | uniform | 512 | 65 | 0 | 12.747 | 59.484 | 16.488 | 61.047 | 4.67x | 1.29x | 4.79x |

## 4. Stage breakdown, eager (ms, medians)

S2 includes the guard for CP. S3-S5 = gate_proj + up_proj + SwiGLU act + down_proj. S7 = shared expert (+ sigmoid gate for qwen), the same code in every implementation.

| model | routing | N | impl | S1 router | S2 dispatch+guard | S3a gate | S3b up | S4 act | S5 down | S3-S5 | S6 combine | S7 shared | total |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen | wikitext | 1 | CP | 0.096 | 0.805 | 0.168 | 0.108 | 0.006 | 0.110 | 0.392 | 0.003 | 0.348 | 1.643 |
| qwen | wikitext | 1 | Static-Pad | 0.181 | 0.455 | 1.515 | 1.481 | 0.007 | 1.484 | 4.488 | 0.012 | 0.348 | 5.487 |
| qwen | wikitext | 1 | Dyn-Pad | 0.184 | 0.509 | 1.516 | 1.481 | 0.008 | 1.484 | 4.488 | 0.012 | 0.347 | 5.546 |
| qwen | wikitext | 1 | Loop (no-sync) | 0.113 | 0.069 | 1.643 | 1.613 | 0.187 | 1.640 | 5.084 | 0.373 | 0.398 | 6.042 |
| qwen | wikitext | 8 | CP | 0.126 | 0.899 | 0.620 | 0.538 | 0.007 | 0.540 | 1.705 | 0.004 | 0.342 | 3.079 |
| qwen | wikitext | 8 | Static-Pad | 0.198 | 0.482 | 1.956 | 1.865 | 0.025 | 2.269 | 6.115 | 0.011 | 0.344 | 7.158 |
| qwen | wikitext | 8 | Dyn-Pad | 0.190 | 0.529 | 1.540 | 1.498 | 0.013 | 1.502 | 4.552 | 0.011 | 0.343 | 5.627 |
| qwen | wikitext | 8 | Loop (no-sync) | 0.120 | 0.070 | 2.050 | 2.014 | 0.203 | 1.985 | 6.252 | 0.128 | 0.342 | 6.912 |
| qwen | wikitext | 32 | CP | 0.188 | 1.045 | 1.311 | 1.239 | 0.010 | 1.259 | 3.819 | 0.005 | 0.356 | 5.408 |
| qwen | wikitext | 32 | Static-Pad | 0.194 | 0.444 | 1.614 | 1.581 | 0.126 | 1.583 | 4.904 | 0.019 | 0.360 | 5.924 |
| qwen | wikitext | 32 | Dyn-Pad | 0.197 | 0.481 | 1.922 | 1.873 | 0.021 | 2.222 | 6.038 | 0.018 | 0.360 | 7.104 |
| qwen | wikitext | 32 | Loop (no-sync) | 0.160 | 0.081 | 2.299 | 2.255 | 0.247 | 2.237 | 7.039 | 0.156 | 0.356 | 7.798 |
| qwen | wikitext | 128 | CP | 0.202 | 1.238 | 1.894 | 1.806 | 0.035 | 1.847 | 5.582 | 0.012 | 0.937 | 7.996 |
| qwen | wikitext | 128 | Static-Pad | 0.198 | 0.522 | 4.240 | 4.240 | 0.504 | 4.157 | 13.140 | 0.071 | 0.944 | 14.874 |
| qwen | wikitext | 128 | Dyn-Pad | 0.195 | 0.477 | 1.583 | 1.550 | 0.075 | 1.550 | 4.757 | 0.071 | 0.938 | 6.450 |
| qwen | wikitext | 128 | Loop (no-sync) | 0.203 | 0.090 | 5.044 | 5.003 | 0.475 | 5.019 | 15.541 | 0.285 | 0.956 | 17.075 |
| qwen | wikitext | 512 | CP | 0.197 | 1.235 | 2.592 | 2.514 | 0.188 | 2.576 | 7.870 | 0.050 | 3.382 | 12.799 |
| qwen | wikitext | 512 | Static-Pad | 0.196 | 1.060 | 16.754 | 16.754 | 2.014 | 16.447 | 51.970 | 0.276 | 3.367 | 56.848 |
| qwen | wikitext | 512 | Dyn-Pad | 0.197 | 0.635 | 2.273 | 2.272 | 0.227 | 2.164 | 6.937 | 0.275 | 3.429 | 11.485 |
| qwen | wikitext | 512 | Loop (no-sync) | 0.198 | 0.091 | 17.179 | 17.060 | 1.801 | 16.857 | 52.897 | 1.866 | 3.428 | 58.463 |
| qwen | zipf | 1 | CP | 0.083 | 0.648 | 0.158 | 0.109 | 0.006 | 0.111 | 0.384 | 0.003 | 0.348 | 1.468 |
| qwen | zipf | 1 | Static-Pad | 0.176 | 0.406 | 1.517 | 1.481 | 0.007 | 1.484 | 4.489 | 0.011 | 0.348 | 5.436 |
| qwen | zipf | 1 | Dyn-Pad | 0.178 | 0.446 | 1.518 | 1.480 | 0.007 | 1.484 | 4.489 | 0.011 | 0.348 | 5.478 |
| qwen | zipf | 1 | Loop (no-sync) | 0.120 | 0.066 | 1.647 | 1.614 | 0.190 | 1.646 | 5.097 | 0.104 | 0.371 | 5.759 |
| qwen | zipf | 8 | CP | 0.110 | 0.715 | 0.397 | 0.333 | 0.007 | 0.344 | 1.081 | 0.004 | 0.343 | 2.251 |
| qwen | zipf | 8 | Static-Pad | 0.187 | 0.419 | 1.966 | 1.875 | 0.025 | 2.231 | 6.097 | 0.011 | 0.344 | 7.058 |
| qwen | zipf | 8 | Dyn-Pad | 0.187 | 0.471 | 1.920 | 1.846 | 0.021 | 2.257 | 6.044 | 0.011 | 0.344 | 7.080 |
| qwen | zipf | 8 | Loop (no-sync) | 0.147 | 0.073 | 2.068 | 2.022 | 0.207 | 1.991 | 6.288 | 0.129 | 0.343 | 6.990 |
| qwen | zipf | 32 | CP | 0.143 | 0.969 | 0.742 | 0.666 | 0.010 | 0.631 | 2.049 | 0.005 | 0.357 | 3.527 |
| qwen | zipf | 32 | Static-Pad | 0.188 | 0.421 | 1.618 | 1.582 | 0.126 | 1.583 | 4.909 | 0.018 | 0.360 | 5.897 |
| qwen | zipf | 32 | Dyn-Pad | 0.180 | 0.466 | 1.614 | 1.577 | 0.118 | 1.577 | 4.886 | 0.018 | 0.360 | 5.917 |
| qwen | zipf | 32 | Loop (no-sync) | 0.173 | 0.082 | 2.315 | 2.262 | 0.248 | 2.243 | 7.069 | 0.157 | 0.356 | 7.844 |
| qwen | zipf | 128 | CP | 0.187 | 1.199 | 1.399 | 1.327 | 0.036 | 1.112 | 3.874 | 0.012 | 0.946 | 6.235 |
| qwen | zipf | 128 | Static-Pad | 0.184 | 0.517 | 4.216 | 4.216 | 0.504 | 4.154 | 13.090 | 0.072 | 0.944 | 14.820 |
| qwen | zipf | 128 | Dyn-Pad | 0.188 | 0.554 | 4.210 | 4.211 | 0.468 | 4.145 | 13.035 | 0.072 | 0.950 | 14.781 |
| qwen | zipf | 128 | Loop (no-sync) | 0.190 | 0.085 | 5.094 | 5.043 | 0.477 | 5.057 | 15.670 | 0.286 | 0.962 | 17.209 |
| qwen | zipf | 512 | CP | 0.186 | 1.202 | 2.742 | 2.664 | 0.188 | 2.458 | 8.051 | 0.051 | 3.352 | 12.871 |
| qwen | zipf | 512 | Static-Pad | 0.190 | 1.046 | 16.779 | 16.778 | 2.014 | 16.483 | 52.054 | 0.279 | 3.383 | 56.955 |
| qwen | zipf | 512 | Dyn-Pad | 0.188 | 1.045 | 16.597 | 16.597 | 1.847 | 16.362 | 51.404 | 0.279 | 3.384 | 56.298 |
| qwen | zipf | 512 | Loop (no-sync) | 0.186 | 0.083 | 17.238 | 17.171 | 1.799 | 16.870 | 53.077 | 1.866 | 3.429 | 58.694 |
| qwen | uniform | 1 | CP | 0.085 | 0.674 | 0.160 | 0.108 | 0.006 | 0.111 | 0.385 | 0.003 | 0.348 | 1.498 |
| qwen | uniform | 1 | Static-Pad | 0.170 | 0.415 | 1.517 | 1.481 | 0.007 | 1.484 | 4.488 | 0.011 | 0.348 | 5.436 |
| qwen | uniform | 1 | Dyn-Pad | 0.179 | 0.471 | 1.517 | 1.481 | 0.007 | 1.484 | 4.489 | 0.011 | 0.348 | 5.505 |
| qwen | uniform | 1 | Loop (no-sync) | 0.117 | 0.065 | 1.646 | 1.614 | 0.190 | 1.647 | 5.098 | 0.104 | 0.370 | 5.759 |
| qwen | uniform | 8 | CP | 0.136 | 0.769 | 0.682 | 0.606 | 0.007 | 0.614 | 1.909 | 0.003 | 0.343 | 3.165 |
| qwen | uniform | 8 | Static-Pad | 0.183 | 0.417 | 1.968 | 1.881 | 0.025 | 2.264 | 6.138 | 0.011 | 0.344 | 7.101 |
| qwen | uniform | 8 | Dyn-Pad | 0.180 | 0.462 | 1.537 | 1.495 | 0.010 | 1.501 | 4.542 | 0.011 | 0.345 | 5.542 |
| qwen | uniform | 8 | Loop (no-sync) | 0.144 | 0.072 | 2.065 | 2.022 | 0.207 | 1.991 | 6.285 | 0.129 | 0.343 | 6.983 |
| qwen | uniform | 32 | CP | 0.182 | 1.004 | 1.410 | 1.335 | 0.010 | 1.357 | 4.112 | 0.005 | 0.356 | 5.667 |
| qwen | uniform | 32 | Static-Pad | 0.178 | 0.414 | 1.616 | 1.582 | 0.126 | 1.583 | 4.907 | 0.019 | 0.360 | 5.885 |
| qwen | uniform | 32 | Dyn-Pad | 0.183 | 0.463 | 2.039 | 1.900 | 0.018 | 2.040 | 5.998 | 0.019 | 0.360 | 7.042 |
| qwen | uniform | 32 | Loop (no-sync) | 0.165 | 0.079 | 2.313 | 2.261 | 0.248 | 2.242 | 7.063 | 0.157 | 0.356 | 7.825 |
| qwen | uniform | 128 | CP | 0.191 | 1.216 | 1.739 | 1.657 | 0.035 | 1.747 | 5.179 | 0.013 | 0.945 | 7.553 |
| qwen | uniform | 128 | Static-Pad | 0.189 | 0.519 | 4.270 | 4.270 | 0.504 | 4.187 | 13.231 | 0.071 | 0.950 | 14.961 |
| qwen | uniform | 128 | Dyn-Pad | 0.191 | 0.472 | 4.598 | 4.596 | 0.058 | 5.159 | 14.411 | 0.070 | 0.938 | 16.071 |
| qwen | uniform | 128 | Loop (no-sync) | 0.195 | 0.086 | 5.103 | 5.050 | 0.477 | 5.061 | 15.692 | 0.287 | 0.963 | 17.231 |
| qwen | uniform | 512 | CP | 0.191 | 1.213 | 2.605 | 2.491 | 0.187 | 2.577 | 7.859 | 0.050 | 3.412 | 12.745 |
| qwen | uniform | 512 | Static-Pad | 0.187 | 1.043 | 16.880 | 16.884 | 2.013 | 16.574 | 52.352 | 0.276 | 3.402 | 57.253 |
| qwen | uniform | 512 | Dyn-Pad | 0.187 | 0.585 | 2.222 | 2.221 | 0.180 | 2.131 | 6.754 | 0.277 | 3.449 | 11.250 |
| qwen | uniform | 512 | Loop (no-sync) | 0.194 | 0.085 | 17.329 | 17.217 | 1.801 | 16.955 | 53.301 | 1.866 | 3.447 | 58.896 |
| deepseek | wikitext | 1 | CP | 0.081 | 0.678 | 0.211 | 0.161 | 0.006 | 0.154 | 0.533 | 0.003 | 0.180 | 1.481 |
| deepseek | wikitext | 1 | Static-Pad | 0.177 | 0.416 | 1.615 | 1.583 | 0.007 | 1.581 | 4.786 | 0.013 | 0.181 | 5.581 |
| deepseek | wikitext | 1 | Dyn-Pad | 0.179 | 0.458 | 1.614 | 1.583 | 0.007 | 1.581 | 4.785 | 0.013 | 0.181 | 5.619 |
| deepseek | wikitext | 1 | Loop (no-sync) | 0.108 | 0.064 | 1.748 | 1.719 | 0.200 | 1.742 | 5.408 | 0.109 | 0.183 | 5.880 |
| deepseek | wikitext | 8 | CP | 0.134 | 0.775 | 0.782 | 0.715 | 0.008 | 0.721 | 2.226 | 0.004 | 0.188 | 3.329 |
| deepseek | wikitext | 8 | Static-Pad | 0.188 | 0.426 | 2.089 | 2.040 | 0.027 | 2.426 | 6.582 | 0.012 | 0.190 | 7.437 |
| deepseek | wikitext | 8 | Dyn-Pad | 0.184 | 0.468 | 1.636 | 1.599 | 0.014 | 1.608 | 4.857 | 0.012 | 0.190 | 5.717 |
| deepseek | wikitext | 8 | Loop (no-sync) | 0.128 | 0.070 | 2.187 | 2.152 | 0.220 | 2.121 | 6.680 | 0.137 | 0.186 | 7.211 |
| deepseek | wikitext | 32 | CP | 0.186 | 1.018 | 1.422 | 1.342 | 0.012 | 1.389 | 4.165 | 0.006 | 0.191 | 5.567 |
| deepseek | wikitext | 32 | Static-Pad | 0.182 | 0.430 | 1.723 | 1.689 | 0.134 | 1.706 | 5.253 | 0.025 | 0.195 | 6.086 |
| deepseek | wikitext | 32 | Dyn-Pad | 0.189 | 0.471 | 2.103 | 2.054 | 0.034 | 2.615 | 6.806 | 0.024 | 0.195 | 7.670 |
| deepseek | wikitext | 32 | Loop (no-sync) | 0.158 | 0.080 | 2.441 | 2.404 | 0.263 | 2.386 | 7.494 | 0.166 | 0.190 | 8.090 |
| deepseek | wikitext | 128 | CP | 0.194 | 1.219 | 2.040 | 1.950 | 0.070 | 2.056 | 6.115 | 0.018 | 0.468 | 8.021 |
| deepseek | wikitext | 128 | Static-Pad | 0.190 | 0.543 | 4.522 | 4.522 | 0.537 | 4.440 | 14.021 | 0.101 | 0.469 | 15.321 |
| deepseek | wikitext | 128 | Dyn-Pad | 0.192 | 0.475 | 1.712 | 1.678 | 0.113 | 1.696 | 5.198 | 0.100 | 0.467 | 6.438 |
| deepseek | wikitext | 128 | Loop (no-sync) | 0.193 | 0.084 | 5.383 | 5.342 | 0.518 | 5.363 | 16.606 | 0.304 | 0.477 | 17.666 |
| deepseek | wikitext | 512 | CP | 0.191 | 1.260 | 3.316 | 3.208 | 0.283 | 3.360 | 10.167 | 0.070 | 1.761 | 13.503 |
| deepseek | wikitext | 512 | Static-Pad | 0.191 | 1.158 | 17.900 | 17.891 | 2.152 | 17.580 | 55.523 | 0.402 | 1.777 | 59.046 |
| deepseek | wikitext | 512 | Dyn-Pad | 0.187 | 0.717 | 4.429 | 4.430 | 0.385 | 4.374 | 13.618 | 0.401 | 1.793 | 16.708 |
| deepseek | wikitext | 512 | Loop (no-sync) | 0.188 | 0.083 | 18.390 | 18.201 | 1.919 | 17.992 | 56.502 | 1.988 | 1.812 | 60.585 |
| deepseek | zipf | 1 | CP | 0.082 | 0.640 | 0.208 | 0.161 | 0.006 | 0.155 | 0.530 | 0.003 | 0.181 | 1.436 |
| deepseek | zipf | 1 | Static-Pad | 0.173 | 0.401 | 1.619 | 1.583 | 0.007 | 1.581 | 4.790 | 0.013 | 0.181 | 5.561 |
| deepseek | zipf | 1 | Dyn-Pad | 0.175 | 0.447 | 1.619 | 1.583 | 0.007 | 1.581 | 4.790 | 0.013 | 0.182 | 5.613 |
| deepseek | zipf | 1 | Loop (no-sync) | 0.115 | 0.063 | 1.751 | 1.721 | 0.203 | 1.744 | 5.419 | 0.111 | 0.183 | 5.893 |
| deepseek | zipf | 8 | CP | 0.111 | 0.728 | 0.514 | 0.450 | 0.008 | 0.449 | 1.420 | 0.004 | 0.188 | 2.456 |
| deepseek | zipf | 8 | Static-Pad | 0.185 | 0.418 | 2.081 | 2.030 | 0.027 | 2.426 | 6.565 | 0.012 | 0.190 | 7.375 |
| deepseek | zipf | 8 | Dyn-Pad | 0.188 | 0.472 | 2.104 | 2.039 | 0.027 | 2.430 | 6.601 | 0.012 | 0.190 | 7.499 |
| deepseek | zipf | 8 | Loop (no-sync) | 0.136 | 0.070 | 2.194 | 2.156 | 0.221 | 2.124 | 6.695 | 0.138 | 0.187 | 7.238 |
| deepseek | zipf | 32 | CP | 0.153 | 0.982 | 1.013 | 0.935 | 0.012 | 0.857 | 2.818 | 0.006 | 0.192 | 4.163 |
| deepseek | zipf | 32 | Static-Pad | 0.178 | 0.420 | 1.728 | 1.690 | 0.134 | 1.707 | 5.258 | 0.025 | 0.195 | 6.083 |
| deepseek | zipf | 32 | Dyn-Pad | 0.181 | 0.464 | 1.727 | 1.687 | 0.130 | 1.707 | 5.250 | 0.025 | 0.195 | 6.121 |
| deepseek | zipf | 32 | Loop (no-sync) | 0.158 | 0.077 | 2.458 | 2.411 | 0.264 | 2.392 | 7.525 | 0.167 | 0.190 | 8.130 |
| deepseek | zipf | 128 | CP | 0.187 | 1.203 | 1.593 | 1.516 | 0.073 | 1.529 | 4.711 | 0.019 | 0.470 | 6.613 |
| deepseek | zipf | 128 | Static-Pad | 0.188 | 0.540 | 4.549 | 4.553 | 0.537 | 4.468 | 14.106 | 0.101 | 0.472 | 15.397 |
| deepseek | zipf | 128 | Dyn-Pad | 0.188 | 0.580 | 4.516 | 4.518 | 0.524 | 4.451 | 14.009 | 0.101 | 0.472 | 15.353 |
| deepseek | zipf | 128 | Loop (no-sync) | 0.185 | 0.083 | 5.427 | 5.376 | 0.518 | 5.390 | 16.711 | 0.305 | 0.479 | 17.758 |
| deepseek | zipf | 512 | CP | 0.190 | 1.230 | 3.518 | 3.432 | 0.284 | 3.491 | 10.724 | 0.071 | 1.761 | 14.007 |
| deepseek | zipf | 512 | Static-Pad | 0.189 | 1.150 | 17.912 | 17.921 | 2.150 | 17.650 | 55.634 | 0.405 | 1.784 | 59.180 |
| deepseek | zipf | 512 | Dyn-Pad | 0.184 | 1.177 | 17.827 | 17.843 | 2.083 | 17.589 | 55.342 | 0.405 | 1.784 | 58.936 |
| deepseek | zipf | 512 | Loop (no-sync) | 0.186 | 0.083 | 18.411 | 18.359 | 1.918 | 18.056 | 56.744 | 1.990 | 1.804 | 60.813 |
| deepseek | uniform | 1 | CP | 0.081 | 0.634 | 0.209 | 0.162 | 0.006 | 0.155 | 0.531 | 0.003 | 0.182 | 1.439 |
| deepseek | uniform | 1 | Static-Pad | 0.173 | 0.404 | 1.618 | 1.583 | 0.007 | 1.581 | 4.789 | 0.014 | 0.182 | 5.566 |
| deepseek | uniform | 1 | Dyn-Pad | 0.176 | 0.448 | 1.618 | 1.583 | 0.007 | 1.581 | 4.790 | 0.014 | 0.182 | 5.607 |
| deepseek | uniform | 1 | Loop (no-sync) | 0.117 | 0.062 | 1.752 | 1.722 | 0.204 | 1.745 | 5.424 | 0.112 | 0.184 | 5.900 |
| deepseek | uniform | 8 | CP | 0.145 | 0.790 | 0.885 | 0.815 | 0.008 | 0.821 | 2.529 | 0.004 | 0.188 | 3.657 |
| deepseek | uniform | 8 | Static-Pad | 0.179 | 0.421 | 2.081 | 2.037 | 0.027 | 2.415 | 6.561 | 0.012 | 0.190 | 7.372 |
| deepseek | uniform | 8 | Dyn-Pad | 0.180 | 0.460 | 1.637 | 1.597 | 0.011 | 1.606 | 4.850 | 0.012 | 0.190 | 5.699 |
| deepseek | uniform | 8 | Loop (no-sync) | 0.133 | 0.069 | 2.199 | 2.160 | 0.223 | 2.128 | 6.709 | 0.139 | 0.187 | 7.245 |
| deepseek | uniform | 32 | CP | 0.184 | 1.005 | 1.604 | 1.524 | 0.012 | 1.565 | 4.705 | 0.006 | 0.192 | 6.095 |
| deepseek | uniform | 32 | Static-Pad | 0.184 | 0.423 | 1.729 | 1.692 | 0.134 | 1.706 | 5.261 | 0.025 | 0.195 | 6.092 |
| deepseek | uniform | 32 | Dyn-Pad | 0.182 | 0.460 | 2.052 | 1.985 | 0.023 | 2.446 | 6.507 | 0.024 | 0.195 | 7.361 |
| deepseek | uniform | 32 | Loop (no-sync) | 0.160 | 0.076 | 2.465 | 2.418 | 0.265 | 2.394 | 7.542 | 0.168 | 0.191 | 8.140 |
| deepseek | uniform | 128 | CP | 0.189 | 1.210 | 2.004 | 1.916 | 0.070 | 2.069 | 6.058 | 0.018 | 0.472 | 7.959 |
| deepseek | uniform | 128 | Static-Pad | 0.186 | 0.544 | 4.582 | 4.583 | 0.537 | 4.502 | 14.204 | 0.102 | 0.475 | 15.486 |
| deepseek | uniform | 128 | Dyn-Pad | 0.187 | 0.469 | 1.704 | 1.665 | 0.092 | 1.683 | 5.144 | 0.101 | 0.472 | 6.378 |
| deepseek | uniform | 128 | Loop (no-sync) | 0.188 | 0.084 | 5.466 | 5.417 | 0.520 | 5.430 | 16.834 | 0.306 | 0.483 | 17.885 |
| deepseek | uniform | 512 | CP | 0.190 | 1.220 | 3.031 | 2.930 | 0.281 | 3.265 | 9.506 | 0.071 | 1.790 | 12.747 |
| deepseek | uniform | 512 | Static-Pad | 0.192 | 1.159 | 18.025 | 18.026 | 2.149 | 17.719 | 55.919 | 0.404 | 1.790 | 59.484 |
| deepseek | uniform | 512 | Dyn-Pad | 0.188 | 0.676 | 4.385 | 4.383 | 0.271 | 4.355 | 13.394 | 0.403 | 1.812 | 16.488 |
| deepseek | uniform | 512 | Loop (no-sync) | 0.189 | 0.084 | 18.527 | 18.353 | 1.921 | 18.128 | 56.929 | 1.990 | 1.827 | 61.047 |

## 5. Shared expert (+ gate) latency

in-layer = stage S7 of CP; isolated = the shared expert alone between two CUDA events; guard = CP's deferred guard alone.

| model | routing | N | S7 in-layer (ms) | isolated (ms) | share of CP total | CP guard (us) |
|---|---|---|---|---|---|---|
| qwen | wikitext | 1 | 0.348 | 0.366 | 21.2% | 207.5 |
| qwen | wikitext | 8 | 0.342 | 0.362 | 11.1% | 210.2 |
| qwen | wikitext | 32 | 0.356 | 0.373 | 6.6% | 217.3 |
| qwen | wikitext | 128 | 0.937 | 0.996 | 11.7% | 171.2 |
| qwen | wikitext | 512 | 3.382 | 3.564 | 26.4% | 172.2 |
| qwen | zipf | 1 | 0.348 | 0.362 | 23.7% | 156.7 |
| qwen | zipf | 8 | 0.343 | 0.358 | 15.3% | 159.2 |
| qwen | zipf | 32 | 0.357 | 0.372 | 10.1% | 162.9 |
| qwen | zipf | 128 | 0.946 | 0.985 | 15.2% | 170.2 |
| qwen | zipf | 512 | 3.352 | 3.576 | 26.0% | 176.0 |
| qwen | uniform | 1 | 0.348 | 0.362 | 23.2% | 169.3 |
| qwen | uniform | 8 | 0.343 | 0.358 | 10.8% | 157.1 |
| qwen | uniform | 32 | 0.356 | 0.372 | 6.3% | 162.4 |
| qwen | uniform | 128 | 0.945 | 0.965 | 12.5% | 170.0 |
| qwen | uniform | 512 | 3.412 | 3.589 | 26.8% | 169.6 |
| deepseek | wikitext | 1 | 0.180 | 0.195 | 12.2% | 181.4 |
| deepseek | wikitext | 8 | 0.188 | 0.202 | 5.6% | 157.3 |
| deepseek | wikitext | 32 | 0.191 | 0.209 | 3.4% | 164.5 |
| deepseek | wikitext | 128 | 0.468 | 0.483 | 5.8% | 178.4 |
| deepseek | wikitext | 512 | 1.761 | 1.841 | 13.0% | 179.4 |
| deepseek | zipf | 1 | 0.181 | 0.194 | 12.6% | 155.6 |
| deepseek | zipf | 8 | 0.188 | 0.203 | 7.6% | 158.7 |
| deepseek | zipf | 32 | 0.192 | 0.209 | 4.6% | 161.9 |
| deepseek | zipf | 128 | 0.470 | 0.482 | 7.1% | 175.6 |
| deepseek | zipf | 512 | 1.761 | 1.871 | 12.6% | 178.3 |
| deepseek | uniform | 1 | 0.182 | 0.195 | 12.6% | 156.1 |
| deepseek | uniform | 8 | 0.188 | 0.203 | 5.1% | 156.6 |
| deepseek | uniform | 32 | 0.192 | 0.209 | 3.2% | 161.2 |
| deepseek | uniform | 128 | 0.472 | 0.485 | 5.9% | 178.4 |
| deepseek | uniform | 512 | 1.790 | 1.864 | 14.0% | 180.7 |

## 6. CUDA-graph replay (ms, CUDA events around replay)

| model | routing | N | CP | Static-Pad | Dyn-Pad (oracle capacity) | Loop (no-sync) | vs Static-Pad | vs Dyn-Pad | vs Loop | CP eager / graph |
|---|---|---|---|---|---|---|---|---|---|---|
| qwen | wikitext | 1 | 0.792 | 4.883 | 4.883 | 5.581 | 6.16x | 6.16x | 7.04x | 2.07x |
| qwen | wikitext | 8 | 2.098 | 6.461 | 4.947 | 6.740 | 3.08x | 2.36x | 3.21x | 1.47x |
| qwen | wikitext | 32 | 4.272 | 5.362 | 6.466 | 7.534 | 1.26x | 1.51x | 1.76x | 1.27x |
| qwen | zipf | 1 | 0.796 | 4.885 | 4.886 | 5.595 | 6.14x | 6.14x | 7.03x | 1.84x |
| qwen | zipf | 8 | 1.487 | 6.441 | 6.425 | 6.749 | 4.33x | 4.32x | 4.54x | 1.51x |
| qwen | zipf | 32 | 2.504 | 5.364 | 5.343 | 7.557 | 2.14x | 2.13x | 3.02x | 1.41x |
| qwen | uniform | 1 | 0.797 | 4.885 | 4.884 | 5.595 | 6.13x | 6.13x | 7.02x | 1.88x |
| qwen | uniform | 8 | 2.308 | 6.449 | 4.936 | 6.751 | 2.79x | 2.14x | 2.93x | 1.37x |
| qwen | uniform | 32 | 4.571 | 5.364 | 6.332 | 7.555 | 1.17x | 1.39x | 1.65x | 1.24x |
| deepseek | wikitext | 1 | 0.776 | 5.020 | 5.021 | 5.747 | 6.47x | 6.47x | 7.41x | 1.91x |
| deepseek | wikitext | 8 | 2.476 | 6.762 | 5.100 | 7.008 | 2.73x | 2.06x | 2.83x | 1.34x |
| deepseek | wikitext | 32 | 4.475 | 5.581 | 7.014 | 7.886 | 1.25x | 1.57x | 1.76x | 1.24x |
| deepseek | zipf | 1 | 0.777 | 5.021 | 5.023 | 5.758 | 6.46x | 6.46x | 7.41x | 1.85x |
| deepseek | zipf | 8 | 1.669 | 6.752 | 6.752 | 7.019 | 4.05x | 4.05x | 4.21x | 1.47x |
| deepseek | zipf | 32 | 3.131 | 5.586 | 5.580 | 7.906 | 1.78x | 1.78x | 2.52x | 1.33x |
| deepseek | uniform | 1 | 0.779 | 5.024 | 5.024 | 5.766 | 6.45x | 6.45x | 7.40x | 1.85x |
| deepseek | uniform | 8 | 2.778 | 6.796 | 5.092 | 7.029 | 2.45x | 1.83x | 2.53x | 1.32x |
| deepseek | uniform | 32 | 5.015 | 5.587 | 6.828 | 7.930 | 1.11x | 1.36x | 1.58x | 1.22x |

## 7. Padded batched cuBLAS against its capacity (bench_bmm_capacity.py)

`torch.bmm([E, cap, K] x [E, K, N])` alone, for the gate/up GEMM (K = d_model, N = d_ff) and the down GEMM (K = d_ff, N = d_model) of each model; random fp32 operands of the real shapes (only the shapes matter for the kernel), allow_tf32 = False, CUDA events, median of 30. kernel = the GPU kernel cuBLAS launched (torch.profiler). NVIDIA GeForce RTX 2080 SUPER, torch 2.12.0+cu130 (CUDA 13.0). Command: `.venv-moe/bin/python tools/grouped-gemm-triton/bench/bench_bmm_capacity.py`. A segment = consecutive capacities with the same kernels and no step above 25 %. Every capacity is in moe_real_bmm_capacity.csv.

Capacity = max_p M_p for Dyn-Pad and N for Static-Pad, so their latency in sections 3-4 and 6 is a step function of that number, not of the rows actually routed.

**qwen** (E = 60, d_model = 2048, d_ff = 1408)

| capacity | kernel (gate/up) | kernel (down) | gate/up bmm ms | down bmm ms | gate + up + down ms |
|---|---|---|---|---|---|
| 1 | gemvx::kernel | gemvx::kernel | 1.51 | 1.51 | 4.53 |
| 2-5 | gemmSN_NN_kernel | gemmSN_NN_kernel | 1.52-1.55 | 1.53-1.55 | 4.57-4.65 |
| 6-10 | gemmSN_NN_kernel | gemmSN_NN_kernel | 1.90-1.97 | 2.12-2.43 | 6.04-6.37 |
| 11-12 | gemmSN_NN_kernel | gemmSN_NN_kernel | 2.10 | 1.56-1.57 | 5.78 |
| 13-14 | gemmSN_NN_kernel | gemmSN_NN_kernel | 2.33-2.34 | 2.55-2.63 | 7.20-7.32 |
| 15-16 | gemmSN_NN_kernel | gemmSN_NN_kernel | 4.60-4.63 | 5.15-5.17 | 14.36-14.41 |
| 17-32 | volta_sgemm_128x32_nn | volta_sgemm_128x32_nn | 1.58-1.62 | 1.58-1.61 | 4.73-4.86 |
| 33-64 | volta_sgemm_64x64_nn | volta_sgemm_64x64_nn | 2.22-2.46 | 2.17-2.36 | 6.63-7.29 |
| 65-128 | volta_sgemm_64x64_nn | volta_sgemm_64x64_nn | 4.28-4.71 | 4.22-4.65 | 12.80-14.06 |
| 129-132 | volta_sgemm_64x64_nn | volta_sgemm_64x64_nn | 6.59-6.62 | 6.50-6.53 | 19.68-19.78 |

**deepseek** (E = 64, d_model = 2048, d_ff = 1408)

| capacity | kernel (gate/up) | kernel (down) | gate/up bmm ms | down bmm ms | gate + up + down ms |
|---|---|---|---|---|---|
| 1 | gemvx::kernel | gemvx::kernel | 1.62 | 1.61 | 4.85 |
| 2-5 | gemmSN_NN_kernel | gemmSN_NN_kernel | 1.62-1.64 | 1.62-1.64 | 4.87-4.92 |
| 6-10 | gemmSN_NN_kernel | gemmSN_NN_kernel | 2.04-2.14 | 2.30-2.69 | 6.55-6.90 |
| 11-12 | gemmSN_NN_kernel | gemmSN_NN_kernel | 2.30 | 1.67-1.68 | 6.26-6.28 |
| 13-14 | gemmSN_NN_kernel | gemmSN_NN_kernel | 2.53-2.53 | 2.76-2.82 | 7.81-7.89 |
| 15-16 | gemmSN_NN_kernel | gemmSN_NN_kernel | 5.00-5.04 | 5.52-5.56 | 15.57-15.61 |
| 17-32 | volta_sgemm_128x32_nn | volta_sgemm_128x32_nn | 1.69-1.74 | 1.71-1.75 | 5.09-5.22 |
| 33-64 | volta_sgemm_64x64_nn | volta_sgemm_64x64_nn | 2.40-2.64 | 2.30-2.51 | 7.11-7.78 |
| 65-128 | volta_sgemm_64x64_nn | volta_sgemm_64x64_nn | 4.59-5.04 | 4.55-4.96 | 13.74-15.03 |
| 129-132 | volta_sgemm_64x64_nn | volta_sgemm_64x64_nn | 7.03-7.06 | 6.96-6.98 | 21.02-21.10 |
