# Single MoE FFN layer of two real models (real weights, real routing): CP vs padded cuBLAS vs expert loop

GPU NVIDIA GeForce RTX 2080 SUPER (7.6 GB), torch 2.12.0+cu130 (CUDA 13.0), triton 3.7.0, transformers 5.24.1, safetensors 0.8.0, python 3.13.9, fp32 IEEE (allow_tf32 = False). 6 interleaved rounds x 10 iterations, medians; CUDA events at the stage boundaries. Command: `.venv-moe/bin/python results/block_m_ablation/ablation_block_m_policy.py --out results/block_m_ablation/run1 --tokens 1,8,32,128,512 --rounds 6 --iters 10 --warmup 3 --name table6_policyA --graph-tokens 0`. The kernels' shape is not covered by a record (performance only).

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
| qwen | wikitext | 1 | 2.184e+00 | 1.43e-06 | PASS | 9.21e-07 | 4.96e-07 | - | 0 | 2.06e-07 | clear | PASS |
| qwen | wikitext | 8 | 2.184e+00 | 1.67e-06 | PASS | 1.16e-06 | 7.51e-07 | - | 0 | 8.28e-07 | clear | PASS |
| qwen | wikitext | 32 | 2.184e+00 | 1.67e-06 | PASS | 1.16e-06 | 7.99e-07 | - | 0 | 8.28e-07 | clear | PASS |
| qwen | wikitext | 128 | 2.184e+00 | 1.91e-06 | PASS | 1.40e-06 | 8.28e-07 | - | 0 | 1.16e-06 | clear | PASS |
| qwen | wikitext | 512 | 2.184e+00 | 9.54e-07 | PASS | 1.40e-06 | 8.72e-07 | - | 0 | 1.16e-06 | clear | PASS |
| qwen | zipf | 1 | 1.491e+00 | 2.68e-07 | PASS | 4.10e-07 | 8.65e-07 | - | 0 | - | clear | PASS |
| qwen | zipf | 8 | 5.400e+00 | 1.10e-06 | PASS | 2.39e-06 | 5.87e-07 | - | 0 | - | clear | PASS |
| qwen | zipf | 32 | 4.993e+00 | 7.45e-07 | PASS | 1.47e-06 | 6.32e-07 | - | 0 | - | clear | PASS |
| qwen | zipf | 128 | 7.026e+00 | 9.83e-07 | PASS | 4.66e-06 | 8.07e-07 | - | 0 | - | clear | PASS |
| qwen | zipf | 512 | 7.238e+00 | 9.54e-07 | PASS | 5.63e-06 | 8.61e-07 | - | 0 | - | clear | PASS |
| qwen | uniform | 1 | 1.450e+00 | 2.09e-07 | PASS | 3.91e-07 | 8.49e-07 | - | 0 | - | clear | PASS |
| qwen | uniform | 8 | 5.083e+00 | 4.77e-07 | PASS | 2.48e-06 | 4.88e-07 | - | 0 | - | clear | PASS |
| qwen | uniform | 32 | 4.937e+00 | 9.54e-07 | PASS | 1.30e-06 | 5.54e-07 | - | 0 | - | clear | PASS |
| qwen | uniform | 128 | 6.522e+00 | 4.77e-07 | PASS | 4.51e-06 | 7.58e-07 | - | 0 | - | clear | PASS |
| qwen | uniform | 512 | 7.128e+00 | 9.54e-07 | PASS | 5.74e-06 | 8.18e-07 | - | 0 | - | clear | PASS |
| deepseek | wikitext | 1 | 4.547e+02 | 2.44e-04 | PASS | 2.46e-04 | 5.00e-07 | - | 0 | 1.55e-04 | clear | PASS |
| deepseek | wikitext | 8 | 4.547e+02 | 2.14e-04 | PASS | 1.80e-04 | 3.83e-07 | - | 0 | 1.55e-04 | clear | PASS |
| deepseek | wikitext | 32 | 4.547e+02 | 2.14e-04 | PASS | 1.80e-04 | 3.84e-07 | - | 0 | 1.55e-04 | clear | PASS |
| deepseek | wikitext | 128 | 4.547e+02 | 2.14e-04 | PASS | 1.80e-04 | 3.86e-07 | - | 0 | 1.55e-04 | clear | PASS |
| deepseek | wikitext | 512 | 4.547e+02 | 2.44e-04 | PASS | 1.80e-04 | 3.91e-07 | - | 0 | 1.55e-04 | clear | PASS |
| deepseek | zipf | 1 | 4.794e+00 | 2.62e-06 | PASS | 2.58e-06 | 1.18e-06 | - | 0 | - | clear | PASS |
| deepseek | zipf | 8 | 7.640e+00 | 4.29e-06 | PASS | 4.61e-06 | 1.19e-06 | - | 0 | - | clear | PASS |
| deepseek | zipf | 32 | 2.147e+01 | 1.05e-05 | PASS | 1.06e-05 | 1.13e-06 | - | 0 | - | clear | PASS |
| deepseek | zipf | 128 | 2.113e+01 | 8.58e-06 | PASS | 1.07e-05 | 1.19e-06 | - | 0 | - | clear | PASS |
| deepseek | zipf | 512 | 2.926e+01 | 9.06e-06 | PASS | 3.62e-05 | 1.24e-06 | - | 0 | - | clear | PASS |
| deepseek | uniform | 1 | 2.952e+00 | 1.68e-06 | PASS | 1.65e-06 | 1.18e-06 | - | 0 | - | clear | PASS |
| deepseek | uniform | 8 | 6.932e+00 | 1.61e-06 | PASS | 3.20e-06 | 1.05e-06 | - | 0 | - | clear | PASS |
| deepseek | uniform | 32 | 1.930e+01 | 3.34e-06 | PASS | 4.76e-06 | 9.41e-07 | - | 0 | - | clear | PASS |
| deepseek | uniform | 128 | 1.817e+01 | 3.62e-06 | PASS | 1.02e-05 | 1.06e-06 | - | 0 | - | clear | PASS |
| deepseek | uniform | 512 | 2.944e+01 | 5.01e-06 | PASS | 3.44e-05 | 1.23e-06 | - | 0 | - | clear | PASS |

CP vs Loop check: **30/30 PASS** (max abs diff < 0.001).

## 3. End-to-end latency, eager (ms, CUDA-event total of the eight stages)

Speedup = baseline / CP.

| model | routing | N | max M_p | empty | CP | Static-Pad | Dyn-Pad | Loop (no-sync) | vs Static-Pad | vs Dyn-Pad | vs Loop |
|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen | wikitext | 1 | 1 | 56 | 2.480 | 6.008 | 6.077 | 7.163 | 2.42x | 2.45x | 2.89x |
| qwen | wikitext | 8 | 4 | 39 | 3.689 | 7.501 | 6.111 | 7.632 | 2.03x | 1.66x | 2.07x |
| qwen | wikitext | 32 | 7 | 12 | 6.292 | 6.407 | 7.657 | 7.967 | 1.02x | 1.22x | 1.27x |
| qwen | wikitext | 128 | 19 | 0 | 8.921 | 14.975 | 6.938 | 17.024 | 1.68x | 0.78x | 1.91x |
| qwen | wikitext | 512 | 58 | 0 | 13.467 | 56.324 | 11.682 | 57.604 | 4.18x | 0.87x | 4.28x |
| qwen | zipf | 1 | 1 | 56 | 2.386 | 5.962 | 6.023 | 7.238 | 2.50x | 2.52x | 3.03x |
| qwen | zipf | 8 | 7 | 47 | 3.056 | 7.555 | 7.628 | 8.082 | 2.47x | 2.50x | 2.64x |
| qwen | zipf | 32 | 30 | 42 | 4.393 | 6.426 | 6.496 | 8.156 | 1.46x | 1.48x | 1.86x |
| qwen | zipf | 128 | 119 | 29 | 7.248 | 15.086 | 14.974 | 17.163 | 2.08x | 2.07x | 2.37x |
| qwen | zipf | 512 | 470 | 18 | 13.638 | 56.685 | 56.031 | 58.050 | 4.16x | 4.11x | 4.26x |
| qwen | uniform | 1 | 1 | 56 | 2.159 | 5.894 | 5.986 | 6.856 | 2.73x | 2.77x | 3.18x |
| qwen | uniform | 8 | 3 | 36 | 3.877 | 7.477 | 6.053 | 7.580 | 1.93x | 1.56x | 1.96x |
| qwen | uniform | 32 | 6 | 8 | 6.552 | 6.385 | 7.586 | 7.887 | 0.97x | 1.16x | 1.20x |
| qwen | uniform | 128 | 15 | 0 | 8.496 | 15.078 | 16.605 | 17.225 | 1.77x | 1.95x | 2.03x |
| qwen | uniform | 512 | 46 | 0 | 13.434 | 56.952 | 11.544 | 58.436 | 4.24x | 0.86x | 4.35x |
| deepseek | wikitext | 1 | 1 | 58 | 1.974 | 6.036 | 6.115 | 7.296 | 3.06x | 3.10x | 3.70x |
| deepseek | wikitext | 8 | 4 | 36 | 4.078 | 7.790 | 6.210 | 8.167 | 1.91x | 1.52x | 2.00x |
| deepseek | wikitext | 32 | 9 | 12 | 6.471 | 6.599 | 8.235 | 8.358 | 1.02x | 1.27x | 1.29x |
| deepseek | wikitext | 128 | 27 | 0 | 8.974 | 15.483 | 6.970 | 17.621 | 1.73x | 0.78x | 1.96x |
| deepseek | wikitext | 512 | 92 | 0 | 14.223 | 58.714 | 16.913 | 59.975 | 4.13x | 1.19x | 4.22x |
| deepseek | zipf | 1 | 1 | 58 | 2.067 | 6.070 | 6.135 | 7.640 | 2.94x | 2.97x | 3.70x |
| deepseek | zipf | 8 | 8 | 47 | 3.160 | 7.792 | 7.917 | 8.484 | 2.47x | 2.51x | 2.68x |
| deepseek | zipf | 32 | 31 | 37 | 5.095 | 6.596 | 6.675 | 8.416 | 1.29x | 1.31x | 1.65x |
| deepseek | zipf | 128 | 125 | 22 | 7.586 | 15.554 | 15.536 | 17.788 | 2.05x | 2.05x | 2.35x |
| deepseek | zipf | 512 | 496 | 7 | 14.854 | 59.029 | 58.820 | 60.416 | 3.97x | 3.96x | 4.07x |
| deepseek | uniform | 1 | 1 | 58 | 2.044 | 6.049 | 6.135 | 7.575 | 2.96x | 3.00x | 3.71x |
| deepseek | uniform | 8 | 3 | 32 | 4.488 | 7.850 | 6.260 | 8.504 | 1.75x | 1.39x | 1.89x |
| deepseek | uniform | 32 | 7 | 5 | 7.010 | 6.586 | 7.916 | 8.244 | 0.94x | 1.13x | 1.18x |
| deepseek | uniform | 128 | 22 | 0 | 8.970 | 15.678 | 6.912 | 17.930 | 1.75x | 0.77x | 2.00x |
| deepseek | uniform | 512 | 65 | 0 | 13.552 | 59.194 | 16.654 | 60.544 | 4.37x | 1.23x | 4.47x |

## 4. Stage breakdown, eager (ms, medians)

S2 includes the guard for CP. S3-S5 = gate_proj + up_proj + SwiGLU act + down_proj. S7 = shared expert (+ sigmoid gate for qwen), the same code in every implementation.

| model | routing | N | impl | S1 router | S2 dispatch+guard | S3a gate | S3b up | S4 act | S5 down | S3-S5 | S6 combine | S7 shared | total |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen | wikitext | 1 | CP | 0.164 | 1.297 | 0.233 | 0.109 | 0.009 | 0.166 | 0.517 | 0.003 | 0.439 | 2.480 |
| qwen | wikitext | 1 | Static-Pad | 0.355 | 0.744 | 1.554 | 1.481 | 0.008 | 1.485 | 4.528 | 0.012 | 0.345 | 6.008 |
| qwen | wikitext | 1 | Dyn-Pad | 0.350 | 0.830 | 1.557 | 1.481 | 0.008 | 1.484 | 4.529 | 0.012 | 0.345 | 6.077 |
| qwen | wikitext | 1 | Loop (no-sync) | 0.185 | 0.116 | 1.667 | 1.612 | 0.576 | 1.738 | 5.593 | 0.773 | 0.446 | 7.163 |
| qwen | wikitext | 8 | CP | 0.264 | 1.316 | 0.674 | 0.537 | 0.007 | 0.539 | 1.757 | 0.004 | 0.342 | 3.689 |
| qwen | wikitext | 8 | Static-Pad | 0.341 | 0.728 | 1.972 | 1.816 | 0.025 | 2.282 | 6.095 | 0.011 | 0.343 | 7.501 |
| qwen | wikitext | 8 | Dyn-Pad | 0.350 | 0.821 | 1.573 | 1.499 | 0.013 | 1.502 | 4.586 | 0.011 | 0.343 | 6.111 |
| qwen | wikitext | 8 | Loop (no-sync) | 0.186 | 0.114 | 2.066 | 2.009 | 0.203 | 1.988 | 6.266 | 0.624 | 0.413 | 7.632 |
| qwen | wikitext | 32 | CP | 0.341 | 1.699 | 1.368 | 1.235 | 0.010 | 1.258 | 3.871 | 0.005 | 0.356 | 6.292 |
| qwen | wikitext | 32 | Static-Pad | 0.359 | 0.734 | 1.649 | 1.581 | 0.127 | 1.583 | 4.939 | 0.018 | 0.359 | 6.407 |
| qwen | wikitext | 32 | Dyn-Pad | 0.362 | 0.838 | 1.961 | 1.826 | 0.021 | 2.251 | 6.060 | 0.018 | 0.360 | 7.657 |
| qwen | wikitext | 32 | Loop (no-sync) | 0.192 | 0.115 | 2.303 | 2.247 | 0.246 | 2.230 | 7.026 | 0.156 | 0.408 | 7.967 |
| qwen | wikitext | 128 | CP | 0.353 | 1.974 | 1.947 | 1.799 | 0.035 | 1.842 | 5.623 | 0.012 | 0.922 | 8.921 |
| qwen | wikitext | 128 | Static-Pad | 0.348 | 0.762 | 4.171 | 4.127 | 0.505 | 4.047 | 12.850 | 0.071 | 0.926 | 14.975 |
| qwen | wikitext | 128 | Dyn-Pad | 0.337 | 0.820 | 1.618 | 1.548 | 0.075 | 1.551 | 4.791 | 0.070 | 0.924 | 6.938 |
| qwen | wikitext | 128 | Loop (no-sync) | 0.368 | 0.148 | 4.980 | 4.914 | 0.473 | 4.933 | 15.299 | 0.282 | 0.943 | 17.024 |
| qwen | wikitext | 512 | CP | 0.371 | 2.034 | 2.572 | 2.423 | 0.188 | 2.548 | 7.731 | 0.050 | 3.284 | 13.467 |
| qwen | wikitext | 512 | Static-Pad | 0.368 | 1.292 | 16.447 | 16.446 | 2.017 | 16.145 | 51.056 | 0.277 | 3.314 | 56.324 |
| qwen | wikitext | 512 | Dyn-Pad | 0.363 | 0.900 | 2.250 | 2.215 | 0.227 | 2.109 | 6.801 | 0.277 | 3.336 | 11.682 |
| qwen | wikitext | 512 | Loop (no-sync) | 0.368 | 0.150 | 16.863 | 16.693 | 1.798 | 16.496 | 51.849 | 1.864 | 3.355 | 57.604 |
| qwen | zipf | 1 | CP | 0.178 | 1.263 | 0.236 | 0.109 | 0.008 | 0.164 | 0.516 | 0.003 | 0.431 | 2.386 |
| qwen | zipf | 1 | Static-Pad | 0.336 | 0.730 | 1.558 | 1.481 | 0.008 | 1.485 | 4.531 | 0.012 | 0.345 | 5.962 |
| qwen | zipf | 1 | Dyn-Pad | 0.337 | 0.793 | 1.559 | 1.481 | 0.008 | 1.484 | 4.532 | 0.012 | 0.344 | 6.023 |
| qwen | zipf | 1 | Loop (no-sync) | 0.212 | 0.119 | 1.677 | 1.612 | 0.617 | 1.732 | 5.638 | 0.775 | 0.438 | 7.238 |
| qwen | zipf | 8 | CP | 0.226 | 1.334 | 0.466 | 0.332 | 0.007 | 0.344 | 1.149 | 0.004 | 0.342 | 3.056 |
| qwen | zipf | 8 | Static-Pad | 0.344 | 0.769 | 1.984 | 1.818 | 0.025 | 2.218 | 6.045 | 0.011 | 0.344 | 7.555 |
| qwen | zipf | 8 | Dyn-Pad | 0.351 | 0.835 | 1.984 | 1.823 | 0.021 | 2.215 | 6.043 | 0.011 | 0.344 | 7.628 |
| qwen | zipf | 8 | Loop (no-sync) | 0.215 | 0.117 | 2.080 | 2.013 | 0.268 | 2.099 | 6.460 | 0.801 | 0.423 | 8.082 |
| qwen | zipf | 32 | CP | 0.284 | 1.672 | 0.795 | 0.662 | 0.011 | 0.625 | 2.092 | 0.005 | 0.356 | 4.393 |
| qwen | zipf | 32 | Static-Pad | 0.340 | 0.760 | 1.659 | 1.581 | 0.126 | 1.585 | 4.951 | 0.019 | 0.360 | 6.426 |
| qwen | zipf | 32 | Dyn-Pad | 0.355 | 0.841 | 1.653 | 1.577 | 0.119 | 1.578 | 4.925 | 0.018 | 0.360 | 6.496 |
| qwen | zipf | 32 | Loop (no-sync) | 0.221 | 0.117 | 2.323 | 2.251 | 0.248 | 2.234 | 7.056 | 0.251 | 0.429 | 8.156 |
| qwen | zipf | 128 | CP | 0.357 | 2.055 | 1.445 | 1.305 | 0.037 | 1.098 | 3.884 | 0.012 | 0.928 | 7.248 |
| qwen | zipf | 128 | Static-Pad | 0.363 | 0.781 | 4.215 | 4.142 | 0.504 | 4.072 | 12.934 | 0.072 | 0.932 | 15.086 |
| qwen | zipf | 128 | Dyn-Pad | 0.348 | 0.846 | 4.179 | 4.107 | 0.469 | 4.041 | 12.796 | 0.072 | 0.930 | 14.974 |
| qwen | zipf | 128 | Loop (no-sync) | 0.373 | 0.151 | 5.044 | 4.945 | 0.483 | 4.968 | 15.441 | 0.284 | 0.949 | 17.163 |
| qwen | zipf | 512 | CP | 0.346 | 1.981 | 2.758 | 2.617 | 0.188 | 2.421 | 7.985 | 0.051 | 3.287 | 13.638 |
| qwen | zipf | 512 | Static-Pad | 0.345 | 1.277 | 16.564 | 16.560 | 2.017 | 16.255 | 51.396 | 0.279 | 3.337 | 56.685 |
| qwen | zipf | 512 | Dyn-Pad | 0.354 | 1.319 | 16.375 | 16.378 | 1.851 | 16.105 | 50.709 | 0.279 | 3.337 | 56.031 |
| qwen | zipf | 512 | Loop (no-sync) | 0.350 | 0.147 | 16.990 | 16.890 | 1.795 | 16.605 | 52.280 | 1.866 | 3.377 | 58.050 |
| qwen | uniform | 1 | CP | 0.153 | 1.119 | 0.211 | 0.109 | 0.006 | 0.139 | 0.466 | 0.003 | 0.408 | 2.159 |
| qwen | uniform | 1 | Static-Pad | 0.326 | 0.680 | 1.548 | 1.481 | 0.008 | 1.484 | 4.521 | 0.012 | 0.345 | 5.894 |
| qwen | uniform | 1 | Dyn-Pad | 0.334 | 0.771 | 1.552 | 1.481 | 0.008 | 1.485 | 4.525 | 0.012 | 0.345 | 5.986 |
| qwen | uniform | 1 | Loop (no-sync) | 0.193 | 0.114 | 1.669 | 1.613 | 0.445 | 1.703 | 5.430 | 0.672 | 0.420 | 6.856 |
| qwen | uniform | 8 | CP | 0.254 | 1.309 | 0.740 | 0.606 | 0.007 | 0.614 | 1.967 | 0.004 | 0.343 | 3.877 |
| qwen | uniform | 8 | Static-Pad | 0.338 | 0.713 | 1.966 | 1.824 | 0.025 | 2.255 | 6.070 | 0.011 | 0.344 | 7.477 |
| qwen | uniform | 8 | Dyn-Pad | 0.341 | 0.780 | 1.566 | 1.495 | 0.010 | 1.501 | 4.572 | 0.011 | 0.344 | 6.053 |
| qwen | uniform | 8 | Loop (no-sync) | 0.202 | 0.106 | 2.071 | 2.015 | 0.205 | 1.993 | 6.283 | 0.588 | 0.401 | 7.580 |
| qwen | uniform | 32 | CP | 0.352 | 1.663 | 1.468 | 1.332 | 0.010 | 1.358 | 4.168 | 0.005 | 0.357 | 6.552 |
| qwen | uniform | 32 | Static-Pad | 0.339 | 0.723 | 1.650 | 1.582 | 0.126 | 1.583 | 4.942 | 0.019 | 0.360 | 6.385 |
| qwen | uniform | 32 | Dyn-Pad | 0.347 | 0.805 | 2.075 | 1.904 | 0.019 | 2.014 | 6.011 | 0.019 | 0.360 | 7.586 |
| qwen | uniform | 32 | Loop (no-sync) | 0.208 | 0.110 | 2.314 | 2.257 | 0.249 | 2.237 | 7.058 | 0.156 | 0.356 | 7.887 |
| qwen | uniform | 128 | CP | 0.357 | 1.968 | 1.796 | 1.649 | 0.036 | 1.747 | 5.228 | 0.013 | 0.928 | 8.496 |
| qwen | uniform | 128 | Static-Pad | 0.361 | 0.768 | 4.202 | 4.158 | 0.504 | 4.090 | 12.955 | 0.071 | 0.933 | 15.078 |
| qwen | uniform | 128 | Dyn-Pad | 0.353 | 0.821 | 4.631 | 4.589 | 0.059 | 5.162 | 14.441 | 0.070 | 0.929 | 16.605 |
| qwen | uniform | 128 | Loop (no-sync) | 0.360 | 0.151 | 5.054 | 4.958 | 0.484 | 4.984 | 15.480 | 0.284 | 0.951 | 17.225 |
| qwen | uniform | 512 | CP | 0.349 | 1.956 | 2.612 | 2.415 | 0.188 | 2.539 | 7.753 | 0.050 | 3.328 | 13.434 |
| qwen | uniform | 512 | Static-Pad | 0.352 | 1.282 | 16.664 | 16.660 | 2.016 | 16.366 | 51.706 | 0.277 | 3.360 | 56.952 |
| qwen | uniform | 512 | Dyn-Pad | 0.354 | 0.864 | 2.204 | 2.184 | 0.180 | 2.093 | 6.661 | 0.276 | 3.383 | 11.544 |
| qwen | uniform | 512 | Loop (no-sync) | 0.355 | 0.151 | 17.134 | 16.960 | 1.798 | 16.759 | 52.651 | 1.865 | 3.408 | 58.436 |
| deepseek | wikitext | 1 | CP | 0.135 | 1.075 | 0.256 | 0.161 | 0.006 | 0.155 | 0.579 | 0.003 | 0.181 | 1.974 |
| deepseek | wikitext | 1 | Static-Pad | 0.323 | 0.705 | 1.642 | 1.583 | 0.008 | 1.581 | 4.813 | 0.014 | 0.181 | 6.036 |
| deepseek | wikitext | 1 | Dyn-Pad | 0.324 | 0.774 | 1.644 | 1.582 | 0.008 | 1.581 | 4.815 | 0.014 | 0.181 | 6.115 |
| deepseek | wikitext | 1 | Loop (no-sync) | 0.177 | 0.106 | 1.764 | 1.718 | 0.655 | 1.830 | 5.967 | 0.779 | 0.241 | 7.296 |
| deepseek | wikitext | 8 | CP | 0.258 | 1.324 | 0.862 | 0.717 | 0.008 | 0.720 | 2.307 | 0.004 | 0.188 | 4.078 |
| deepseek | wikitext | 8 | Static-Pad | 0.338 | 0.726 | 2.093 | 1.974 | 0.027 | 2.424 | 6.518 | 0.012 | 0.190 | 7.790 |
| deepseek | wikitext | 8 | Dyn-Pad | 0.340 | 0.792 | 1.664 | 1.599 | 0.014 | 1.607 | 4.885 | 0.012 | 0.190 | 6.210 |
| deepseek | wikitext | 8 | Loop (no-sync) | 0.194 | 0.111 | 2.197 | 2.144 | 0.294 | 2.211 | 6.847 | 0.754 | 0.252 | 8.167 |
| deepseek | wikitext | 32 | CP | 0.344 | 1.691 | 1.489 | 1.347 | 0.012 | 1.389 | 4.238 | 0.006 | 0.191 | 6.471 |
| deepseek | wikitext | 32 | Static-Pad | 0.349 | 0.748 | 1.752 | 1.690 | 0.134 | 1.705 | 5.282 | 0.025 | 0.195 | 6.599 |
| deepseek | wikitext | 32 | Dyn-Pad | 0.346 | 0.821 | 2.176 | 2.057 | 0.035 | 2.561 | 6.828 | 0.025 | 0.195 | 8.235 |
| deepseek | wikitext | 32 | Loop (no-sync) | 0.186 | 0.110 | 2.452 | 2.401 | 0.264 | 2.381 | 7.498 | 0.291 | 0.270 | 8.358 |
| deepseek | wikitext | 128 | CP | 0.355 | 2.021 | 2.079 | 1.939 | 0.071 | 2.039 | 6.128 | 0.018 | 0.455 | 8.974 |
| deepseek | wikitext | 128 | Static-Pad | 0.355 | 0.803 | 4.452 | 4.438 | 0.537 | 4.354 | 13.780 | 0.101 | 0.460 | 15.483 |
| deepseek | wikitext | 128 | Dyn-Pad | 0.356 | 0.828 | 1.743 | 1.676 | 0.113 | 1.694 | 5.225 | 0.100 | 0.457 | 6.970 |
| deepseek | wikitext | 128 | Loop (no-sync) | 0.352 | 0.148 | 5.317 | 5.243 | 0.514 | 5.267 | 16.340 | 0.301 | 0.469 | 17.621 |
| deepseek | wikitext | 512 | CP | 0.342 | 2.037 | 3.315 | 3.117 | 0.284 | 3.328 | 10.044 | 0.071 | 1.725 | 14.223 |
| deepseek | wikitext | 512 | Static-Pad | 0.342 | 1.403 | 17.662 | 17.656 | 2.153 | 17.330 | 54.802 | 0.401 | 1.752 | 58.714 |
| deepseek | wikitext | 512 | Dyn-Pad | 0.342 | 0.990 | 4.373 | 4.371 | 0.385 | 4.303 | 13.432 | 0.401 | 1.763 | 16.913 |
| deepseek | wikitext | 512 | Loop (no-sync) | 0.354 | 0.145 | 18.085 | 17.951 | 1.919 | 17.746 | 55.701 | 1.990 | 1.778 | 59.975 |
| deepseek | zipf | 1 | CP | 0.153 | 1.137 | 0.265 | 0.161 | 0.007 | 0.155 | 0.587 | 0.003 | 0.181 | 2.067 |
| deepseek | zipf | 1 | Static-Pad | 0.331 | 0.710 | 1.652 | 1.583 | 0.008 | 1.581 | 4.823 | 0.014 | 0.181 | 6.070 |
| deepseek | zipf | 1 | Dyn-Pad | 0.332 | 0.788 | 1.653 | 1.583 | 0.008 | 1.581 | 4.824 | 0.014 | 0.182 | 6.135 |
| deepseek | zipf | 1 | Loop (no-sync) | 0.201 | 0.111 | 1.774 | 1.720 | 0.831 | 1.841 | 6.166 | 0.897 | 0.248 | 7.640 |
| deepseek | zipf | 8 | CP | 0.209 | 1.283 | 0.577 | 0.449 | 0.008 | 0.449 | 1.483 | 0.004 | 0.188 | 3.160 |
| deepseek | zipf | 8 | Static-Pad | 0.338 | 0.730 | 2.098 | 1.990 | 0.027 | 2.418 | 6.533 | 0.012 | 0.190 | 7.792 |
| deepseek | zipf | 8 | Dyn-Pad | 0.338 | 0.811 | 2.103 | 1.971 | 0.027 | 2.417 | 6.518 | 0.012 | 0.190 | 7.917 |
| deepseek | zipf | 8 | Loop (no-sync) | 0.214 | 0.110 | 2.210 | 2.151 | 0.440 | 2.222 | 7.024 | 0.874 | 0.261 | 8.484 |
| deepseek | zipf | 32 | CP | 0.309 | 1.715 | 1.078 | 0.925 | 0.013 | 0.855 | 2.871 | 0.006 | 0.192 | 5.095 |
| deepseek | zipf | 32 | Static-Pad | 0.341 | 0.743 | 1.763 | 1.690 | 0.134 | 1.705 | 5.292 | 0.025 | 0.195 | 6.596 |
| deepseek | zipf | 32 | Dyn-Pad | 0.350 | 0.817 | 1.761 | 1.687 | 0.130 | 1.707 | 5.286 | 0.025 | 0.195 | 6.675 |
| deepseek | zipf | 32 | Loop (no-sync) | 0.213 | 0.112 | 2.465 | 2.409 | 0.265 | 2.386 | 7.524 | 0.297 | 0.275 | 8.416 |
| deepseek | zipf | 128 | CP | 0.353 | 2.012 | 1.649 | 1.499 | 0.073 | 1.510 | 4.730 | 0.019 | 0.459 | 7.586 |
| deepseek | zipf | 128 | Static-Pad | 0.360 | 0.803 | 4.469 | 4.446 | 0.537 | 4.373 | 13.825 | 0.100 | 0.462 | 15.554 |
| deepseek | zipf | 128 | Dyn-Pad | 0.352 | 0.864 | 4.452 | 4.418 | 0.524 | 4.357 | 13.751 | 0.100 | 0.462 | 15.536 |
| deepseek | zipf | 128 | Loop (no-sync) | 0.362 | 0.147 | 5.387 | 5.297 | 0.516 | 5.317 | 16.517 | 0.302 | 0.473 | 17.788 |
| deepseek | zipf | 512 | CP | 0.351 | 2.045 | 3.530 | 3.387 | 0.285 | 3.441 | 10.644 | 0.071 | 1.730 | 14.854 |
| deepseek | zipf | 512 | Static-Pad | 0.349 | 1.405 | 17.765 | 17.688 | 2.152 | 17.490 | 55.095 | 0.405 | 1.766 | 59.029 |
| deepseek | zipf | 512 | Dyn-Pad | 0.344 | 1.467 | 17.710 | 17.629 | 2.084 | 17.404 | 54.828 | 0.404 | 1.765 | 58.820 |
| deepseek | zipf | 512 | Loop (no-sync) | 0.349 | 0.146 | 18.196 | 18.065 | 1.916 | 17.866 | 56.042 | 1.989 | 1.789 | 60.416 |
| deepseek | uniform | 1 | CP | 0.154 | 1.123 | 0.260 | 0.161 | 0.007 | 0.155 | 0.583 | 0.003 | 0.181 | 2.044 |
| deepseek | uniform | 1 | Static-Pad | 0.323 | 0.705 | 1.650 | 1.583 | 0.008 | 1.581 | 4.822 | 0.014 | 0.182 | 6.049 |
| deepseek | uniform | 1 | Dyn-Pad | 0.328 | 0.792 | 1.654 | 1.583 | 0.008 | 1.581 | 4.825 | 0.014 | 0.182 | 6.135 |
| deepseek | uniform | 1 | Loop (no-sync) | 0.205 | 0.111 | 1.775 | 1.720 | 0.798 | 1.840 | 6.134 | 0.863 | 0.249 | 7.575 |
| deepseek | uniform | 8 | CP | 0.301 | 1.405 | 0.949 | 0.815 | 0.008 | 0.821 | 2.593 | 0.004 | 0.188 | 4.488 |
| deepseek | uniform | 8 | Static-Pad | 0.346 | 0.746 | 2.115 | 1.976 | 0.027 | 2.442 | 6.560 | 0.012 | 0.190 | 7.850 |
| deepseek | uniform | 8 | Dyn-Pad | 0.350 | 0.822 | 1.673 | 1.597 | 0.011 | 1.606 | 4.887 | 0.012 | 0.190 | 6.260 |
| deepseek | uniform | 8 | Loop (no-sync) | 0.222 | 0.115 | 2.216 | 2.152 | 0.447 | 2.226 | 7.040 | 0.876 | 0.263 | 8.504 |
| deepseek | uniform | 32 | CP | 0.341 | 1.695 | 1.667 | 1.526 | 0.012 | 1.564 | 4.769 | 0.007 | 0.191 | 7.010 |
| deepseek | uniform | 32 | Static-Pad | 0.342 | 0.735 | 1.762 | 1.691 | 0.134 | 1.706 | 5.293 | 0.025 | 0.195 | 6.586 |
| deepseek | uniform | 32 | Dyn-Pad | 0.342 | 0.806 | 2.085 | 1.985 | 0.023 | 2.454 | 6.547 | 0.024 | 0.195 | 7.916 |
| deepseek | uniform | 32 | Loop (no-sync) | 0.206 | 0.109 | 2.464 | 2.409 | 0.264 | 2.386 | 7.523 | 0.167 | 0.234 | 8.244 |
| deepseek | uniform | 128 | CP | 0.359 | 2.039 | 2.058 | 1.911 | 0.071 | 2.057 | 6.096 | 0.018 | 0.459 | 8.970 |
| deepseek | uniform | 128 | Static-Pad | 0.358 | 0.804 | 4.519 | 4.498 | 0.537 | 4.408 | 13.961 | 0.101 | 0.466 | 15.678 |
| deepseek | uniform | 128 | Dyn-Pad | 0.351 | 0.826 | 1.736 | 1.663 | 0.092 | 1.681 | 5.172 | 0.100 | 0.462 | 6.912 |
| deepseek | uniform | 128 | Loop (no-sync) | 0.356 | 0.147 | 5.433 | 5.339 | 0.518 | 5.360 | 16.651 | 0.304 | 0.477 | 17.930 |
| deepseek | uniform | 512 | CP | 0.343 | 2.018 | 3.032 | 2.833 | 0.282 | 3.249 | 9.396 | 0.071 | 1.734 | 13.552 |
| deepseek | uniform | 512 | Static-Pad | 0.344 | 1.396 | 17.846 | 17.715 | 2.152 | 17.563 | 55.277 | 0.401 | 1.776 | 59.194 |
| deepseek | uniform | 512 | Dyn-Pad | 0.344 | 0.963 | 4.313 | 4.312 | 0.272 | 4.271 | 13.168 | 0.401 | 1.777 | 16.654 |
| deepseek | uniform | 512 | Loop (no-sync) | 0.344 | 0.147 | 18.280 | 18.172 | 1.918 | 17.884 | 56.255 | 1.990 | 1.801 | 60.544 |

## 5. Shared expert (+ gate) latency

in-layer = stage S7 of CP; isolated = the shared expert alone between two CUDA events; guard = CP's deferred guard alone.

| model | routing | N | S7 in-layer (ms) | isolated (ms) | share of CP total | CP guard (us) |
|---|---|---|---|---|---|---|
| qwen | wikitext | 1 | 0.439 | 0.367 | 17.7% | 301.3 |
| qwen | wikitext | 8 | 0.342 | 0.364 | 9.3% | 280.9 |
| qwen | wikitext | 32 | 0.356 | 0.378 | 5.7% | 319.6 |
| qwen | wikitext | 128 | 0.922 | 0.988 | 10.3% | 337.2 |
| qwen | wikitext | 512 | 3.284 | 3.546 | 24.4% | 338.0 |
| qwen | zipf | 1 | 0.431 | 0.367 | 18.1% | 328.2 |
| qwen | zipf | 8 | 0.342 | 0.364 | 11.2% | 299.4 |
| qwen | zipf | 32 | 0.356 | 0.379 | 8.1% | 340.8 |
| qwen | zipf | 128 | 0.928 | 1.000 | 12.8% | 352.5 |
| qwen | zipf | 512 | 3.287 | 3.570 | 24.1% | 306.3 |
| qwen | uniform | 1 | 0.408 | 0.365 | 18.9% | 257.8 |
| qwen | uniform | 8 | 0.343 | 0.363 | 8.8% | 254.9 |
| qwen | uniform | 32 | 0.357 | 0.378 | 5.4% | 284.8 |
| qwen | uniform | 128 | 0.928 | 0.987 | 10.9% | 301.2 |
| qwen | uniform | 512 | 3.328 | 3.601 | 24.8% | 333.6 |
| deepseek | wikitext | 1 | 0.181 | 0.198 | 9.2% | 248.3 |
| deepseek | wikitext | 8 | 0.188 | 0.208 | 4.6% | 247.5 |
| deepseek | wikitext | 32 | 0.191 | 0.215 | 3.0% | 267.6 |
| deepseek | wikitext | 128 | 0.455 | 0.480 | 5.1% | 311.2 |
| deepseek | wikitext | 512 | 1.725 | 1.849 | 12.1% | 322.6 |
| deepseek | zipf | 1 | 0.181 | 0.200 | 8.8% | 266.3 |
| deepseek | zipf | 8 | 0.188 | 0.209 | 6.0% | 269.7 |
| deepseek | zipf | 32 | 0.192 | 0.215 | 3.8% | 298.7 |
| deepseek | zipf | 128 | 0.459 | 0.483 | 6.1% | 303.2 |
| deepseek | zipf | 512 | 1.730 | 1.871 | 11.6% | 320.4 |
| deepseek | uniform | 1 | 0.181 | 0.200 | 8.9% | 270.4 |
| deepseek | uniform | 8 | 0.188 | 0.209 | 4.2% | 264.2 |
| deepseek | uniform | 32 | 0.191 | 0.215 | 2.7% | 295.2 |
| deepseek | uniform | 128 | 0.459 | 0.483 | 5.1% | 313.9 |
| deepseek | uniform | 512 | 1.734 | 1.871 | 12.8% | 319.2 |

## 6. CUDA-graph replay (ms, CUDA events around replay)

| model | routing | N | CP | Static-Pad | Dyn-Pad (oracle capacity) | Loop (no-sync) | vs Static-Pad | vs Dyn-Pad | vs Loop | CP eager / graph |
|---|---|---|---|---|---|---|---|---|---|---|
