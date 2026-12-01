# Single MoE FFN layer of two real models (real weights, real routing): CP vs padded cuBLAS vs expert loop

GPU NVIDIA GeForce RTX 2080 SUPER (7.6 GB), torch 2.12.0+cu130 (CUDA 13.0), triton 3.7.0, transformers 5.24.1, safetensors 0.8.0, python 3.13.9, fp32 IEEE (allow_tf32 = False). 6 interleaved rounds x 10 iterations, medians; CUDA events at the stage boundaries. Command: `.venv-moe/bin/python results/block_m_ablation/ablation_block_m_policy.py --out results/block_m_ablation/run2 --tokens 1,8,32,128,512 --rounds 6 --iters 10 --warmup 3 --name table6_policyA --graph-tokens 0`. The kernels' shape is not covered by a record (performance only).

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
| qwen | wikitext | 1 | 1 | 56 | 2.078 | 5.857 | 5.939 | 6.622 | 2.82x | 2.86x | 3.19x |
| qwen | wikitext | 8 | 4 | 39 | 3.576 | 7.492 | 6.037 | 7.424 | 2.10x | 1.69x | 2.08x |
| qwen | wikitext | 32 | 7 | 12 | 6.203 | 6.357 | 7.560 | 7.851 | 1.02x | 1.22x | 1.27x |
| qwen | wikitext | 128 | 19 | 0 | 8.890 | 15.084 | 6.938 | 17.168 | 1.70x | 0.78x | 1.93x |
| qwen | wikitext | 512 | 58 | 0 | 13.451 | 56.690 | 11.695 | 58.197 | 4.21x | 0.87x | 4.33x |
| qwen | zipf | 1 | 1 | 56 | 2.126 | 5.901 | 6.003 | 6.827 | 2.78x | 2.82x | 3.21x |
| qwen | zipf | 8 | 7 | 47 | 2.905 | 7.518 | 7.560 | 7.684 | 2.59x | 2.60x | 2.65x |
| qwen | zipf | 32 | 30 | 42 | 4.304 | 6.376 | 6.435 | 7.896 | 1.48x | 1.50x | 1.83x |
| qwen | zipf | 128 | 119 | 29 | 7.101 | 15.110 | 15.020 | 17.251 | 2.13x | 2.12x | 2.43x |
| qwen | zipf | 512 | 470 | 18 | 13.669 | 56.949 | 56.363 | 58.495 | 4.17x | 4.12x | 4.28x |
| qwen | uniform | 1 | 1 | 56 | 2.103 | 5.891 | 5.980 | 6.821 | 2.80x | 2.84x | 3.24x |
| qwen | uniform | 8 | 3 | 36 | 3.868 | 7.528 | 6.060 | 7.621 | 1.95x | 1.57x | 1.97x |
| qwen | uniform | 32 | 6 | 8 | 6.548 | 6.377 | 7.503 | 7.917 | 0.97x | 1.15x | 1.21x |
| qwen | uniform | 128 | 15 | 0 | 8.478 | 15.155 | 16.541 | 17.372 | 1.79x | 1.95x | 2.05x |
| qwen | uniform | 512 | 46 | 0 | 13.431 | 57.006 | 11.566 | 58.619 | 4.24x | 0.86x | 4.36x |
| deepseek | wikitext | 1 | 1 | 58 | 1.953 | 6.009 | 6.074 | 7.131 | 3.08x | 3.11x | 3.65x |
| deepseek | wikitext | 8 | 4 | 36 | 4.032 | 7.805 | 6.191 | 8.064 | 1.94x | 1.54x | 2.00x |
| deepseek | wikitext | 32 | 9 | 12 | 6.399 | 6.553 | 8.150 | 8.150 | 1.02x | 1.27x | 1.27x |
| deepseek | wikitext | 128 | 27 | 0 | 8.943 | 15.461 | 6.920 | 17.750 | 1.73x | 0.77x | 1.98x |
| deepseek | wikitext | 512 | 92 | 0 | 14.200 | 58.916 | 16.948 | 60.215 | 4.15x | 1.19x | 4.24x |
| deepseek | zipf | 1 | 1 | 58 | 1.991 | 6.009 | 6.090 | 7.356 | 3.02x | 3.06x | 3.69x |
| deepseek | zipf | 8 | 8 | 47 | 3.112 | 7.846 | 7.917 | 8.254 | 2.52x | 2.54x | 2.65x |
| deepseek | zipf | 32 | 31 | 37 | 5.020 | 6.558 | 6.617 | 8.220 | 1.31x | 1.32x | 1.64x |
| deepseek | zipf | 128 | 125 | 22 | 7.501 | 15.551 | 15.559 | 17.871 | 2.07x | 2.07x | 2.38x |
| deepseek | zipf | 512 | 496 | 7 | 14.808 | 59.177 | 58.955 | 60.452 | 4.00x | 3.98x | 4.08x |
| deepseek | uniform | 1 | 1 | 58 | 2.005 | 6.020 | 6.092 | 7.325 | 3.00x | 3.04x | 3.65x |
| deepseek | uniform | 8 | 3 | 32 | 4.395 | 7.812 | 6.185 | 8.200 | 1.78x | 1.41x | 1.87x |
| deepseek | uniform | 32 | 7 | 5 | 6.964 | 6.562 | 7.912 | 8.222 | 0.94x | 1.14x | 1.18x |
| deepseek | uniform | 128 | 22 | 0 | 8.918 | 15.609 | 6.879 | 17.911 | 1.75x | 0.77x | 2.01x |
| deepseek | uniform | 512 | 65 | 0 | 13.533 | 59.408 | 16.677 | 60.728 | 4.39x | 1.23x | 4.49x |

## 4. Stage breakdown, eager (ms, medians)

S2 includes the guard for CP. S3-S5 = gate_proj + up_proj + SwiGLU act + down_proj. S7 = shared expert (+ sigmoid gate for qwen), the same code in every implementation.

| model | routing | N | impl | S1 router | S2 dispatch+guard | S3a gate | S3b up | S4 act | S5 down | S3-S5 | S6 combine | S7 shared | total |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen | wikitext | 1 | CP | 0.136 | 1.078 | 0.209 | 0.109 | 0.007 | 0.130 | 0.454 | 0.003 | 0.401 | 2.078 |
| qwen | wikitext | 1 | Static-Pad | 0.308 | 0.676 | 1.536 | 1.481 | 0.008 | 1.485 | 4.509 | 0.013 | 0.348 | 5.857 |
| qwen | wikitext | 1 | Dyn-Pad | 0.310 | 0.757 | 1.537 | 1.481 | 0.008 | 1.485 | 4.510 | 0.012 | 0.348 | 5.939 |
| qwen | wikitext | 1 | Loop (no-sync) | 0.168 | 0.102 | 1.658 | 1.613 | 0.310 | 1.704 | 5.285 | 0.641 | 0.422 | 6.622 |
| qwen | wikitext | 8 | CP | 0.214 | 1.261 | 0.670 | 0.537 | 0.007 | 0.540 | 1.754 | 0.004 | 0.342 | 3.576 |
| qwen | wikitext | 8 | Static-Pad | 0.326 | 0.707 | 1.970 | 1.885 | 0.025 | 2.240 | 6.119 | 0.012 | 0.344 | 7.492 |
| qwen | wikitext | 8 | Dyn-Pad | 0.323 | 0.780 | 1.559 | 1.498 | 0.013 | 1.502 | 4.572 | 0.012 | 0.344 | 6.037 |
| qwen | wikitext | 8 | Loop (no-sync) | 0.173 | 0.102 | 2.062 | 2.014 | 0.205 | 1.990 | 6.271 | 0.477 | 0.395 | 7.424 |
| qwen | wikitext | 32 | CP | 0.324 | 1.630 | 1.369 | 1.237 | 0.010 | 1.258 | 3.874 | 0.005 | 0.356 | 6.203 |
| qwen | wikitext | 32 | Static-Pad | 0.326 | 0.720 | 1.638 | 1.581 | 0.126 | 1.584 | 4.930 | 0.019 | 0.360 | 6.357 |
| qwen | wikitext | 32 | Dyn-Pad | 0.321 | 0.786 | 1.934 | 1.863 | 0.021 | 2.246 | 6.065 | 0.018 | 0.360 | 7.560 |
| qwen | wikitext | 32 | Loop (no-sync) | 0.184 | 0.110 | 2.306 | 2.254 | 0.248 | 2.238 | 7.046 | 0.157 | 0.356 | 7.851 |
| qwen | wikitext | 128 | CP | 0.346 | 1.954 | 1.952 | 1.803 | 0.035 | 1.843 | 5.634 | 0.013 | 0.926 | 8.890 |
| qwen | wikitext | 128 | Static-Pad | 0.343 | 0.760 | 4.206 | 4.179 | 0.504 | 4.095 | 12.984 | 0.071 | 0.933 | 15.084 |
| qwen | wikitext | 128 | Dyn-Pad | 0.342 | 0.815 | 1.611 | 1.548 | 0.075 | 1.549 | 4.783 | 0.071 | 0.929 | 6.938 |
| qwen | wikitext | 128 | Loop (no-sync) | 0.346 | 0.146 | 5.033 | 4.964 | 0.475 | 4.980 | 15.452 | 0.284 | 0.951 | 17.168 |
| qwen | wikitext | 512 | CP | 0.341 | 1.951 | 2.592 | 2.450 | 0.188 | 2.556 | 7.786 | 0.050 | 3.313 | 13.451 |
| qwen | wikitext | 512 | Static-Pad | 0.341 | 1.284 | 16.579 | 16.549 | 2.016 | 16.354 | 51.498 | 0.276 | 3.337 | 56.690 |
| qwen | wikitext | 512 | Dyn-Pad | 0.333 | 0.868 | 2.245 | 2.241 | 0.227 | 2.134 | 6.848 | 0.276 | 3.381 | 11.695 |
| qwen | wikitext | 512 | Loop (no-sync) | 0.337 | 0.145 | 17.003 | 16.920 | 1.800 | 16.652 | 52.376 | 1.866 | 3.388 | 58.197 |
| qwen | zipf | 1 | CP | 0.151 | 1.105 | 0.207 | 0.109 | 0.007 | 0.135 | 0.458 | 0.003 | 0.405 | 2.126 |
| qwen | zipf | 1 | Static-Pad | 0.319 | 0.700 | 1.548 | 1.481 | 0.007 | 1.484 | 4.521 | 0.012 | 0.348 | 5.901 |
| qwen | zipf | 1 | Dyn-Pad | 0.330 | 0.790 | 1.549 | 1.481 | 0.007 | 1.484 | 4.521 | 0.012 | 0.348 | 6.003 |
| qwen | zipf | 1 | Loop (no-sync) | 0.195 | 0.106 | 1.665 | 1.614 | 0.437 | 1.694 | 5.410 | 0.688 | 0.414 | 6.827 |
| qwen | zipf | 8 | CP | 0.189 | 1.229 | 0.457 | 0.332 | 0.008 | 0.344 | 1.141 | 0.004 | 0.343 | 2.905 |
| qwen | zipf | 8 | Static-Pad | 0.337 | 0.728 | 1.982 | 1.886 | 0.025 | 2.254 | 6.147 | 0.012 | 0.344 | 7.518 |
| qwen | zipf | 8 | Dyn-Pad | 0.330 | 0.807 | 1.955 | 1.864 | 0.021 | 2.217 | 6.056 | 0.012 | 0.344 | 7.560 |
| qwen | zipf | 8 | Loop (no-sync) | 0.205 | 0.107 | 2.073 | 2.016 | 0.206 | 1.993 | 6.287 | 0.682 | 0.396 | 7.684 |
| qwen | zipf | 32 | CP | 0.244 | 1.590 | 0.800 | 0.661 | 0.010 | 0.632 | 2.104 | 0.005 | 0.357 | 4.304 |
| qwen | zipf | 32 | Static-Pad | 0.333 | 0.727 | 1.648 | 1.581 | 0.126 | 1.583 | 4.939 | 0.019 | 0.360 | 6.376 |
| qwen | zipf | 32 | Dyn-Pad | 0.332 | 0.808 | 1.646 | 1.577 | 0.118 | 1.575 | 4.916 | 0.020 | 0.361 | 6.435 |
| qwen | zipf | 32 | Loop (no-sync) | 0.200 | 0.107 | 2.317 | 2.262 | 0.250 | 2.243 | 7.072 | 0.158 | 0.356 | 7.896 |
| qwen | zipf | 128 | CP | 0.341 | 1.934 | 1.443 | 1.307 | 0.036 | 1.098 | 3.884 | 0.012 | 0.927 | 7.101 |
| qwen | zipf | 128 | Static-Pad | 0.337 | 0.754 | 4.223 | 4.187 | 0.505 | 4.102 | 13.017 | 0.072 | 0.934 | 15.110 |
| qwen | zipf | 128 | Dyn-Pad | 0.334 | 0.826 | 4.186 | 4.134 | 0.469 | 4.067 | 12.856 | 0.072 | 0.936 | 15.020 |
| qwen | zipf | 128 | Loop (no-sync) | 0.345 | 0.145 | 5.068 | 4.971 | 0.485 | 4.990 | 15.513 | 0.284 | 0.952 | 17.251 |
| qwen | zipf | 512 | CP | 0.344 | 1.940 | 2.771 | 2.636 | 0.188 | 2.434 | 8.029 | 0.051 | 3.310 | 13.669 |
| qwen | zipf | 512 | Static-Pad | 0.344 | 1.278 | 16.635 | 16.625 | 2.016 | 16.367 | 51.643 | 0.279 | 3.359 | 56.949 |
| qwen | zipf | 512 | Dyn-Pad | 0.335 | 1.318 | 16.467 | 16.474 | 1.850 | 16.216 | 51.007 | 0.279 | 3.359 | 56.363 |
| qwen | zipf | 512 | Loop (no-sync) | 0.348 | 0.144 | 17.137 | 17.028 | 1.798 | 16.765 | 52.727 | 1.866 | 3.409 | 58.495 |
| qwen | uniform | 1 | CP | 0.145 | 1.093 | 0.207 | 0.109 | 0.006 | 0.131 | 0.452 | 0.003 | 0.401 | 2.103 |
| qwen | uniform | 1 | Static-Pad | 0.317 | 0.696 | 1.546 | 1.481 | 0.007 | 1.484 | 4.519 | 0.012 | 0.348 | 5.891 |
| qwen | uniform | 1 | Dyn-Pad | 0.323 | 0.776 | 1.549 | 1.481 | 0.008 | 1.484 | 4.522 | 0.012 | 0.348 | 5.980 |
| qwen | uniform | 1 | Loop (no-sync) | 0.193 | 0.104 | 1.665 | 1.615 | 0.445 | 1.693 | 5.418 | 0.684 | 0.413 | 6.821 |
| qwen | uniform | 8 | CP | 0.237 | 1.307 | 0.743 | 0.606 | 0.008 | 0.614 | 1.970 | 0.004 | 0.344 | 3.868 |
| qwen | uniform | 8 | Static-Pad | 0.333 | 0.722 | 1.987 | 1.888 | 0.025 | 2.225 | 6.124 | 0.012 | 0.345 | 7.528 |
| qwen | uniform | 8 | Dyn-Pad | 0.338 | 0.797 | 1.567 | 1.495 | 0.011 | 1.501 | 4.574 | 0.011 | 0.346 | 6.060 |
| qwen | uniform | 8 | Loop (no-sync) | 0.202 | 0.103 | 2.075 | 2.020 | 0.209 | 1.997 | 6.300 | 0.622 | 0.395 | 7.621 |
| qwen | uniform | 32 | CP | 0.332 | 1.672 | 1.472 | 1.337 | 0.011 | 1.357 | 4.177 | 0.006 | 0.357 | 6.548 |
| qwen | uniform | 32 | Static-Pad | 0.330 | 0.730 | 1.648 | 1.582 | 0.127 | 1.583 | 4.940 | 0.019 | 0.361 | 6.377 |
| qwen | uniform | 32 | Dyn-Pad | 0.335 | 0.807 | 2.028 | 1.894 | 0.018 | 2.034 | 5.974 | 0.020 | 0.360 | 7.503 |
| qwen | uniform | 32 | Loop (no-sync) | 0.206 | 0.106 | 2.323 | 2.269 | 0.252 | 2.247 | 7.091 | 0.159 | 0.356 | 7.917 |
| qwen | uniform | 128 | CP | 0.339 | 1.949 | 1.802 | 1.657 | 0.035 | 1.747 | 5.241 | 0.013 | 0.932 | 8.478 |
| qwen | uniform | 128 | Static-Pad | 0.339 | 0.765 | 4.230 | 4.187 | 0.504 | 4.124 | 13.044 | 0.072 | 0.939 | 15.155 |
| qwen | uniform | 128 | Dyn-Pad | 0.331 | 0.807 | 4.621 | 4.586 | 0.059 | 5.134 | 14.400 | 0.070 | 0.935 | 16.541 |
| qwen | uniform | 128 | Loop (no-sync) | 0.345 | 0.146 | 5.103 | 5.011 | 0.486 | 5.027 | 15.627 | 0.286 | 0.958 | 17.372 |
| qwen | uniform | 512 | CP | 0.327 | 1.936 | 2.620 | 2.431 | 0.188 | 2.545 | 7.784 | 0.050 | 3.330 | 13.431 |
| qwen | uniform | 512 | Static-Pad | 0.332 | 1.271 | 16.678 | 16.672 | 2.015 | 16.408 | 51.773 | 0.276 | 3.362 | 57.006 |
| qwen | uniform | 512 | Dyn-Pad | 0.329 | 0.849 | 2.215 | 2.199 | 0.180 | 2.107 | 6.702 | 0.277 | 3.405 | 11.566 |
| qwen | uniform | 512 | Loop (no-sync) | 0.334 | 0.143 | 17.153 | 17.043 | 1.800 | 16.796 | 52.792 | 1.866 | 3.427 | 58.619 |
| deepseek | wikitext | 1 | CP | 0.131 | 1.062 | 0.256 | 0.161 | 0.006 | 0.155 | 0.579 | 0.003 | 0.181 | 1.953 |
| deepseek | wikitext | 1 | Static-Pad | 0.307 | 0.688 | 1.639 | 1.582 | 0.008 | 1.581 | 4.810 | 0.014 | 0.182 | 6.009 |
| deepseek | wikitext | 1 | Dyn-Pad | 0.309 | 0.756 | 1.642 | 1.583 | 0.008 | 1.581 | 4.813 | 0.014 | 0.182 | 6.074 |
| deepseek | wikitext | 1 | Loop (no-sync) | 0.174 | 0.105 | 1.764 | 1.720 | 0.554 | 1.827 | 5.865 | 0.741 | 0.240 | 7.131 |
| deepseek | wikitext | 8 | CP | 0.248 | 1.294 | 0.857 | 0.716 | 0.008 | 0.720 | 2.301 | 0.004 | 0.187 | 4.032 |
| deepseek | wikitext | 8 | Static-Pad | 0.336 | 0.711 | 2.114 | 1.982 | 0.027 | 2.447 | 6.570 | 0.012 | 0.190 | 7.805 |
| deepseek | wikitext | 8 | Dyn-Pad | 0.324 | 0.779 | 1.661 | 1.598 | 0.014 | 1.608 | 4.881 | 0.012 | 0.189 | 6.191 |
| deepseek | wikitext | 8 | Loop (no-sync) | 0.189 | 0.106 | 2.199 | 2.148 | 0.219 | 2.190 | 6.757 | 0.750 | 0.248 | 8.064 |
| deepseek | wikitext | 32 | CP | 0.332 | 1.635 | 1.482 | 1.341 | 0.012 | 1.389 | 4.226 | 0.006 | 0.191 | 6.399 |
| deepseek | wikitext | 32 | Static-Pad | 0.332 | 0.728 | 1.748 | 1.687 | 0.134 | 1.705 | 5.273 | 0.025 | 0.195 | 6.553 |
| deepseek | wikitext | 32 | Dyn-Pad | 0.330 | 0.792 | 2.152 | 2.043 | 0.034 | 2.575 | 6.804 | 0.025 | 0.195 | 8.150 |
| deepseek | wikitext | 32 | Loop (no-sync) | 0.179 | 0.104 | 2.452 | 2.405 | 0.264 | 2.386 | 7.507 | 0.167 | 0.191 | 8.150 |
| deepseek | wikitext | 128 | CP | 0.346 | 1.968 | 2.081 | 1.941 | 0.070 | 2.044 | 6.137 | 0.018 | 0.459 | 8.943 |
| deepseek | wikitext | 128 | Static-Pad | 0.334 | 0.778 | 4.448 | 4.444 | 0.537 | 4.373 | 13.801 | 0.101 | 0.462 | 15.461 |
| deepseek | wikitext | 128 | Dyn-Pad | 0.333 | 0.796 | 1.738 | 1.674 | 0.113 | 1.695 | 5.220 | 0.100 | 0.462 | 6.920 |
| deepseek | wikitext | 128 | Loop (no-sync) | 0.344 | 0.145 | 5.362 | 5.297 | 0.516 | 5.315 | 16.489 | 0.303 | 0.472 | 17.750 |
| deepseek | wikitext | 512 | CP | 0.341 | 1.996 | 3.325 | 3.122 | 0.284 | 3.329 | 10.059 | 0.071 | 1.729 | 14.200 |
| deepseek | wikitext | 512 | Static-Pad | 0.333 | 1.384 | 17.770 | 17.737 | 2.153 | 17.443 | 55.104 | 0.402 | 1.764 | 58.916 |
| deepseek | wikitext | 512 | Dyn-Pad | 0.336 | 0.980 | 4.382 | 4.381 | 0.385 | 4.307 | 13.456 | 0.402 | 1.765 | 16.948 |
| deepseek | wikitext | 512 | Loop (no-sync) | 0.337 | 0.141 | 18.207 | 18.055 | 1.920 | 17.764 | 55.945 | 1.990 | 1.778 | 60.215 |
| deepseek | zipf | 1 | CP | 0.144 | 1.080 | 0.255 | 0.161 | 0.006 | 0.155 | 0.577 | 0.003 | 0.181 | 1.991 |
| deepseek | zipf | 1 | Static-Pad | 0.313 | 0.678 | 1.648 | 1.582 | 0.008 | 1.581 | 4.818 | 0.014 | 0.182 | 6.009 |
| deepseek | zipf | 1 | Dyn-Pad | 0.310 | 0.762 | 1.650 | 1.582 | 0.008 | 1.581 | 4.821 | 0.014 | 0.182 | 6.090 |
| deepseek | zipf | 1 | Loop (no-sync) | 0.195 | 0.106 | 1.773 | 1.721 | 0.673 | 1.832 | 5.999 | 0.819 | 0.241 | 7.356 |
| deepseek | zipf | 8 | CP | 0.197 | 1.244 | 0.574 | 0.450 | 0.008 | 0.450 | 1.481 | 0.004 | 0.187 | 3.112 |
| deepseek | zipf | 8 | Static-Pad | 0.323 | 0.707 | 2.121 | 1.997 | 0.027 | 2.433 | 6.579 | 0.012 | 0.190 | 7.846 |
| deepseek | zipf | 8 | Dyn-Pad | 0.327 | 0.781 | 2.129 | 1.977 | 0.027 | 2.469 | 6.602 | 0.012 | 0.190 | 7.917 |
| deepseek | zipf | 8 | Loop (no-sync) | 0.208 | 0.107 | 2.211 | 2.151 | 0.294 | 2.215 | 6.872 | 0.795 | 0.252 | 8.254 |
| deepseek | zipf | 32 | CP | 0.296 | 1.669 | 1.075 | 0.924 | 0.012 | 0.856 | 2.868 | 0.006 | 0.192 | 5.020 |
| deepseek | zipf | 32 | Static-Pad | 0.326 | 0.719 | 1.758 | 1.688 | 0.134 | 1.706 | 5.285 | 0.025 | 0.195 | 6.558 |
| deepseek | zipf | 32 | Dyn-Pad | 0.324 | 0.792 | 1.756 | 1.685 | 0.130 | 1.706 | 5.278 | 0.025 | 0.195 | 6.617 |
| deepseek | zipf | 32 | Loop (no-sync) | 0.205 | 0.109 | 2.469 | 2.412 | 0.266 | 2.390 | 7.536 | 0.168 | 0.191 | 8.220 |
| deepseek | zipf | 128 | CP | 0.330 | 1.946 | 1.649 | 1.503 | 0.073 | 1.515 | 4.741 | 0.020 | 0.462 | 7.501 |
| deepseek | zipf | 128 | Static-Pad | 0.329 | 0.776 | 4.485 | 4.472 | 0.537 | 4.391 | 13.885 | 0.101 | 0.465 | 15.551 |
| deepseek | zipf | 128 | Dyn-Pad | 0.329 | 0.843 | 4.465 | 4.439 | 0.524 | 4.386 | 13.815 | 0.101 | 0.464 | 15.559 |
| deepseek | zipf | 128 | Loop (no-sync) | 0.336 | 0.142 | 5.427 | 5.337 | 0.517 | 5.352 | 16.633 | 0.304 | 0.475 | 17.871 |
| deepseek | zipf | 512 | CP | 0.334 | 1.973 | 3.543 | 3.397 | 0.285 | 3.453 | 10.678 | 0.071 | 1.737 | 14.808 |
| deepseek | zipf | 512 | Static-Pad | 0.335 | 1.391 | 17.806 | 17.787 | 2.151 | 17.560 | 55.304 | 0.405 | 1.776 | 59.177 |
| deepseek | zipf | 512 | Dyn-Pad | 0.326 | 1.443 | 17.774 | 17.705 | 2.083 | 17.492 | 55.054 | 0.405 | 1.775 | 58.955 |
| deepseek | zipf | 512 | Loop (no-sync) | 0.335 | 0.140 | 18.242 | 18.146 | 1.920 | 17.893 | 56.201 | 1.991 | 1.793 | 60.452 |
| deepseek | uniform | 1 | CP | 0.148 | 1.092 | 0.258 | 0.162 | 0.006 | 0.155 | 0.580 | 0.003 | 0.182 | 2.005 |
| deepseek | uniform | 1 | Static-Pad | 0.310 | 0.693 | 1.648 | 1.582 | 0.008 | 1.581 | 4.819 | 0.014 | 0.182 | 6.020 |
| deepseek | uniform | 1 | Dyn-Pad | 0.313 | 0.761 | 1.649 | 1.583 | 0.008 | 1.581 | 4.820 | 0.014 | 0.182 | 6.092 |
| deepseek | uniform | 1 | Loop (no-sync) | 0.191 | 0.106 | 1.773 | 1.722 | 0.661 | 1.833 | 5.989 | 0.800 | 0.242 | 7.325 |
| deepseek | uniform | 8 | CP | 0.277 | 1.343 | 0.946 | 0.815 | 0.008 | 0.821 | 2.590 | 0.004 | 0.188 | 4.395 |
| deepseek | uniform | 8 | Static-Pad | 0.327 | 0.711 | 2.125 | 1.997 | 0.027 | 2.432 | 6.582 | 0.012 | 0.190 | 7.812 |
| deepseek | uniform | 8 | Dyn-Pad | 0.321 | 0.779 | 1.669 | 1.597 | 0.011 | 1.606 | 4.883 | 0.012 | 0.190 | 6.185 |
| deepseek | uniform | 8 | Loop (no-sync) | 0.206 | 0.105 | 2.214 | 2.154 | 0.254 | 2.215 | 6.837 | 0.795 | 0.251 | 8.200 |
| deepseek | uniform | 32 | CP | 0.333 | 1.669 | 1.665 | 1.520 | 0.012 | 1.563 | 4.760 | 0.007 | 0.192 | 6.964 |
| deepseek | uniform | 32 | Static-Pad | 0.336 | 0.718 | 1.758 | 1.688 | 0.134 | 1.706 | 5.286 | 0.025 | 0.195 | 6.562 |
| deepseek | uniform | 32 | Dyn-Pad | 0.328 | 0.789 | 2.105 | 1.984 | 0.023 | 2.465 | 6.577 | 0.024 | 0.195 | 7.912 |
| deepseek | uniform | 32 | Loop (no-sync) | 0.199 | 0.105 | 2.474 | 2.419 | 0.267 | 2.394 | 7.555 | 0.169 | 0.191 | 8.222 |
| deepseek | uniform | 128 | CP | 0.342 | 1.988 | 2.057 | 1.913 | 0.071 | 2.061 | 6.101 | 0.019 | 0.462 | 8.918 |
| deepseek | uniform | 128 | Static-Pad | 0.338 | 0.786 | 4.497 | 4.475 | 0.537 | 4.406 | 13.915 | 0.101 | 0.465 | 15.609 |
| deepseek | uniform | 128 | Dyn-Pad | 0.334 | 0.814 | 1.733 | 1.663 | 0.092 | 1.681 | 5.169 | 0.100 | 0.465 | 6.879 |
| deepseek | uniform | 128 | Loop (no-sync) | 0.343 | 0.142 | 5.431 | 5.339 | 0.518 | 5.360 | 16.648 | 0.304 | 0.476 | 17.911 |
| deepseek | uniform | 512 | CP | 0.334 | 1.980 | 3.044 | 2.845 | 0.282 | 3.248 | 9.421 | 0.071 | 1.748 | 13.533 |
| deepseek | uniform | 512 | Static-Pad | 0.340 | 1.392 | 17.896 | 17.890 | 2.152 | 17.569 | 55.507 | 0.403 | 1.777 | 59.408 |
| deepseek | uniform | 512 | Dyn-Pad | 0.332 | 0.951 | 4.327 | 4.317 | 0.272 | 4.275 | 13.191 | 0.403 | 1.778 | 16.677 |
| deepseek | uniform | 512 | Loop (no-sync) | 0.337 | 0.142 | 18.380 | 18.220 | 1.920 | 17.925 | 56.444 | 1.990 | 1.793 | 60.728 |

## 5. Shared expert (+ gate) latency

in-layer = stage S7 of CP; isolated = the shared expert alone between two CUDA events; guard = CP's deferred guard alone.

| model | routing | N | S7 in-layer (ms) | isolated (ms) | share of CP total | CP guard (us) |
|---|---|---|---|---|---|---|
| qwen | wikitext | 1 | 0.401 | 0.367 | 19.3% | 250.1 |
| qwen | wikitext | 8 | 0.342 | 0.363 | 9.6% | 245.6 |
| qwen | wikitext | 32 | 0.356 | 0.377 | 5.7% | 285.1 |
| qwen | wikitext | 128 | 0.926 | 0.968 | 10.4% | 302.5 |
| qwen | wikitext | 512 | 3.313 | 3.572 | 24.6% | 301.3 |
| qwen | zipf | 1 | 0.405 | 0.369 | 19.1% | 251.5 |
| qwen | zipf | 8 | 0.343 | 0.364 | 11.8% | 250.9 |
| qwen | zipf | 32 | 0.357 | 0.379 | 8.3% | 280.6 |
| qwen | zipf | 128 | 0.927 | 0.973 | 13.1% | 302.6 |
| qwen | zipf | 512 | 3.310 | 3.599 | 24.2% | 289.2 |
| qwen | uniform | 1 | 0.401 | 0.369 | 19.1% | 249.6 |
| qwen | uniform | 8 | 0.344 | 0.364 | 8.9% | 251.4 |
| qwen | uniform | 32 | 0.357 | 0.379 | 5.5% | 274.2 |
| qwen | uniform | 128 | 0.932 | 0.971 | 11.0% | 299.0 |
| qwen | uniform | 512 | 3.330 | 3.606 | 24.8% | 296.1 |
| deepseek | wikitext | 1 | 0.181 | 0.199 | 9.3% | 246.0 |
| deepseek | wikitext | 8 | 0.187 | 0.208 | 4.6% | 235.0 |
| deepseek | wikitext | 32 | 0.191 | 0.215 | 3.0% | 270.0 |
| deepseek | wikitext | 128 | 0.459 | 0.483 | 5.1% | 291.2 |
| deepseek | wikitext | 512 | 1.729 | 1.849 | 12.2% | 308.5 |
| deepseek | zipf | 1 | 0.181 | 0.199 | 9.1% | 259.4 |
| deepseek | zipf | 8 | 0.187 | 0.209 | 6.0% | 256.1 |
| deepseek | zipf | 32 | 0.192 | 0.215 | 3.8% | 292.4 |
| deepseek | zipf | 128 | 0.462 | 0.486 | 6.2% | 306.0 |
| deepseek | zipf | 512 | 1.737 | 1.869 | 11.7% | 307.6 |
| deepseek | uniform | 1 | 0.182 | 0.200 | 9.1% | 260.4 |
| deepseek | uniform | 8 | 0.188 | 0.209 | 4.3% | 255.9 |
| deepseek | uniform | 32 | 0.192 | 0.215 | 2.8% | 288.9 |
| deepseek | uniform | 128 | 0.462 | 0.486 | 5.2% | 296.6 |
| deepseek | uniform | 512 | 1.748 | 1.879 | 12.9% | 303.7 |

## 6. CUDA-graph replay (ms, CUDA events around replay)

| model | routing | N | CP | Static-Pad | Dyn-Pad (oracle capacity) | Loop (no-sync) | vs Static-Pad | vs Dyn-Pad | vs Loop | CP eager / graph |
|---|---|---|---|---|---|---|---|---|---|---|
