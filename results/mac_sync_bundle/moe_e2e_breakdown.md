# Single-layer MoE end to end: CP padding-free vs padded batched cuBLAS vs expert loops

GPU NVIDIA GeForce RTX 2080 SUPER (7.6 GB), torch 2.12.0+cu130 (CUDA 13.0), triton 3.7.0, python 3.13.9, fp32 IEEE. E = 64, top_k = 6; configs: large: d_model = 2048, d_ff = 1408 (gate|up width 2816); small: d_model = 1024, d_ff = 1024 (gate|up width 2048). 6 interleaved rounds x 10 iterations, medians; CUDA events at the stage boundaries. Zipf s = 1.2. The kernels' shape is not covered by a record (performance only).

Host syncs (device-to-host readbacks that decide the launches): ours_nosync = 0, B_static = 0, B_dynamic = 1, A_nosync = 0, ours = 2, ours_ng = 2, A_oracle_host_sync = 1 (ours/ours_ng: one per grouped-GEMM call; more calls when an expert has more than 128 rows). Only the implementations with 0 can be captured in a CUDA graph as written.

## 1. Correctness against the float64 reference (same routing)

PASS = allclose(rtol 1e-4, atol 1e-4 * max|ref|). Worst over the implementations of each row: eager = 7 implementations; graph = the replayed output of 4 captured graphs.

| config | routing | N | top-k flips vs f64 | eager max abs err | eager rel Frobenius | graph max abs err | deferred guard flag | verdict |
|---|---|---|---|---|---|---|---|---|
| large | zipf | 1 | 0 | 1.25e-06 | 1.39e-06 | 1.25e-06 | clear | PASS |
| large | zipf | 8 | 0 | 2.08e-06 | 1.39e-06 | 2.08e-06 | clear | PASS |
| large | zipf | 32 | 0 | 4.16e-06 | 1.38e-06 | 4.16e-06 | clear | PASS |
| large | zipf | 128 | 0 | 3.90e-06 | 1.40e-06 | - | clear | PASS |
| large | zipf | 512 | 0 | 4.02e-06 | 1.42e-06 | - | clear | PASS |
| large | uniform | 1 | 0 | 1.21e-06 | 1.50e-06 | 1.21e-06 | clear | PASS |
| large | uniform | 8 | 0 | 1.94e-06 | 1.44e-06 | 1.94e-06 | clear | PASS |
| large | uniform | 32 | 0 | 1.86e-06 | 1.42e-06 | 1.84e-06 | clear | PASS |
| large | uniform | 128 | 0 | 2.03e-06 | 1.41e-06 | - | clear | PASS |
| large | uniform | 512 | 0 | 2.86e-06 | 1.42e-06 | - | clear | PASS |
| small | zipf | 1 | 0 | 1.13e-06 | 1.07e-06 | 1.13e-06 | clear | PASS |
| small | zipf | 8 | 0 | 1.53e-06 | 1.06e-06 | 1.53e-06 | clear | PASS |
| small | zipf | 32 | 0 | 2.19e-06 | 1.06e-06 | 2.19e-06 | clear | PASS |
| small | zipf | 128 | 0 | 2.31e-06 | 1.04e-06 | - | clear | PASS |
| small | zipf | 512 | 0 | 2.81e-06 | 1.06e-06 | - | clear | PASS |
| small | uniform | 1 | 0 | 8.49e-07 | 9.89e-07 | 8.49e-07 | clear | PASS |
| small | uniform | 8 | 0 | 1.35e-06 | 1.07e-06 | 1.35e-06 | clear | PASS |
| small | uniform | 32 | 0 | 1.61e-06 | 1.06e-06 | 1.61e-06 | clear | PASS |
| small | uniform | 128 | 0 | 1.83e-06 | 1.05e-06 | - | clear | PASS |
| small | uniform | 512 | 0 | 2.00e-06 | 1.07e-06 | - | clear | PASS |

**PASS: 188/188 runs** (eager and graph replay), largest max abs err 4.16e-06, largest relative Frobenius err 1.50e-06, 0 top-k flips.

## 2. End-to-end latency, eager (ms, CUDA-event total of the six stages)

Main comparison: the implementations without a host sync, and B_dynamic (1 sync). Reference columns: the generator's own dispatcher with guards (host syncs) and the host-sync oracle loop. Speedup = baseline / ours_nosync.

| config | routing | N | max M_p | empty | ours_nosync | B_static | B_dynamic | A_nosync | vs B_static | vs B_dynamic | vs A_nosync | ref: ours (dispatcher) | ref: A_oracle_host_sync |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| large | zipf | 1 | 1 | 58 | 2.101 | 6.088 | 6.187 | 7.149 | 2.90x | 2.94x | 3.40x | 1.720 | 1.068 |
| large | zipf | 8 | 8 | 50 | 2.984 | 9.619 | 9.735 | 8.208 | 3.22x | 3.26x | 2.75x | 2.613 | 1.941 |
| large | zipf | 32 | 30 | 41 | 4.547 | 6.615 | 6.692 | 8.089 | 1.45x | 1.47x | 1.78x | 4.016 | 2.949 |
| large | zipf | 128 | 124 | 22 | 7.395 | 15.407 | 15.419 | 16.759 | 2.08x | 2.09x | 2.27x | 7.000 | 5.617 |
| large | zipf | 512 | 500 | 10 | 12.950 | 58.286 | 58.145 | 60.965 | 4.50x | 4.49x | 4.71x | 15.478 | 10.508 |
| large | uniform | 1 | 1 | 58 | 2.131 | 6.083 | 6.190 | 7.343 | 2.85x | 2.90x | 3.45x | 1.729 | 1.093 |
| large | uniform | 8 | 3 | 32 | 4.616 | 9.685 | 6.309 | 8.387 | 2.10x | 1.37x | 1.82x | 4.418 | 3.672 |
| large | uniform | 32 | 7 | 5 | 7.155 | 6.630 | 9.777 | 8.222 | 0.93x | 1.37x | 1.15x | 6.950 | 6.109 |
| large | uniform | 128 | 22 | 0 | 8.806 | 15.512 | 6.694 | 16.915 | 1.76x | 0.76x | 1.92x | 8.540 | 7.656 |
| large | uniform | 512 | 65 | 0 | 11.915 | 58.680 | 15.173 | 61.431 | 4.92x | 1.27x | 5.16x | 11.947 | 10.474 |
| small | zipf | 1 | 1 | 58 | 1.950 | 2.889 | 2.982 | 7.301 | 1.48x | 1.53x | 3.74x | 1.580 | 1.054 |
| small | zipf | 8 | 8 | 49 | 2.106 | 3.389 | 3.468 | 8.145 | 1.61x | 1.65x | 3.87x | 1.694 | 1.899 |
| small | zipf | 32 | 32 | 33 | 3.326 | 3.488 | 3.599 | 7.738 | 1.05x | 1.08x | 2.33x | 2.962 | 3.035 |
| small | zipf | 128 | 126 | 23 | 4.431 | 6.697 | 6.772 | 7.926 | 1.51x | 1.53x | 1.79x | 3.814 | 3.847 |
| small | zipf | 512 | 498 | 12 | 6.589 | 22.676 | 22.656 | 23.806 | 3.44x | 3.44x | 3.61x | 8.106 | 4.831 |
| small | uniform | 1 | 1 | 58 | 1.964 | 2.866 | 2.968 | 7.256 | 1.46x | 1.51x | 3.70x | 1.587 | 1.053 |
| small | uniform | 8 | 4 | 30 | 2.786 | 3.416 | 3.063 | 8.125 | 1.23x | 1.10x | 2.92x | 2.417 | 3.065 |
| small | uniform | 32 | 8 | 1 | 4.156 | 3.499 | 3.534 | 7.776 | 0.84x | 0.85x | 1.87x | 3.623 | 5.140 |
| small | uniform | 128 | 20 | 0 | 4.948 | 6.690 | 3.548 | 7.928 | 1.35x | 0.72x | 1.60x | 4.653 | 5.608 |
| small | uniform | 512 | 62 | 0 | 6.175 | 22.688 | 4.407 | 23.870 | 3.67x | 0.71x | 3.87x | 5.553 | 5.657 |

**large**: ours_nosync is faster than B_static in 9/10 (range 0.93x to 4.92x); B_dynamic in 9/10 (range 0.76x to 4.49x); A_nosync in 10/10 (range 1.15x to 5.16x); A_oracle_host_sync in 0/10 (range 0.51x to 0.88x);

**small**: ours_nosync is faster than B_static in 9/10 (range 0.84x to 3.67x); B_dynamic in 7/10 (range 0.71x to 3.44x); A_nosync in 10/10 (range 1.60x to 3.87x); A_oracle_host_sync in 3/10 (range 0.54x to 1.24x);

## 3. CUDA graph replay (ms per replay of the whole layer)

Each implementation captured once with torch.cuda.graph on a static input buffer and replayed; the replayed output is checked against float64. B_dynamic is captured with the capacity of this routing (an oracle: its capacity is data-dependent, so a real deployment needs the readback or one graph per capacity). eager = the same implementation in section 2.

| config | routing | N | ours_nosync eager | ours_nosync graph | B_static graph | B_dynamic graph (oracle cap) | A_nosync graph | graph: vs B_static | vs B_dynamic | vs A_nosync | ours graph gain over eager |
|---|---|---|---|---|---|---|---|---|---|---|---|
| large | zipf | 1 | 2.101 | 0.589 | 4.850 | 4.850 | 5.997 | 8.23x | 8.23x | 10.17x | 3.56x |
| large | zipf | 8 | 2.984 | 1.247 | 8.332 | 8.362 | 6.599 | 6.68x | 6.71x | 5.29x | 2.39x |
| large | zipf | 32 | 4.547 | 2.346 | 5.391 | 5.371 | 6.871 | 2.30x | 2.29x | 2.93x | 1.94x |
| large | uniform | 1 | 2.131 | 0.590 | 4.850 | 4.851 | 6.016 | 8.22x | 8.22x | 10.20x | 3.61x |
| large | uniform | 8 | 4.616 | 2.602 | 8.335 | 4.917 | 6.609 | 3.20x | 1.89x | 2.54x | 1.77x |
| large | uniform | 32 | 7.155 | 4.831 | 5.393 | 8.421 | 6.864 | 1.12x | 1.74x | 1.42x | 1.48x |
| small | zipf | 1 | 1.950 | 0.297 | 1.839 | 1.839 | 2.271 | 6.19x | 6.20x | 7.65x | 6.57x |
| small | zipf | 8 | 2.106 | 0.580 | 2.210 | 2.206 | 3.275 | 3.81x | 3.81x | 5.65x | 3.63x |
| small | zipf | 32 | 3.326 | 1.327 | 2.341 | 2.344 | 4.059 | 1.76x | 1.77x | 3.06x | 2.51x |
| small | uniform | 1 | 1.964 | 0.298 | 1.837 | 1.840 | 2.340 | 6.16x | 6.17x | 7.85x | 6.59x |
| small | uniform | 8 | 2.786 | 1.093 | 2.211 | 1.877 | 3.282 | 2.02x | 1.72x | 3.00x | 2.55x |
| small | uniform | 32 | 4.156 | 2.007 | 2.343 | 2.251 | 4.067 | 1.17x | 1.12x | 2.03x | 2.07x |

## 4. Run-time guard, measured directly (us; CUDA-event span / host clock, medians)

ours: the generated module's check_disjoint + id-range readback + check_token_ids with the arguments of both grouped GEMMs (all calls). ours_nosync: the deferred guard (host pointer check + one device flag; no readback). Share = guard / that implementation's end-to-end total.

| config | routing | N | dispatcher calls | ours guard event us | host us | share of ours % | ours_nosync guard event us | host us | share of ours_nosync % |
|---|---|---|---|---|---|---|---|---|---|
| large | zipf | 1 | 2 | 176 | 202 | 10.2 | 273 | 312 | 13.0 |
| large | zipf | 8 | 2 | 182 | 209 | 7.0 | 294 | 335 | 9.9 |
| large | zipf | 32 | 2 | 181 | 208 | 4.5 | 323 | 375 | 7.1 |
| large | zipf | 128 | 2 | 194 | 222 | 2.8 | 344 | 406 | 4.7 |
| large | zipf | 512 | 8 | 654 | 710 | 4.2 | 343 | 403 | 2.6 |
| large | uniform | 1 | 2 | 188 | 215 | 10.9 | 295 | 340 | 13.8 |
| large | uniform | 8 | 2 | 186 | 214 | 4.2 | 294 | 339 | 6.4 |
| large | uniform | 32 | 2 | 187 | 215 | 2.7 | 322 | 376 | 4.5 |
| large | uniform | 128 | 2 | 193 | 221 | 2.3 | 346 | 407 | 3.9 |
| large | uniform | 512 | 2 | 209 | 245 | 1.8 | 342 | 402 | 2.9 |
| small | zipf | 1 | 2 | 184 | 210 | 11.6 | 285 | 325 | 14.6 |
| small | zipf | 8 | 2 | 188 | 215 | 11.1 | 290 | 332 | 13.8 |
| small | zipf | 32 | 2 | 192 | 220 | 6.5 | 329 | 384 | 9.9 |
| small | zipf | 128 | 2 | 191 | 217 | 5.0 | 346 | 406 | 7.8 |
| small | zipf | 512 | 8 | 666 | 721 | 8.2 | 352 | 413 | 5.3 |
| small | uniform | 1 | 2 | 186 | 211 | 11.7 | 285 | 324 | 14.5 |
| small | uniform | 8 | 2 | 187 | 213 | 7.7 | 282 | 320 | 10.1 |
| small | uniform | 32 | 2 | 188 | 216 | 5.2 | 328 | 378 | 7.9 |
| small | uniform | 128 | 2 | 191 | 219 | 4.1 | 340 | 399 | 6.9 |
| small | uniform | 512 | 2 | 200 | 230 | 3.6 | 346 | 408 | 5.6 |

## 5. Stage breakdown, eager (ms)

| config | routing | N | impl | S1 router | S2 dispatch | S3 gate&up | S4 SwiGLU | S5 down | S6 combine | total |
|---|---|---|---|---|---|---|---|---|---|---|
| large | zipf | 1 | ours_nosync | 0.229 | 1.261 | 0.443 | 0.008 | 0.155 | 0.003 | 2.101 |
| large | zipf | 1 | B_static | 0.411 | 0.824 | 3.250 | 0.008 | 1.581 | 0.014 | 6.088 |
| large | zipf | 1 | B_dynamic | 0.407 | 0.917 | 3.250 | 0.008 | 1.581 | 0.014 | 6.187 |
| large | zipf | 1 | A_nosync | 0.279 | 0.131 | 3.984 | 0.211 | 1.720 | 0.820 | 7.149 |
| large | zipf | 1 | ours | 0.224 | 0.468 | 0.672 | 0.006 | 0.350 | 0.003 | 1.720 |
| large | zipf | 1 | ours_ng | 0.215 | 0.452 | 0.597 | 0.006 | 0.322 | 0.003 | 1.600 |
| large | zipf | 1 | A_oracle_host_sync | 0.135 | 0.314 | 0.430 | 0.006 | 0.162 | 0.020 | 1.068 |
| large | zipf | 8 | ours_nosync | 0.282 | 1.433 | 0.886 | 0.008 | 0.370 | 0.004 | 2.984 |
| large | zipf | 8 | B_static | 0.427 | 0.852 | 5.895 | 0.036 | 2.398 | 0.012 | 9.619 |
| large | zipf | 8 | B_dynamic | 0.427 | 0.950 | 5.911 | 0.036 | 2.398 | 0.012 | 9.735 |
| large | zipf | 8 | A_nosync | 0.295 | 0.131 | 4.018 | 0.488 | 2.296 | 0.983 | 8.208 |
| large | zipf | 8 | ours | 0.268 | 0.553 | 1.163 | 0.007 | 0.612 | 0.004 | 2.613 |
| large | zipf | 8 | ours_ng | 0.270 | 0.541 | 1.077 | 0.007 | 0.586 | 0.004 | 2.481 |
| large | zipf | 8 | A_oracle_host_sync | 0.191 | 0.445 | 0.882 | 0.007 | 0.404 | 0.010 | 1.941 |
| large | zipf | 32 | ours_nosync | 0.381 | 1.869 | 1.518 | 0.014 | 0.754 | 0.006 | 4.547 |
| large | zipf | 32 | B_static | 0.426 | 0.857 | 3.456 | 0.136 | 1.706 | 0.025 | 6.615 |
| large | zipf | 32 | B_dynamic | 0.425 | 0.956 | 3.447 | 0.128 | 1.703 | 0.025 | 6.692 |
| large | zipf | 32 | A_nosync | 0.302 | 0.135 | 3.947 | 0.568 | 2.551 | 0.578 | 8.089 |
| large | zipf | 32 | ours | 0.283 | 0.571 | 1.981 | 0.012 | 1.163 | 0.006 | 4.016 |
| large | zipf | 32 | ours_ng | 0.280 | 0.563 | 1.892 | 0.012 | 1.074 | 0.006 | 3.823 |
| large | zipf | 32 | A_oracle_host_sync | 0.210 | 0.515 | 1.468 | 0.012 | 0.723 | 0.018 | 2.949 |
| large | zipf | 128 | ours_nosync | 0.451 | 2.211 | 3.121 | 0.074 | 1.512 | 0.020 | 7.395 |
| large | zipf | 128 | B_static | 0.439 | 0.889 | 9.031 | 0.534 | 4.412 | 0.101 | 15.407 |
| large | zipf | 128 | B_dynamic | 0.436 | 0.978 | 9.000 | 0.517 | 4.396 | 0.101 | 15.419 |
| large | zipf | 128 | A_nosync | 0.446 | 0.177 | 9.901 | 0.562 | 5.361 | 0.304 | 16.759 |
| large | zipf | 128 | ours | 0.309 | 0.607 | 3.923 | 0.053 | 2.076 | 0.020 | 7.000 |
| large | zipf | 128 | ours_ng | 0.309 | 0.597 | 3.811 | 0.053 | 2.035 | 0.020 | 6.826 |
| large | zipf | 128 | A_oracle_host_sync | 0.335 | 0.602 | 3.062 | 0.052 | 1.489 | 0.068 | 5.617 |
| large | zipf | 512 | ours_nosync | 0.445 | 2.223 | 6.632 | 0.285 | 3.291 | 0.072 | 12.950 |
| large | zipf | 512 | B_static | 0.441 | 1.504 | 36.143 | 2.120 | 17.702 | 0.405 | 58.286 |
| large | zipf | 512 | B_dynamic | 0.432 | 1.584 | 36.010 | 2.070 | 17.664 | 0.404 | 58.145 |
| large | zipf | 512 | A_nosync | 0.442 | 0.174 | 37.638 | 2.419 | 18.274 | 1.990 | 60.965 |
| large | zipf | 512 | ours | 0.280 | 0.866 | 9.020 | 0.224 | 4.948 | 0.132 | 15.478 |
| large | zipf | 512 | ours_ng | 0.284 | 0.863 | 8.760 | 0.235 | 4.800 | 0.130 | 15.087 |
| large | zipf | 512 | A_oracle_host_sync | 0.420 | 0.644 | 5.920 | 0.203 | 3.011 | 0.285 | 10.508 |
| large | uniform | 1 | ours_nosync | 0.230 | 1.293 | 0.445 | 0.007 | 0.155 | 0.003 | 2.131 |
| large | uniform | 1 | B_static | 0.402 | 0.827 | 3.250 | 0.008 | 1.581 | 0.013 | 6.083 |
| large | uniform | 1 | B_dynamic | 0.410 | 0.925 | 3.249 | 0.008 | 1.581 | 0.013 | 6.190 |
| large | uniform | 1 | A_nosync | 0.292 | 0.135 | 4.010 | 0.214 | 1.724 | 0.957 | 7.343 |
| large | uniform | 1 | ours | 0.219 | 0.472 | 0.680 | 0.006 | 0.351 | 0.003 | 1.729 |
| large | uniform | 1 | ours_ng | 0.214 | 0.455 | 0.604 | 0.006 | 0.325 | 0.003 | 1.615 |
| large | uniform | 1 | A_oracle_host_sync | 0.142 | 0.325 | 0.428 | 0.006 | 0.162 | 0.030 | 1.093 |
| large | uniform | 8 | ours_nosync | 0.404 | 1.588 | 1.781 | 0.009 | 0.821 | 0.004 | 4.616 |
| large | uniform | 8 | B_static | 0.423 | 0.862 | 5.918 | 0.036 | 2.424 | 0.012 | 9.685 |
| large | uniform | 8 | B_dynamic | 0.428 | 0.957 | 3.288 | 0.012 | 1.606 | 0.012 | 6.309 |
| large | uniform | 8 | A_nosync | 0.306 | 0.137 | 4.028 | 0.612 | 2.306 | 0.989 | 8.387 |
| large | uniform | 8 | ours | 0.318 | 0.648 | 2.161 | 0.007 | 1.285 | 0.004 | 4.418 |
| large | uniform | 8 | ours_ng | 0.318 | 0.643 | 2.069 | 0.007 | 1.240 | 0.004 | 4.280 |
| large | uniform | 8 | A_oracle_host_sync | 0.247 | 0.540 | 1.976 | 0.007 | 0.892 | 0.010 | 3.672 |
| large | uniform | 32 | ours_nosync | 0.442 | 1.923 | 3.204 | 0.014 | 1.564 | 0.006 | 7.155 |
| large | uniform | 32 | B_static | 0.432 | 0.874 | 3.458 | 0.136 | 1.707 | 0.025 | 6.630 |
| large | uniform | 32 | B_dynamic | 0.436 | 0.961 | 5.921 | 0.030 | 2.403 | 0.024 | 9.777 |
| large | uniform | 32 | A_nosync | 0.303 | 0.136 | 3.954 | 0.642 | 2.559 | 0.625 | 8.222 |
| large | uniform | 32 | ours | 0.382 | 0.693 | 3.626 | 0.012 | 2.226 | 0.006 | 6.950 |
| large | uniform | 32 | ours_ng | 0.385 | 0.688 | 3.546 | 0.011 | 2.196 | 0.006 | 6.845 |
| large | uniform | 32 | A_oracle_host_sync | 0.330 | 0.606 | 3.430 | 0.011 | 1.712 | 0.018 | 6.109 |
| large | uniform | 128 | ours_nosync | 0.442 | 2.223 | 3.986 | 0.073 | 2.056 | 0.018 | 8.806 |
| large | uniform | 128 | B_static | 0.440 | 0.895 | 9.100 | 0.533 | 4.450 | 0.101 | 15.512 |
| large | uniform | 128 | B_dynamic | 0.437 | 0.968 | 3.412 | 0.094 | 1.682 | 0.100 | 6.694 |
| large | uniform | 128 | A_nosync | 0.436 | 0.176 | 9.997 | 0.564 | 5.410 | 0.306 | 16.915 |
| large | uniform | 128 | ours | 0.318 | 0.619 | 4.803 | 0.051 | 2.719 | 0.019 | 8.540 |
| large | uniform | 128 | ours_ng | 0.319 | 0.624 | 4.714 | 0.051 | 2.690 | 0.018 | 8.411 |
| large | uniform | 128 | A_oracle_host_sync | 0.375 | 0.624 | 4.196 | 0.052 | 2.334 | 0.068 | 7.656 |
| large | uniform | 512 | ours_nosync | 0.443 | 2.206 | 5.664 | 0.283 | 3.251 | 0.072 | 11.915 |
| large | uniform | 512 | B_static | 0.437 | 1.500 | 36.391 | 2.118 | 17.833 | 0.403 | 58.680 |
| large | uniform | 512 | B_dynamic | 0.437 | 1.071 | 8.673 | 0.271 | 4.337 | 0.403 | 15.173 |
| large | uniform | 512 | A_nosync | 0.442 | 0.176 | 37.947 | 2.423 | 18.436 | 1.989 | 61.431 |
| large | uniform | 512 | ours | 0.313 | 0.727 | 6.321 | 0.302 | 4.076 | 0.186 | 11.947 |
| large | uniform | 512 | ours_ng | 0.313 | 0.719 | 6.199 | 0.305 | 3.964 | 0.185 | 11.707 |
| large | uniform | 512 | A_oracle_host_sync | 0.420 | 0.639 | 5.682 | 0.202 | 3.248 | 0.282 | 10.474 |
| small | zipf | 1 | ours_nosync | 0.221 | 1.238 | 0.246 | 0.063 | 0.133 | 0.053 | 1.950 |
| small | zipf | 1 | B_static | 0.296 | 0.748 | 1.239 | 0.008 | 0.580 | 0.015 | 2.889 |
| small | zipf | 1 | B_dynamic | 0.297 | 0.842 | 1.242 | 0.008 | 0.580 | 0.015 | 2.982 |
| small | zipf | 1 | A_nosync | 0.286 | 0.134 | 1.561 | 2.473 | 1.643 | 1.197 | 7.301 |
| small | zipf | 1 | ours | 0.213 | 0.453 | 0.464 | 0.044 | 0.342 | 0.061 | 1.580 |
| small | zipf | 1 | ours_ng | 0.196 | 0.431 | 0.398 | 0.037 | 0.299 | 0.057 | 1.427 |
| small | zipf | 1 | A_oracle_host_sync | 0.133 | 0.311 | 0.220 | 0.091 | 0.201 | 0.095 | 1.054 |
| small | zipf | 8 | ours_nosync | 0.238 | 1.273 | 0.422 | 0.008 | 0.159 | 0.004 | 2.106 |
| small | zipf | 8 | B_static | 0.357 | 0.822 | 1.583 | 0.024 | 0.606 | 0.010 | 3.389 |
| small | zipf | 8 | B_dynamic | 0.348 | 0.911 | 1.576 | 0.024 | 0.606 | 0.011 | 3.468 |
| small | zipf | 8 | A_nosync | 0.300 | 0.135 | 1.992 | 2.628 | 1.865 | 1.214 | 8.145 |
| small | zipf | 8 | ours | 0.230 | 0.468 | 0.646 | 0.006 | 0.340 | 0.003 | 1.694 |
| small | zipf | 8 | ours_ng | 0.219 | 0.454 | 0.581 | 0.006 | 0.316 | 0.004 | 1.582 |
| small | zipf | 8 | A_oracle_host_sync | 0.184 | 0.432 | 0.532 | 0.112 | 0.507 | 0.133 | 1.899 |
| small | zipf | 32 | ours_nosync | 0.284 | 1.738 | 0.848 | 0.012 | 0.431 | 0.004 | 3.326 |
| small | zipf | 32 | B_static | 0.369 | 0.829 | 1.350 | 0.100 | 0.829 | 0.016 | 3.488 |
| small | zipf | 32 | B_dynamic | 0.369 | 0.930 | 1.353 | 0.100 | 0.829 | 0.016 | 3.599 |
| small | zipf | 32 | A_nosync | 0.303 | 0.134 | 2.053 | 2.397 | 1.703 | 1.145 | 7.738 |
| small | zipf | 32 | ours | 0.266 | 0.546 | 1.200 | 0.082 | 0.825 | 0.053 | 2.962 |
| small | zipf | 32 | ours_ng | 0.265 | 0.541 | 1.108 | 0.074 | 0.749 | 0.047 | 2.800 |
| small | zipf | 32 | A_oracle_host_sync | 0.203 | 0.489 | 1.037 | 0.142 | 0.975 | 0.186 | 3.035 |
| small | zipf | 128 | ours_nosync | 0.335 | 2.139 | 1.258 | 0.050 | 0.641 | 0.009 | 4.431 |
| small | zipf | 128 | B_static | 0.432 | 0.876 | 3.316 | 0.389 | 1.628 | 0.056 | 6.697 |
| small | zipf | 128 | B_dynamic | 0.433 | 0.968 | 3.305 | 0.383 | 1.624 | 0.056 | 6.772 |
| small | zipf | 128 | A_nosync | 0.301 | 0.133 | 4.038 | 0.488 | 2.659 | 0.314 | 7.926 |
| small | zipf | 128 | ours | 0.279 | 0.569 | 1.746 | 0.039 | 1.169 | 0.010 | 3.814 |
| small | zipf | 128 | ours_ng | 0.277 | 0.569 | 1.664 | 0.039 | 1.082 | 0.009 | 3.645 |
| small | zipf | 128 | A_oracle_host_sync | 0.214 | 0.498 | 1.411 | 0.171 | 1.321 | 0.220 | 3.847 |
| small | zipf | 512 | ours_nosync | 0.446 | 2.236 | 2.458 | 0.209 | 1.191 | 0.039 | 6.589 |
| small | zipf | 512 | B_static | 0.431 | 1.098 | 12.969 | 1.543 | 6.464 | 0.198 | 22.676 |
| small | zipf | 512 | B_dynamic | 0.441 | 1.185 | 12.907 | 1.501 | 6.436 | 0.198 | 22.656 |
| small | zipf | 512 | A_nosync | 0.449 | 0.177 | 13.899 | 1.630 | 6.963 | 0.684 | 23.806 |
| small | zipf | 512 | ours | 0.274 | 0.862 | 3.965 | 0.239 | 2.639 | 0.127 | 8.106 |
| small | zipf | 512 | ours_ng | 0.281 | 0.861 | 3.787 | 0.248 | 2.477 | 0.120 | 7.771 |
| small | zipf | 512 | A_oracle_host_sync | 0.218 | 0.517 | 2.412 | 0.146 | 1.403 | 0.135 | 4.831 |
| small | uniform | 1 | ours_nosync | 0.218 | 1.244 | 0.244 | 0.072 | 0.132 | 0.053 | 1.964 |
| small | uniform | 1 | B_static | 0.297 | 0.735 | 1.238 | 0.007 | 0.580 | 0.013 | 2.866 |
| small | uniform | 1 | B_dynamic | 0.296 | 0.833 | 1.243 | 0.008 | 0.580 | 0.013 | 2.968 |
| small | uniform | 1 | A_nosync | 0.285 | 0.132 | 1.581 | 2.445 | 1.625 | 1.186 | 7.256 |
| small | uniform | 1 | ours | 0.208 | 0.453 | 0.467 | 0.048 | 0.344 | 0.064 | 1.587 |
| small | uniform | 1 | ours_ng | 0.196 | 0.425 | 0.390 | 0.043 | 0.296 | 0.061 | 1.423 |
| small | uniform | 1 | A_oracle_host_sync | 0.135 | 0.311 | 0.221 | 0.087 | 0.199 | 0.094 | 1.053 |
| small | uniform | 8 | ours_nosync | 0.271 | 1.407 | 0.778 | 0.008 | 0.326 | 0.004 | 2.786 |
| small | uniform | 8 | B_static | 0.356 | 0.813 | 1.602 | 0.025 | 0.606 | 0.010 | 3.416 |
| small | uniform | 8 | B_dynamic | 0.316 | 0.872 | 1.265 | 0.012 | 0.590 | 0.010 | 3.063 |
| small | uniform | 8 | A_nosync | 0.296 | 0.133 | 2.004 | 2.630 | 1.859 | 1.210 | 8.125 |
| small | uniform | 8 | ours | 0.252 | 0.528 | 1.064 | 0.006 | 0.563 | 0.004 | 2.417 |
| small | uniform | 8 | ours_ng | 0.255 | 0.525 | 0.980 | 0.007 | 0.538 | 0.004 | 2.311 |
| small | uniform | 8 | A_oracle_host_sync | 0.208 | 0.483 | 1.012 | 0.139 | 1.029 | 0.185 | 3.065 |
| small | uniform | 32 | ours_nosync | 0.340 | 1.849 | 1.340 | 0.012 | 0.615 | 0.005 | 4.156 |
| small | uniform | 32 | B_static | 0.360 | 0.829 | 1.351 | 0.100 | 0.833 | 0.016 | 3.499 |
| small | uniform | 32 | B_dynamic | 0.363 | 0.918 | 1.601 | 0.024 | 0.606 | 0.016 | 3.534 |
| small | uniform | 32 | A_nosync | 0.302 | 0.134 | 2.063 | 2.398 | 1.711 | 1.174 | 7.776 |
| small | uniform | 32 | ours | 0.298 | 0.609 | 1.721 | 0.010 | 0.983 | 0.005 | 3.623 |
| small | uniform | 32 | ours_ng | 0.297 | 0.598 | 1.623 | 0.010 | 0.950 | 0.005 | 3.487 |
| small | uniform | 32 | A_oracle_host_sync | 0.223 | 0.511 | 1.885 | 0.200 | 2.028 | 0.280 | 5.140 |
| small | uniform | 128 | ours_nosync | 0.374 | 2.149 | 1.562 | 0.049 | 0.815 | 0.010 | 4.948 |
| small | uniform | 128 | B_static | 0.426 | 0.861 | 3.322 | 0.389 | 1.629 | 0.055 | 6.690 |
| small | uniform | 128 | B_dynamic | 0.369 | 0.915 | 1.327 | 0.063 | 0.823 | 0.054 | 3.548 |
| small | uniform | 128 | A_nosync | 0.298 | 0.134 | 4.022 | 0.488 | 2.656 | 0.330 | 7.928 |
| small | uniform | 128 | ours | 0.289 | 0.585 | 2.054 | 0.206 | 1.400 | 0.125 | 4.653 |
| small | uniform | 128 | ours_ng | 0.288 | 0.580 | 1.948 | 0.201 | 1.297 | 0.118 | 4.445 |
| small | uniform | 128 | A_oracle_host_sync | 0.223 | 0.510 | 2.262 | 0.215 | 2.098 | 0.285 | 5.608 |
| small | uniform | 512 | ours_nosync | 0.437 | 2.225 | 2.114 | 0.207 | 1.148 | 0.038 | 6.175 |
| small | uniform | 512 | B_static | 0.439 | 1.098 | 12.972 | 1.543 | 6.469 | 0.197 | 22.688 |
| small | uniform | 512 | B_dynamic | 0.419 | 0.952 | 1.756 | 0.190 | 0.897 | 0.195 | 4.407 |
| small | uniform | 512 | A_nosync | 0.444 | 0.176 | 13.964 | 1.629 | 6.968 | 0.684 | 23.870 |
| small | uniform | 512 | ours | 0.346 | 0.761 | 2.502 | 0.146 | 1.757 | 0.037 | 5.553 |
| small | uniform | 512 | ours_ng | 0.342 | 0.759 | 2.380 | 0.147 | 1.707 | 0.037 | 5.384 |
| small | uniform | 512 | A_oracle_host_sync | 0.219 | 0.512 | 2.768 | 0.147 | 1.707 | 0.302 | 5.657 |

## 6. Grouped shares, eager (% of the sum of the stage medians)

Router = S1. Dispatch+Guard = S2 (B: with the pad; ours_nosync: with the device worklists and the deferred guard), and for ours (dispatcher) plus the directly measured guard time of section 4, taken out of S3 + S5. GEMM1+Act+GEMM2 = S3 + S4 + S5. Combine = S6 (B: with the unpad).

| config | routing | N | impl | Router % | Dispatch+Guard % | GEMM1+Act+GEMM2 % | Combine % | Router ms | Dispatch+Guard ms | GEMM ms | Combine ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| large | zipf | 1 | ours_nosync | 10.9 | 60.1 | 28.9 | 0.1 | 0.229 | 1.261 | 0.606 | 0.003 |
| large | zipf | 1 | B_static | 6.7 | 13.5 | 79.5 | 0.2 | 0.411 | 0.824 | 4.839 | 0.014 |
| large | zipf | 1 | B_dynamic | 6.6 | 14.8 | 78.3 | 0.2 | 0.407 | 0.917 | 4.839 | 0.014 |
| large | zipf | 1 | A_nosync | 3.9 | 1.8 | 82.8 | 11.5 | 0.279 | 0.131 | 5.915 | 0.820 |
| large | zipf | 1 | ours | 13.0 | 37.4 | 49.4 | 0.2 | 0.224 | 0.644 | 0.851 | 0.003 |
| large | zipf | 1 | A_oracle_host_sync | 12.7 | 29.4 | 56.1 | 1.8 | 0.135 | 0.314 | 0.599 | 0.020 |
| large | zipf | 8 | ours_nosync | 9.5 | 48.0 | 42.4 | 0.1 | 0.282 | 1.433 | 1.264 | 0.004 |
| large | zipf | 8 | B_static | 4.4 | 8.9 | 86.6 | 0.1 | 0.427 | 0.852 | 8.329 | 0.012 |
| large | zipf | 8 | B_dynamic | 4.4 | 9.8 | 85.7 | 0.1 | 0.427 | 0.950 | 8.345 | 0.012 |
| large | zipf | 8 | A_nosync | 3.6 | 1.6 | 82.8 | 12.0 | 0.295 | 0.131 | 6.802 | 0.983 |
| large | zipf | 8 | ours | 10.3 | 28.2 | 61.4 | 0.2 | 0.268 | 0.735 | 1.601 | 0.004 |
| large | zipf | 8 | A_oracle_host_sync | 9.8 | 22.9 | 66.7 | 0.5 | 0.191 | 0.445 | 1.293 | 0.010 |
| large | zipf | 32 | ours_nosync | 8.4 | 41.1 | 50.3 | 0.1 | 0.381 | 1.869 | 2.286 | 0.006 |
| large | zipf | 32 | B_static | 6.4 | 13.0 | 80.2 | 0.4 | 0.426 | 0.857 | 5.298 | 0.025 |
| large | zipf | 32 | B_dynamic | 6.4 | 14.3 | 79.0 | 0.4 | 0.425 | 0.956 | 5.278 | 0.025 |
| large | zipf | 32 | A_nosync | 3.7 | 1.7 | 87.4 | 7.1 | 0.302 | 0.135 | 7.066 | 0.578 |
| large | zipf | 32 | ours | 7.0 | 18.7 | 74.1 | 0.2 | 0.283 | 0.751 | 2.975 | 0.006 |
| large | zipf | 32 | A_oracle_host_sync | 7.1 | 17.5 | 74.8 | 0.6 | 0.210 | 0.515 | 2.203 | 0.018 |
| large | zipf | 128 | ours_nosync | 6.1 | 29.9 | 63.7 | 0.3 | 0.451 | 2.211 | 4.707 | 0.020 |
| large | zipf | 128 | B_static | 2.8 | 5.8 | 90.7 | 0.7 | 0.439 | 0.889 | 13.978 | 0.101 |
| large | zipf | 128 | B_dynamic | 2.8 | 6.3 | 90.2 | 0.7 | 0.436 | 0.978 | 13.913 | 0.101 |
| large | zipf | 128 | A_nosync | 2.7 | 1.1 | 94.5 | 1.8 | 0.446 | 0.177 | 15.824 | 0.304 |
| large | zipf | 128 | ours | 4.4 | 11.5 | 83.8 | 0.3 | 0.309 | 0.801 | 5.858 | 0.020 |
| large | zipf | 128 | A_oracle_host_sync | 6.0 | 10.7 | 82.1 | 1.2 | 0.335 | 0.602 | 4.603 | 0.068 |
| large | zipf | 512 | ours_nosync | 3.4 | 17.2 | 78.8 | 0.6 | 0.445 | 2.223 | 10.208 | 0.072 |
| large | zipf | 512 | B_static | 0.8 | 2.6 | 96.0 | 0.7 | 0.441 | 1.504 | 55.964 | 0.405 |
| large | zipf | 512 | B_dynamic | 0.7 | 2.7 | 95.8 | 0.7 | 0.432 | 1.584 | 55.744 | 0.404 |
| large | zipf | 512 | A_nosync | 0.7 | 0.3 | 95.7 | 3.3 | 0.442 | 0.174 | 58.331 | 1.990 |
| large | zipf | 512 | ours | 1.8 | 9.8 | 87.5 | 0.9 | 0.280 | 1.520 | 13.537 | 0.132 |
| large | zipf | 512 | A_oracle_host_sync | 4.0 | 6.1 | 87.1 | 2.7 | 0.420 | 0.644 | 9.134 | 0.285 |
| large | uniform | 1 | ours_nosync | 10.8 | 60.6 | 28.5 | 0.1 | 0.230 | 1.293 | 0.607 | 0.003 |
| large | uniform | 1 | B_static | 6.6 | 13.6 | 79.6 | 0.2 | 0.402 | 0.827 | 4.839 | 0.013 |
| large | uniform | 1 | B_dynamic | 6.6 | 15.0 | 78.2 | 0.2 | 0.410 | 0.925 | 4.837 | 0.013 |
| large | uniform | 1 | A_nosync | 4.0 | 1.8 | 81.1 | 13.1 | 0.292 | 0.135 | 5.948 | 0.957 |
| large | uniform | 1 | ours | 12.7 | 38.1 | 49.0 | 0.2 | 0.219 | 0.660 | 0.849 | 0.003 |
| large | uniform | 1 | A_oracle_host_sync | 13.0 | 29.7 | 54.5 | 2.8 | 0.142 | 0.325 | 0.596 | 0.030 |
| large | uniform | 8 | ours_nosync | 8.8 | 34.5 | 56.7 | 0.1 | 0.404 | 1.588 | 2.611 | 0.004 |
| large | uniform | 8 | B_static | 4.4 | 8.9 | 86.6 | 0.1 | 0.423 | 0.862 | 8.378 | 0.012 |
| large | uniform | 8 | B_dynamic | 6.8 | 15.2 | 77.8 | 0.2 | 0.428 | 0.957 | 4.905 | 0.012 |
| large | uniform | 8 | A_nosync | 3.7 | 1.6 | 82.9 | 11.8 | 0.306 | 0.137 | 6.945 | 0.989 |
| large | uniform | 8 | ours | 7.2 | 18.9 | 73.9 | 0.1 | 0.318 | 0.834 | 3.267 | 0.004 |
| large | uniform | 8 | A_oracle_host_sync | 6.7 | 14.7 | 78.3 | 0.3 | 0.247 | 0.540 | 2.876 | 0.010 |
| large | uniform | 32 | ours_nosync | 6.2 | 26.9 | 66.8 | 0.1 | 0.442 | 1.923 | 4.782 | 0.006 |
| large | uniform | 32 | B_static | 6.5 | 13.2 | 79.9 | 0.4 | 0.432 | 0.874 | 5.300 | 0.025 |
| large | uniform | 32 | B_dynamic | 4.5 | 9.8 | 85.5 | 0.2 | 0.436 | 0.961 | 8.354 | 0.024 |
| large | uniform | 32 | A_nosync | 3.7 | 1.7 | 87.0 | 7.6 | 0.303 | 0.136 | 7.155 | 0.625 |
| large | uniform | 32 | ours | 5.5 | 12.7 | 81.7 | 0.1 | 0.382 | 0.880 | 5.677 | 0.006 |
| large | uniform | 32 | A_oracle_host_sync | 5.4 | 9.9 | 84.4 | 0.3 | 0.330 | 0.606 | 5.154 | 0.018 |
| large | uniform | 128 | ours_nosync | 5.0 | 25.3 | 69.5 | 0.2 | 0.442 | 2.223 | 6.115 | 0.018 |
| large | uniform | 128 | B_static | 2.8 | 5.8 | 90.7 | 0.7 | 0.440 | 0.895 | 14.083 | 0.101 |
| large | uniform | 128 | B_dynamic | 6.5 | 14.5 | 77.5 | 1.5 | 0.437 | 0.968 | 5.188 | 0.100 |
| large | uniform | 128 | A_nosync | 2.6 | 1.0 | 94.6 | 1.8 | 0.436 | 0.176 | 15.971 | 0.306 |
| large | uniform | 128 | ours | 3.7 | 9.5 | 86.5 | 0.2 | 0.318 | 0.812 | 7.379 | 0.019 |
| large | uniform | 128 | A_oracle_host_sync | 4.9 | 8.2 | 86.0 | 0.9 | 0.375 | 0.624 | 6.582 | 0.068 |
| large | uniform | 512 | ours_nosync | 3.7 | 18.5 | 77.2 | 0.6 | 0.443 | 2.206 | 9.198 | 0.072 |
| large | uniform | 512 | B_static | 0.7 | 2.6 | 96.0 | 0.7 | 0.437 | 1.500 | 56.341 | 0.403 |
| large | uniform | 512 | B_dynamic | 2.9 | 7.0 | 87.4 | 2.7 | 0.437 | 1.071 | 13.281 | 0.403 |
| large | uniform | 512 | A_nosync | 0.7 | 0.3 | 95.8 | 3.2 | 0.442 | 0.176 | 58.806 | 1.989 |
| large | uniform | 512 | ours | 2.6 | 7.8 | 88.0 | 1.6 | 0.313 | 0.936 | 10.490 | 0.186 |
| large | uniform | 512 | A_oracle_host_sync | 4.0 | 6.1 | 87.2 | 2.7 | 0.420 | 0.639 | 9.131 | 0.282 |
| small | zipf | 1 | ours_nosync | 11.3 | 63.4 | 22.6 | 2.7 | 0.221 | 1.238 | 0.442 | 0.053 |
| small | zipf | 1 | B_static | 10.3 | 25.9 | 63.3 | 0.5 | 0.296 | 0.748 | 1.827 | 0.015 |
| small | zipf | 1 | B_dynamic | 9.9 | 28.2 | 61.3 | 0.5 | 0.297 | 0.842 | 1.830 | 0.015 |
| small | zipf | 1 | A_nosync | 3.9 | 1.8 | 77.8 | 16.4 | 0.286 | 0.134 | 5.678 | 1.197 |
| small | zipf | 1 | ours | 13.5 | 40.4 | 42.2 | 3.9 | 0.213 | 0.637 | 0.665 | 0.061 |
| small | zipf | 1 | A_oracle_host_sync | 12.7 | 29.6 | 48.7 | 9.0 | 0.133 | 0.311 | 0.512 | 0.095 |
| small | zipf | 8 | ours_nosync | 11.3 | 60.5 | 28.0 | 0.2 | 0.238 | 1.273 | 0.589 | 0.004 |
| small | zipf | 8 | B_static | 10.5 | 24.2 | 65.1 | 0.3 | 0.357 | 0.822 | 2.213 | 0.010 |
| small | zipf | 8 | B_dynamic | 10.0 | 26.2 | 63.5 | 0.3 | 0.348 | 0.911 | 2.206 | 0.011 |
| small | zipf | 8 | A_nosync | 3.7 | 1.7 | 79.7 | 14.9 | 0.300 | 0.135 | 6.485 | 1.214 |
| small | zipf | 8 | ours | 13.6 | 38.7 | 47.5 | 0.2 | 0.230 | 0.656 | 0.805 | 0.003 |
| small | zipf | 8 | A_oracle_host_sync | 9.7 | 22.7 | 60.6 | 7.0 | 0.184 | 0.432 | 1.151 | 0.133 |
| small | zipf | 32 | ours_nosync | 8.6 | 52.4 | 38.9 | 0.1 | 0.284 | 1.738 | 1.291 | 0.004 |
| small | zipf | 32 | B_static | 10.6 | 23.7 | 65.3 | 0.5 | 0.369 | 0.829 | 2.279 | 0.016 |
| small | zipf | 32 | B_dynamic | 10.3 | 25.8 | 63.4 | 0.5 | 0.369 | 0.930 | 2.283 | 0.016 |
| small | zipf | 32 | A_nosync | 3.9 | 1.7 | 79.5 | 14.8 | 0.303 | 0.134 | 6.153 | 1.145 |
| small | zipf | 32 | ours | 9.0 | 24.8 | 64.4 | 1.8 | 0.266 | 0.738 | 1.916 | 0.053 |
| small | zipf | 32 | A_oracle_host_sync | 6.7 | 16.1 | 71.0 | 6.1 | 0.203 | 0.489 | 2.154 | 0.186 |
| small | zipf | 128 | ours_nosync | 7.6 | 48.3 | 44.0 | 0.2 | 0.335 | 2.139 | 1.949 | 0.009 |
| small | zipf | 128 | B_static | 6.5 | 13.1 | 79.6 | 0.8 | 0.432 | 0.876 | 5.333 | 0.056 |
| small | zipf | 128 | B_dynamic | 6.4 | 14.3 | 78.5 | 0.8 | 0.433 | 0.968 | 5.312 | 0.056 |
| small | zipf | 128 | A_nosync | 3.8 | 1.7 | 90.6 | 4.0 | 0.301 | 0.133 | 7.185 | 0.314 |
| small | zipf | 128 | ours | 7.3 | 19.9 | 72.5 | 0.3 | 0.279 | 0.760 | 2.764 | 0.010 |
| small | zipf | 128 | A_oracle_host_sync | 5.6 | 13.0 | 75.7 | 5.7 | 0.214 | 0.498 | 2.903 | 0.220 |
| small | zipf | 512 | ours_nosync | 6.8 | 34.0 | 58.6 | 0.6 | 0.446 | 2.236 | 3.858 | 0.039 |
| small | zipf | 512 | B_static | 1.9 | 4.8 | 92.4 | 0.9 | 0.431 | 1.098 | 20.975 | 0.198 |
| small | zipf | 512 | B_dynamic | 1.9 | 5.2 | 92.0 | 0.9 | 0.441 | 1.185 | 20.845 | 0.198 |
| small | zipf | 512 | A_nosync | 1.9 | 0.7 | 94.5 | 2.9 | 0.449 | 0.177 | 22.492 | 0.684 |
| small | zipf | 512 | ours | 3.4 | 18.8 | 76.2 | 1.6 | 0.274 | 1.528 | 6.176 | 0.127 |
| small | zipf | 512 | A_oracle_host_sync | 4.5 | 10.7 | 82.0 | 2.8 | 0.218 | 0.517 | 3.961 | 0.135 |
| small | uniform | 1 | ours_nosync | 11.1 | 63.4 | 22.8 | 2.7 | 0.218 | 1.244 | 0.447 | 0.053 |
| small | uniform | 1 | B_static | 10.4 | 25.6 | 63.6 | 0.5 | 0.297 | 0.735 | 1.825 | 0.013 |
| small | uniform | 1 | B_dynamic | 10.0 | 28.0 | 61.6 | 0.4 | 0.296 | 0.833 | 1.830 | 0.013 |
| small | uniform | 1 | A_nosync | 3.9 | 1.8 | 77.9 | 16.4 | 0.285 | 0.132 | 5.651 | 1.186 |
| small | uniform | 1 | ours | 13.2 | 40.3 | 42.5 | 4.1 | 0.208 | 0.638 | 0.673 | 0.064 |
| small | uniform | 1 | A_oracle_host_sync | 12.9 | 29.7 | 48.4 | 9.0 | 0.135 | 0.311 | 0.507 | 0.094 |
| small | uniform | 8 | ours_nosync | 9.7 | 50.4 | 39.8 | 0.1 | 0.271 | 1.407 | 1.112 | 0.004 |
| small | uniform | 8 | B_static | 10.4 | 23.8 | 65.4 | 0.3 | 0.356 | 0.813 | 2.233 | 0.010 |
| small | uniform | 8 | B_dynamic | 10.3 | 28.4 | 60.9 | 0.3 | 0.316 | 0.872 | 1.867 | 0.010 |
| small | uniform | 8 | A_nosync | 3.6 | 1.6 | 79.8 | 14.9 | 0.296 | 0.133 | 6.493 | 1.210 |
| small | uniform | 8 | ours | 10.4 | 29.6 | 59.9 | 0.2 | 0.252 | 0.714 | 1.447 | 0.004 |
| small | uniform | 8 | A_oracle_host_sync | 6.8 | 15.8 | 71.3 | 6.1 | 0.208 | 0.483 | 2.180 | 0.185 |
| small | uniform | 32 | ours_nosync | 8.2 | 44.4 | 47.3 | 0.1 | 0.340 | 1.849 | 1.968 | 0.005 |
| small | uniform | 32 | B_static | 10.3 | 23.8 | 65.5 | 0.5 | 0.360 | 0.829 | 2.285 | 0.016 |
| small | uniform | 32 | B_dynamic | 10.3 | 26.0 | 63.2 | 0.5 | 0.363 | 0.918 | 2.231 | 0.016 |
| small | uniform | 32 | A_nosync | 3.9 | 1.7 | 79.3 | 15.1 | 0.302 | 0.134 | 6.172 | 1.174 |
| small | uniform | 32 | ours | 8.2 | 22.0 | 69.7 | 0.1 | 0.298 | 0.797 | 2.526 | 0.005 |
| small | uniform | 32 | A_oracle_host_sync | 4.4 | 10.0 | 80.2 | 5.5 | 0.223 | 0.511 | 4.113 | 0.280 |
| small | uniform | 128 | ours_nosync | 7.5 | 43.3 | 48.9 | 0.2 | 0.374 | 2.149 | 2.426 | 0.010 |
| small | uniform | 128 | B_static | 6.4 | 12.9 | 79.9 | 0.8 | 0.426 | 0.861 | 5.341 | 0.055 |
| small | uniform | 128 | B_dynamic | 10.4 | 25.8 | 62.3 | 1.5 | 0.369 | 0.915 | 2.214 | 0.054 |
| small | uniform | 128 | A_nosync | 3.8 | 1.7 | 90.4 | 4.2 | 0.298 | 0.134 | 7.165 | 0.330 |
| small | uniform | 128 | ours | 6.2 | 16.7 | 74.5 | 2.7 | 0.289 | 0.776 | 3.468 | 0.125 |
| small | uniform | 128 | A_oracle_host_sync | 4.0 | 9.1 | 81.8 | 5.1 | 0.223 | 0.510 | 4.575 | 0.285 |
| small | uniform | 512 | ours_nosync | 7.1 | 36.1 | 56.2 | 0.6 | 0.437 | 2.225 | 3.469 | 0.038 |
| small | uniform | 512 | B_static | 1.9 | 4.8 | 92.4 | 0.9 | 0.439 | 1.098 | 20.984 | 0.197 |
| small | uniform | 512 | B_dynamic | 9.5 | 21.6 | 64.5 | 4.4 | 0.419 | 0.952 | 2.843 | 0.195 |
| small | uniform | 512 | A_nosync | 1.9 | 0.7 | 94.5 | 2.9 | 0.444 | 0.176 | 22.561 | 0.684 |
| small | uniform | 512 | ours | 6.2 | 17.3 | 75.8 | 0.7 | 0.346 | 0.961 | 4.205 | 0.037 |
| small | uniform | 512 | A_oracle_host_sync | 3.9 | 9.0 | 81.7 | 5.3 | 0.219 | 0.512 | 4.621 | 0.302 |
