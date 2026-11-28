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

