# Groups B and C (2026-11-21): CP compact vs the affine padded rewrite (B0) vs the oracle fixed tile (B2)

Repo main @ 7b4d0a1 plus uncommitted changes in tools/grouped-gemm-triton/bench
(bench_large.py, bench_block_m.py: `make_variants(fixed=...)`, new padded_baselines.py and
bench_tables.py). GPU RTX 2080 SUPER, torch 2.12.0+cu130, triton 3.7.0, fp32 IEEE everywhere
(this GPU has no TF32; the kernels use `input_precision="ieee"`; `allow_tf32=False`).

    python3 tools/grouped-gemm-triton/bench/bench_large.py tools/grouped-gemm-triton/test/moe_grouped.record.json $O/large
    python3 tools/grouped-gemm-triton/bench/bench_tables.py $O/large/bench_large.json [--metric e2e_us]

Files: large/bench_large.json (every raw sample, per round), large/large.log,
tables_e2e_unchecked.md (headline: no run-time guards, the same assumptions as B0),
tables_e2e_guarded.md (CP with its guards; B0 has none), recheck_small.log.

## Setup
- N = 2048, K in {2048, 4096}, E in {8, 64}, CAP = 128 (the record's scope of M_p). These
  shapes are not covered by the record (its cost grows with E*N*K); the kernels are the
  generator's, the shape set through its API. Performance evidence, not verification.
- 10 workloads: decode (every group 1 row), 80% empty groups (the rest 1..4 rows), U[1,16],
  Zipf routing s = 2.0 and 1.2 (E*32 tokens, capped at CAP), skew (every 4th group full),
  U[17,64], edges 16/17/64/65, uniform U[1,128], all full.
- Variants:
  - CP compact: the generated multi (BLOCK_M 16/64/128) and fixed16/32/64/128.
  - B0, the affine rewrite. An index-built gather into a zero-filled [E, CAP, K] buffer,
    then a dense batched GEMM, then an index_add scatter. No host sync, every stage
    counted. The GEMM is one of:
    - B0_bmm: cuBLAS;
    - B0max_bmm: padded to max_p M_p, one host sync; a stronger B0 than a static CAP;
    - B0_tri64: a dense Triton kernel with fixed64's tile, program order and K loop;
    - B0_same64: fixed64's own kernel run on the padded buffer.
  - B2, the oracle fixed tile: per workload and metric, the fastest of fixed16/32/64/128.
    It is picked on the even rounds and reported on the odd rounds, so it is held out. The
    held-out pick equals the in-sample best in 40/40 cases.
- Timing: 6 interleaved rounds, with the starting variant rotating; each round runs every
  variant for 10 samples per metric; medians over the 60 samples.
  - Spread of the round medians: median 0.6%, p90 1.8%.
  - Exception: the first-measured workload (E=8, K=2048, U[1,16]) spread about 22% (clock
    ramp). A rerun after warm-up (recheck_small.log) agrees within 2%.
- Correctness: every variant on every workload is allclose to float64 (max |err| 1.8e-5).

## B: end-to-end, no guards (tables_e2e_unchecked.md); ratio = baseline time / CP multi time

| E, K | workload range | B0_bmm / multi | B0max_bmm / multi | B2 (held out) / multi |
|---|---|---|---|---|
| 8, 2048 | sparse..full | 5.44 (80% empty) .. 1.11 (full) | 2.79 .. 1.13 | 1.00 .. 0.76 |
| 64, 2048 | | 14.87 .. 0.97 | 5.61 .. 0.97 | 1.22 .. 1.00 |
| 8, 4096 | | 7.06 .. 1.03 | 3.01 .. 1.05 | 1.06 .. 0.81 |
| 64, 4096 | | 17.42 .. 0.97 | 6.19 .. 0.97 | 1.23 .. 1.00 |

- **CP beats B0_bmm (cuBLAS) on 38/40 configurations.** The only losses are all-full at E = 64
  (0.97, both K): no padding, and cuBLAS beats the Triton kernel by about 3%.
- **B0max_bmm is a much stronger baseline whenever max_p M_p is small.**
  - It ties CP for decode at E = 64 (1.01 to 1.04).
  - It beats CP on U[17,64] at E = 64 (0.97 to 0.98).
  - One full group sends it back to CAP: on Zipf and skew it equals B0_bmm.
  - It is also 1.3x slower than B0_bmm on U[1,16] at E = 64: cuBLAS at M = 16.
- **CP multi does not beat the oracle tile everywhere.**
  - E = 8: B2 is up to 24% faster than multi (uniform U[1,128] 0.76, edges, Zipf 0.80):
    fixed64 or fixed32 beats the 3-bucket multi when there are few groups.
  - E = 64: multi is up to 23% faster than B2 (skew 1.22 to 1.23, Zipf 1.05 to 1.09).
  - Everywhere else they are within 3%.
  - The win over affine is from not padding. That B0 must pad follows from the data-dependent
    M_p (group A). The bucket choice is a separate, smaller and workload-dependent effect.

## C: BLOCK_M = 64 on both sides (compact fixed64 vs B0_tri64 / B0_same64)

The tile is the same (BLOCK_M/N/K 64/64/32, 4 warps); the only difference is the work.
"tile pad×" = E*CAP / sum_p ceil(M_p/64)*64 is what padding costs at this tile: the compact
kernel also computes masked rows up to its tile and skips empty groups.

| E, K | uniform U[1,128] | Zipf 1.2 | Zipf 2.0 | 80% empty | decode | full |
|---|---|---|---|---|---|---|
| 8, 2048 (e2e B0_tri64 / compact) | 1.75 | 1.97 | 1.95 | 4.11 | 1.96 | 1.22 |
| 64, 2048 | 1.42 | 1.96 | 2.74 | 12.69 | 2.20 | 1.02 |
| 8, 4096 | 1.66 | 1.91 | 1.90 | 4.62 | 1.93 | 1.15 |
| 64, 4096 | 1.38 | 1.98 | 2.78 | 14.03 | 2.25 | 0.97 |

Breakdown of the gain, from the dense GEMM stage alone vs the compact kernel:
- **Compute (the padded rows).** The dense GEMM alone costs (tile pad×) x the compact kernel:
  - E = 64, K = 4096: tile pad× 2.0 / 2.0 / 14.2 for decode / U[1,16] / 80% empty, and the
    GEMM ratio is 2.20 / 2.19 / 15.03.
  - E = 8 with 80% empty: tile pad× 8 vs ratio 4.9 to 5.2. The two non-empty tiles cannot
    fill the GPU, so the compact kernel is latency-bound.
- **Gather locality (the one cost on CP's side).** On all-full (no padding) the dense
  stage is 15% faster than the compact kernel (ratio 0.85 at E = 64). B0_same64 runs the
  same generated kernel on the padded, contiguous buffer and also gives 0.85. So the 15% is
  the compact kernel gathering X rows at random ids, not code quality. B0 moves that gather
  into its pad stage (1.7 ms) and comes out even end to end (0.97 to 1.02).
- **Pad/scatter stages.** 0.25 to 1.7 ms of pad plus 0.01 to 0.8 ms of scatter, growing with
  the useful rows. On top of the padded compute, B0 always pays these; CP pays none.

## Caveats
- The record covers only the small shape; the compact kernels' safety at these shapes is
  by construction (the same generator), not by a record at this size.
- B0's pad is written with torch ops, not a fused kernel. A fused gather-pad would save part
  of its 0.25 to 1.7 ms but not the padded GEMM, which dominates.
- B2 is picked with hindsight per workload; no real dispatcher can do that. It is held out to
  avoid optimistic bias from reusing the same samples.
- Only one GPU (Turing, fp32, no tensor-core TF32): the ratios at fp16/bf16 on newer GPUs are
  not measured.
