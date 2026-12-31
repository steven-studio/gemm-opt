# Reproducing Table 6: single MoE FFN layer, CP vs Static-Pad, Dyn-Pad, Loop

This file covers three things: how to rerun the benchmark behind Table 6 and check the new
numbers against the reference (sections 1-4), how to look inside the CP path on a case small
enough to read (section 5), and why Dyn-Pad beats CP in some eager cells at N = 128 and 512
(section 6, Performance Analysis). Section 7 lists what is not covered.

Every number below was measured on the machine of section 2 and names the file it came from.

## 1. What Table 6 is, and what "the reference" means here

| | |
|---|---|
| Benchmark | `tools/grouped-gemm-triton/bench/bench_moe_real.py` |
| Reference numbers | `results/moe_real_qwen_deepseek.csv` (192 rows), report `results/moe_real_qwen_deepseek.md`, full stdout `results/moe_real_qwen_deepseek_raw.log` |
| Pinned commit | `8cc54e26f06ddbde16fec5eaeb44b708abe8b660` (branch `moe-e2e-bench`) |
| Reference run | 2026-11-28 13:50, `bench_moe_real.py --tokens 1,8,32,128,512 --graph-tokens 1,8,32 --rounds 6 --iters 10 --warmup 3`, 225.5 s |

**The LaTeX source of the paper's Table 6 is not in this repository** (the only table source
here is `results/mac_sync_bundle/table_moe_e2e.tex`, the older synthetic E = 64 benchmark).
The author confirmed on 2026-11-29 that the committed CSV above is the data source of Table 6,
so "Table 6" in the scripts means that file. Which of its cells the paper prints, and with
what rounding, is not checked here; `--ref` compares against another file.

The layer, the four implementations and the three routing loads are described in the header
of `bench_moe_real.py`. In short: one MoE block of `Qwen/Qwen1.5-MoE-A2.7B` (`layers.0.mlp`)
and of `deepseek-ai/deepseek-moe-16b-base` (`layers.1.mlp`) with the real weights (bf16 cast to
fp32), every dimension read from the official `config.json`; CP = `ours_nosync`, Static-Pad =
`B_static`, Dyn-Pad = `B_dynamic`, Loop = `A_nosync`.

## 2. Pinned environment

`scripts/table6.lock.json` records the following, and `scripts/table6_check.py env` compares
the current machine with it (it runs first in `reproduce_table6.sh`).

| | |
|---|---|
| GPU / driver | NVIDIA GeForce RTX 2080 SUPER (8 GB, sm75), driver 580.196.07 |
| CPU / OS | Intel Core i7-9700KF, Linux 7.0.0-44, governor `powersave` (EPP `balance_performance`) |
| Python | 3.13.9, venv `.venv-moe` created with `--system-site-packages` |
| torch / CUDA runtime / triton | 2.12.0+cu130 / 13.0 / 3.7.0 (inherited from the base interpreter) |
| in the venv | transformers 5.24.1, safetensors 0.8.0, tokenizers 0.23.3, huggingface_hub 2.5.0, pyarrow 26.0.1, numpy 2.4.2 (base) |
| for the DeepSeek cross-check | transformers 4.36.2 in `.venv-moe/compat-transformers-4.36` (`pip --target`); the official `modeling_deepseek.py` does not import under transformers 5 |

Sources. The lock pins eight files to the commit (the benchmark, the generator, the record,
the reference CSV and log). One imported helper is pinned by content hash instead:
`tools/grouped-gemm-triton/bench/bench_block_m.py` had uncommitted changes when the reference
run was made (only its `load()` is imported, and the uncommitted diff does not touch it), so
the commit alone does not identify the file that ran.

Inputs. The sha256 of the two weight shards, both `config.json` and `tokenizer.json`, the
WikiText-2 parquet and `modeling_deepseek.py` are in the lock; the benchmark prints them at
every run and the comparison fails if they differ.

Setup from scratch:

```
python3 -m venv --system-site-packages .venv-moe            # base interpreter must provide torch 2.12.0+cu130, triton 3.7.0
.venv-moe/bin/pip install transformers==5.24.1 safetensors==0.8.0 tokenizers==0.23.3 \
    huggingface_hub==2.5.0 datasets==5.2.0 pyarrow==26.0.1 "brotlicffi>=1.2"
.venv-moe/bin/pip install --no-deps --target .venv-moe/compat-transformers-4.36 \
    transformers==4.36.2 tokenizers==0.15.2 huggingface_hub==0.20.3
```

The first run downloads what it needs into `~/.cache/huggingface/hub` (about 9 GB: the first
safetensors shard of each model, configs, tokenizers, the two DeepSeek `.py` files, and the
WikiText-2 test parquet). Later runs use the cache and need no network.

## 3. Running it

```
scripts/reproduce_table6.sh --quick      # N = 1, 8, 32; eager + CUDA graph; 3 rounds x 10 iterations
scripts/reproduce_table6.sh              # the full table: N = 1, 8, 32, 128, 512; 6 rounds x 10 iterations
```

Each run does three things: checks sources and environment against the lock, runs
`bench_moe_real.py` into `results/reproduce_table6/<quick|full>/` (never into
`results/moe_real_*`), and compares the new CSV with the reference
(`scripts/table6_check.py compare`). Options: `--out DIR`, `--tol F`, `--ref CSV`, `--skip-env`.

What the comparison checks:

| class | fields | on a difference |
|---|---|---|
| exact | E, top-k, d_model, d_ff, shared width, rows, max M_p, empty experts, host syncs | FAIL, exit 1. Weights, corpus and router are deterministic, so the routing of a cell must be identical. |
| correctness | float64 check, CP-vs-Loop check (max abs diff < 1e-3), CP guard flag, sha256 of every input file | FAIL, exit 1 |
| latency | `total_ms` of each (cell, mode, implementation) and CP's three speedups, relative to the reference | listed as DRIFT beyond `--tol` (default 25 %), exit 2 |

Quick mode covers the 144 reference rows with N <= 32 (18 cells x eager/graph x 4
implementations); the 48 eager rows at N = 128 and 512 need the full run.

### Measured quick-mode runs (2026-11-29)

| run | load average at start | duration | result |
|---|---|---|---|
| 1 | 12.8 (unrelated `cc1plus` and `z3` jobs), weight files not in the page cache | 315 s | exact + correctness OK (144 rows); 248/252 latency values within 25 %: DRIFT |
| 2 | 5.5 (two unrelated `z3` jobs) | 148 s | exact + correctness OK; 252/252 within 25 %: MATCH |

So the 3-minute target was met in one of two runs. About 80 s of a quick run is fixed cost
(hashing 9 GB of weights, both official cross-checks, loading weights, compiling kernels); it
grows when the files are not cached or the host is busy. The machine was never idle during
these runs, so a duration on an idle machine was not measured.

### Run-to-run variation

In run 1 above, every CUDA-graph number stayed within 1 % of the reference, and every eager
number at N >= 8 within 24 %. The four outliers were all eager N = 1 on Qwen: CP 1.468 ->
2.096 ms (+43 %) and 1.498 -> 2.028 ms (+35 %), which moved two speedups by 27 %. Eager
latency at small N is dominated by host-side launch overhead (section 5c), so it follows the
host's load; graph replay does not. Between the two reference-quality runs of 2026-11-28 the
same cell (Qwen, WikiText-2, N = 1, CP eager) was 1.414 and 1.643 ms.

## 4. Timing boundaries

All of this is read off `run_once`, `bench_eager` and `bench_graph` in `bench_moe_real.py`.

**Eager.** A CUDA event is recorded before the layer and after each of the eight stages; a
stage is the time between two consecutive events, so it includes the host work between them;
`total_ms` is first event to last event. Medians over rounds x iterations samples (60 in the
reference), implementations interleaved per round. `wall_ms` is the host clock around the same
call and additionally includes the final wait for the last event.

| | inside the timed region? |
|---|---|
| Router GEMM, softmax over all experts, top-k | yes (S1) |
| Sort by expert, counts, offsets, worklists (CP), pad index (padded) | yes (S2) |
| **Host-device sync**: Dyn-Pad's readback of `max_p M_p` (`.item()`) | yes (S2). It is the only readback of the four; CP, Static-Pad and Loop have none. |
| CP's guard: disjointness check on the host, id-range/row-count flag computed on the device | yes (S2); alone it measures 150-190 us (`nosync_guard_us`) |
| CP's guard flag **readback** (`flag.item()`) | **no**: it is read after the timed loop. The guard is deferred by design; a caller that wants the verdict before using the output pays one sync that the table does not contain. |
| **Gather**: padded variants `index_select` + `index_copy_` into the padded buffer | yes (S2) |
| **Gather**: CP reads `X[sorted_token_ids[...]]` inside the GEMM kernel | yes (S3a/S3b) |
| Buffer allocation and zero fill (`torch.zeros` for the intermediates and the output) | yes (the stage that allocates) |
| Three GEMMs and the SwiGLU activation | yes (S3a, S3b, S4, S5) |
| **Scatter / combine**: CP's CSR combine kernel; padded variants' unpad `index_select` + `index_add_`; Loop's 60-64 `addcmul_` | yes (S6) |
| Shared expert (+ sigmoid gate for Qwen) | yes (S7) |
| Input creation and its transfer to the GPU; the float64 reference; weight loading | no |
| Triton JIT compilation, cuBLAS initialisation | no (one correctness run and 3 warmup runs per implementation come first) |

**CUDA graph.** Each implementation is run 3 times, captured once with `torch.cuda.graph` on a
static input buffer, replayed `warmup` times, then timed with one event before and one after
`g.replay()`.

| | inside the timed region? |
|---|---|
| **Graph capture**, and the warm runs before it | no |
| Everything the layer launches (router to shared expert) | yes |
| Buffer allocation | no: the graph's buffers are fixed at capture (zero fills are still replayed) |
| Dyn-Pad's readback | **not present**: its capacity is fixed at capture to the measured routing's `max_p M_p`. This is an oracle; a deployment needs the readback or one graph per capacity. |
| CP's guard flag readback | no (read once after the replays; the flag itself is recomputed in every replay) |

Graph replay was measured for N = 1, 8, 32 only in the reference; N = 128 and 512 graph
numbers exist only as the supplementary run of section 6.

## 5. White-box demo

```
.venv-moe/bin/python scripts/whitebox_demo.py [--dump-ir DIR]                  # toy case
.venv-moe/bin/python scripts/whitebox_demo.py --real qwen --tokens 128,512     # same instrumentation, real block
```

It drives the classes of `bench_moe_real.py` unchanged. Saved outputs of the runs quoted
here: `results/reproduce_table6/whitebox/{toy,qwen,deepseek,qwen_uniform,deepseek_uniform}.log`,
IR in `.../ir_toy/`.

Terminology: this repository never expands "CP"; the demo's step (a) shows what the code calls
the CP record, the JSON written by `generalized-gemm-nest-report` that the Triton generator
reads. If the paper's "Counterfactual Partitioning" names a derivation beyond that record, it
is not in this repository and the demo does not show it.

Toy case: E = 4 experts, 8 tokens, top-2, d_model = 4, d_ff = 8. The gate/up GEMM (E = 4,
N = 8, K = 4) is exactly the shape the record verifies; the down GEMM (N = 4, K = 8) is a
shape override like every benchmark shape.

**(a) Record and CSR.** The record states: nest `moe_grouped.mlir:13:3`, status
`VERIFIED_NOT_MAPPED`, update `C[h] := C[h] + A[f] * B[g]` on f32, axes P/I/J/K = levels
0/1/2/3, group axis P of extent 4, the row extent `M_p` = argument 3 with scope [0, 128], views
A = [P, I, K], B = [P, K, J], C = [P, I, J], computation and domain tiers VERIFIED (finite and
symbolic), reassociation permitted by the source flag (the float reorder fact itself is
REFUTED), and the separation of A/C and B/C as *authorized assumptions*, not proofs. From the
routing the dispatch derives two CSR layers:

```
group_rows    M_p   = [8, 5, 3, 0]
group_offsets       = [0, 8, 13, 16]
sorted_token_ids    = [0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7]      expert -> rows (the GEMMs)
src[t * top_k + j]  = [0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15]  token -> rows (the combine)
rows computed: CP compact 16 | Dyn-Pad 4 * 8 = 32 | Static-Pad 32 | Loop 32
```

**(b) Lowering.** The demo prints the source nest, the header of each generated module, the
launch configuration and the compiled IR. For the toy case one bucket is launched
(`m1_16`: BLOCK_M 16, BLOCK_N 16, BLOCK_K 16, 4 warps) with a fixed-length worklist of 4
items, 3 alive and 1 parked (the empty expert), grid (4, 1) per GEMM. The kernel compiles to
208 lines of TTIR, 216 of TTGIR, 347 of LLVM IR and 426 of PTX for sm75, with one
`tt.dot : tensor<16x16xf32> * tensor<16x16xf32>` lowered to 32 `fma.rn.f32`, 12 `ld.global`
and 2 `st.global`. `--dump-ir` writes all four IRs per kernel.

**(c) Time.** GPU time per kernel comes from `torch.profiler` (10 profiled runs); the total is
the benchmark's own CUDA-event timer without the profiler; "launch & sync" is the remainder,
i.e. the time the GPU spent in no kernel.

| toy case (ms) | CP | Dyn-Pad |
|---|---|---|
| compute (GEMM + elementwise) | 0.024 (2.2 %) | 0.026 (2.5 %) |
| memory (gather, scatter, sort, index, memcpy) | 0.102 (9.3 %) | 0.077 (7.4 %) |
| launch & sync (GPU idle) | 0.971 (88.5 %) | 0.939 (90.1 %) |
| event total | 1.098 | 1.042 |
| GPU kernels per run | 68 | 43 |

At this size the layer is launch-bound for every implementation: the GPU is busy about 10 % of
the time. The classification is by kernel name (the rule is `classify()` in the script) and
the full per-kernel list is printed, so the grouping can be checked.

## 6. Performance Analysis: why Dyn-Pad beats CP in some eager cells at N = 128 and 512

### The cells

In the reference CSV, Dyn-Pad is faster than CP in 5 of the 12 eager cells with N >= 128; CP
wins the other 7 by 1.24x-4.37x, and all 18 eager cells with N <= 32. The five:

| model | routing | N | max M_p | CP ms | Dyn-Pad ms | Dyn-Pad / CP | S2 dispatch CP / Dyn | S3-S5 GEMMs CP / Dyn | S6 combine CP / Dyn |
|---|---|---|---|---|---|---|---|---|---|
| qwen | wikitext | 128 | 19 | 7.996 | 6.450 | 0.81x | 1.238 / 0.477 | 5.582 / 4.757 | 0.012 / 0.071 |
| qwen | wikitext | 512 | 58 | 12.799 | 11.485 | 0.90x | 1.235 / 0.635 | 7.870 / 6.937 | 0.050 / 0.275 |
| qwen | uniform | 512 | 46 | 12.745 | 11.250 | 0.88x | 1.213 / 0.585 | 7.859 / 6.754 | 0.050 / 0.277 |
| deepseek | wikitext | 128 | 27 | 8.021 | 6.438 | 0.80x | 1.219 / 0.475 | 6.115 / 5.198 | 0.018 / 0.100 |
| deepseek | uniform | 128 | 22 | 7.959 | 6.378 | 0.80x | 1.210 / 0.469 | 6.058 / 5.144 | 0.018 / 0.101 |

The gap (1.3-1.6 ms) splits about evenly: 0.60-0.76 ms in dispatch and 0.83-1.11 ms in the
three GEMMs, with 0.06-0.23 ms going the other way in the combine. All five cells have balanced
routing: no empty expert, and Dyn-Pad pads only 1.35x-2.25x the routed rows.

### Cause 1: CP is not padding-free at the tile level

A program of the generated kernel computes a whole `BLOCK_M x BLOCK_N` tile. Rows past `M_p`
are loaded as zeros (`mask=..., other=0.0`) but still go through `tl.dot`, so a group costs
`ceil(M_p / BLOCK_M) * BLOCK_M` row slots, with BLOCK_M = 16 / 64 / 128 for the three buckets.
With balanced routing most groups sit well below their bucket's block size:

| cell | routed rows R | CP row slots | Dyn-Pad rows (E x max M_p) |
|---|---|---|---|
| qwen wikitext 128 | 512 | 1008 (1.97x): 59 groups in `m1_16` (493 rows -> 944 slots) | 1140 (2.23x) |
| qwen wikitext 512 | 2048 | 3696 (1.80x): 57 groups in `m17_64` (2006 rows -> 3648 slots) | 3480 (1.70x) |
| qwen uniform 512 | 2048 | 3840 (1.88x) | 2760 (1.35x) |
| deepseek wikitext 128 | 768 | 1648 (2.15x) | 1728 (2.25x) |
| deepseek uniform 128 | 768 | 1408 (1.83x) | 1408 (1.83x) |

In these cells CP does as much GEMM work as Dyn-Pad, in two of them more. Its advantage in
rows computed exists only when the routing is skewed (Zipf: Dyn-Pad pads 10x-14x and loses by
2.3x-4.4x) or when one expert is much larger than the median.

### Cause 2: per row slot, cuBLAS is faster than the generated kernel in these capacity ranges

Routed GEMMs alone, GPU kernel time from the profiler (`whitebox/{qwen,deepseek}.log` and
`whitebox/{qwen,deepseek}_uniform.log`):

| cell | CP kernels ms | Dyn-Pad `bmm` ms | CP TFLOP/s over its slots | Dyn-Pad TFLOP/s over its rows | cuBLAS kernel |
|---|---|---|---|---|---|
| qwen wikitext 128 | 5.459 | 4.650 | 3.19 | 4.24 | `volta_sgemm_128x32_nn` (capacity 17-32) |
| qwen wikitext 512 | 7.476 | 6.719 | 8.55 | 8.96 | `volta_sgemm_64x64_nn` (capacity 33-64) |
| qwen uniform 512 | 7.288 | 6.558 | 9.12 | 7.28 | `volta_sgemm_64x64_nn` (capacity 33-64) |
| deepseek wikitext 128 | 5.918 | 5.040 | 4.82 | 5.93 | `volta_sgemm_128x32_nn` |
| deepseek uniform 128 | 5.853 | 5.002 | 4.16 | 4.87 | `volta_sgemm_128x32_nn` |
| deepseek wikitext 512 (CP wins) | 9.618 | 13.157 | 8.63 | 7.74 | `volta_sgemm_64x64_nn` (capacity 65-128) |

The generated kernel is a plain tiled loop: BLOCK_N = 64, BLOCK_K = 32, one `tl.dot` per K
step with `input_precision="ieee"`, which on sm75 lowers to chains of scalar `fma.rn.f32`
(256 in `m1_16`, 1024 in `m17_64` and `m65_128`), and it gathers the A tile through
`sorted_token_ids` in every K step. The `m1_16` bucket is the slow one: 3.2-4.8 TFLOP/s
against 8.6-9.1 for `m17_64`. It is where most groups land at N = 128. In four of the five
cells cuBLAS is 5-25 % faster per row it computes; in the fifth (Qwen, uniform, N = 512) the
generated kernel is faster per slot (9.12 against 7.28 TFLOP/s) and loses only because it
computes 3840 slots against Dyn-Pad's 2760 rows (cause 1).

The comparison flips with the capacity because `torch.bmm` is a step function of it
(section 7 of `results/moe_real_qwen_deepseek.md`, `bench_bmm_capacity.py`): the three GEMMs
together cost 4.7-5.2 ms for capacity 17-32, 6.6-7.8 ms for 33-64, 12.8-15.0 ms for 65-128,
and 14.4-15.6 ms for 15-16 (Qwen to DeepSeek). The five cells have capacity 19, 58, 46, 27 and 22: all in the two
cheapest steps. DeepSeek at N = 512 has capacity 65-92 and CP wins by 1.24x-1.29x; Qwen
uniform N = 128 has capacity 15 and CP wins by 2.13x.

### Cause 3: CP's dispatch launches more small kernels

S2 is 1.21-1.24 ms for CP against 0.47-0.64 ms for Dyn-Pad, in spite of Dyn-Pad's readback.
The profiler counts 116-121 GPU kernels per CP run against 45-50 for Dyn-Pad (81 against 25
in the gather/scatter/sort/index class). CP's extra ones build the fixed-length worklists
without a readback (per bucket: gather the counts, compare, a stable sort of the alive mask,
two index operations, a `where`), compute the guard flag, and fill three zeroed buffers. Each
is microseconds of GPU time; the cost is the host launching them: 0.62-0.65 ms inside
`cudaLaunchKernel` per CP run (91-94 launches) against 0.29-0.34 ms (39-42 launches).
Launching a bucket whose items are all parked is cheap by comparison: 0.009-0.016 ms of GPU
time for its three launches (`m1_16` and `m65_128` in `whitebox/qwen_uniform.log`).

This is the part a CUDA graph removes, and the part that follows host load (section 3).

### Does a CUDA graph change the verdict? (supplementary run, not part of Table 6)

`bench_moe_real.py --tokens 128,512 --graph-tokens 128,512`, 2026-11-29, output in
`results/reproduce_table6/graph_large/`:

| cell | CP graph ms | Dyn-Pad graph ms (oracle capacity) | Dyn-Pad / CP | CP eager / graph |
|---|---|---|---|---|
| qwen wikitext 128 | 6.724 | 5.888 | 0.88x | 1.23x |
| qwen wikitext 512 | 11.580 | 10.980 | 0.95x | 1.11x |
| qwen uniform 512 | 11.662 | 10.905 | 0.94x | 1.11x |
| deepseek wikitext 128 | 6.770 | 5.919 | 0.87x | 1.22x |
| deepseek uniform 128 | 6.742 | 5.864 | 0.87x | 1.23x |

Graph replay narrows the gap (0.80-0.90x becomes 0.87-0.95x) but Dyn-Pad stays ahead in the
same five cells, so launch overhead (cause 3) is not the whole story: what remains is causes 1
and 2. Two qualifications. Dyn-Pad's graph is the oracle of section 4: it is valid for one
capacity only. And in the other seven cells of this run CP is ahead by 1.32x-4.73x.

### Summary

Dyn-Pad wins exactly where three conditions hold together: the routing is balanced enough
that padding to `max_p M_p` costs under about 2.3x; that capacity falls in one of cuBLAS's two
cheap steps (17-32 or 33-64); and the run is eager or uses an oracle graph. Then CP's
tile-level rounding gives away its work advantage, its kernel is 5-25 % slower per row slot in
four of the five cells, and its sync-free dispatch costs 0.6-0.8 ms more than the one readback
it avoids. Not
measured here, so not claimed: whether other bucket thresholds or block sizes would change
this.

## 7. Limits

- Table 6's LaTeX is not in the repository; the reference is the committed CSV, confirmed by the
  author as the table's source (section 1). The paper's own cells are not compared.
- The kernels' shapes at benchmark size are not covered by a record (the record is E = 4,
  N = 8, K = 4, `M_p` in [0, 128]): the benchmark is performance evidence, not verification.
  The record's separation facts are authorizations, checked at run time by the guard.
- One GPU, one cuBLAS build. The capacity steps and kernel names of section 6 belong to this
  RTX 2080 SUPER with torch 2.12.0+cu130 and may differ elsewhere.
- The DeepSeek cross-check runs the repository's unmodified `modeling_deepseek.py`
  (remote code) under transformers 4.36.2; the Qwen one uses transformers 5.24.1's own module.
- Profiler numbers (sections 5c and 6) are GPU kernel durations from `torch.profiler`; the
  totals they are compared with are unprofiled. They were taken on 2026-11-29 with unrelated
  jobs running on the host (load average 4-14), when CP's eager dispatch measured 1.5-1.9 ms
  instead of the reference's 1.2 ms; GPU kernel times are not affected by that, the "launch &
  sync" remainder is.
- `scripts/`, `REPRODUCE.md` and `results/reproduce_table6/` are newer than the pinned commit.

## 8. White-box trace of the termination driver (`--log`)

Separate from Table 6: this is the G2a termination analysis, and `--log` exists in
`generalized-gemm-termination-report` only (`research/generalized-gemm/TerminationReport.cpp`).
The other `generalized-gemm-*-report` drivers have no such option. The driver must be built
from a source tree that has the option:

```
ninja -C build generalized-gemm-termination-report
T=build/research/generalized-gemm/generalized-gemm-termination-report
F=research/generalized-gemm/test/fuzz/data/triples_ab/stress/multi_var.mlir
```

### The three modes

| Invocation | stdout | Trace | Use |
|---|---|---|---|
| no `--log` | the JSON array, nothing else | none | automation, `lit`, the measurement scripts |
| `--log=<path>` | the JSON array, unchanged | written to `<path>`, flushed after every line | following a run with `tail -f`, keeping an audit file |
| `--log=-` | the trace lines and the JSON, interleaved | on stdout | watching one run in a terminal |

With `--log=-` stdout is no longer a JSON document. To parse the JSON, use `--log=<path>`, or
drop the trace lines first (`grep -v '^\[gg-term\]'`). The file of `--log=<path>` is truncated
when the run starts. A trace file that cannot be opened, or a line that cannot be written, is
an error on stderr and exit code 3; the run does not go on without its trace.

The trace is made around the solver boundary (`SmtBackend`) and from the finished result. The
proposers and the checker do not know of it, and it changes no answer: on `multi_var_4` the
JSON is byte-identical with and without `--log=<path>`.

### What a trace holds

Every line starts with `[gg-term]` and holds `key=value` fields; text values are quoted.

| Line | When | Fields |
|---|---|---|
| `event=run` | once, at the start | `input`, `solver`, `rlimit`, `timeout_ms`, `max_proposer_queries`, `max_checker_queries`, `scope`, `authorize` |
| `fn=F event=begin` | per function | `fingerprint`, `supported` |
| `fn=F q=N stage=...` | per solver query, as it is answered | `stage`, `digest`, `bytes`, `want_model`, `rlimit`, `timeout_ms`, `answer`, `ms`, `detail` |
| `fn=F q=N model ...` | after a `SAT` query that asked for a model | every constant the solver assigned, in decimal |
| `fn=F event=obligation` | per checker record, after the analysis | `id` (O0 to O7), `location`, `expected`, `result`, `discharged`, `digest`, `evidence` |
| `fn=F event=stop` | three per function (UB, UNDERSPECIFIED, MODEL_LIMIT) | `kind`, `status`, `sites`, `discharged`, `replayed_entry` if one was found, `detail` |
| `fn=F event=witness` | only for a refuted function | `replayed=cycle`, `parameters`, `prefix`, `period` |
| `fn=F event=verdict` | per function, last | `verdict`, `status`, `q_total`, `q_proposer`, `sat`, `unsat`, `unknown`, `rank_candidates`, `invariants_kept`, `obligations`, `reason`, `proposal_failure`, `conflict` |

- `q` counts the queries of one function from 1, in the order they were asked.
- `stage` is the comment the library puts first in the script: `domain` (the parameter domain
  is not empty), `proposal` (the untrusted search: Houdini and ranks), or an obligation of the
  checker such as `O2 L0`.
- `digest` is the first 16 hex digits of the SHA-256 of the script. An `event=obligation` line
  and the query that asked it carry the same digest. O0 records are structural, have no
  script, and show `digest=-`.
- `answer` is `SAT`, `UNSAT` or `UNKNOWN`. For `UNKNOWN`, `detail` is the solver's own reason
  (a timeout, the resource limit, a refused script, a solver error).
- `q_total` is every query of the function; `q_proposer` is the `proposal.queries` of the JSON.

Lines of one run (2026-12-12, `multi_var_4`, z3 4.13.3; 106 lines, 54 of them queries):

```
[gg-term] fn=multi_var_4 q=1 stage="domain" digest=a562f05883e708dc bytes=83 want_model=0 rlimit=20000000 timeout_ms=10000 answer=SAT ms=5 detail=""
[gg-term] fn=multi_var_4 q=32 stage="O2 L0" digest=393893ea1107abf7 bytes=82 want_model=1 rlimit=20000000 timeout_ms=10000 answer=UNSAT ms=1 detail=""
[gg-term] fn=multi_var_4 event=obligation id=O2 location="L0" expected=unsat result=unsat discharged=1 digest=393893ea1107abf7 evidence=""
[gg-term] fn=multi_var_4 event=verdict verdict=PROVEN_TERMINATING status=PROVEN q_total=54 q_proposer=29 sat=17 unsat=37 unknown=0 rank_candidates=1 invariants_kept=57 obligations=31 reason="O0-O7 discharged" proposal_failure="" conflict=""
```

### Commands

Following a run as it goes:

```
# terminal A
$T $F --function=multi_var_8 --log=/tmp/mv8.trace > mv8.json
# terminal B
tail -f /tmp/mv8.trace
tail -f /tmp/mv8.trace | grep --line-buffered -v ' model '     # without the assignments
```

Auditing a trace afterwards:

```
grep 'event=verdict' /tmp/mv8.trace                 # the verdict and the query counts
grep 'answer=UNKNOWN' /tmp/mv8.trace                # queries the solver gave up on, with its reason
grep ' model ' /tmp/mv8.trace                       # counterexamples: every model the solver returned
grep 'event=witness' /tmp/mv8.trace                 # a replayed nontermination witness, if any
grep 'event=obligation' /tmp/mv8.trace              # the checker's O0 to O7
grep 'event=obligation' /tmp/mv8.trace | grep -v 'discharged=1'   # obligations not discharged
grep 393893ea1107abf7 /tmp/mv8.trace                # one digest: the obligation and its query
$T $F --function=multi_var_4 --log=- | grep -v '^\[gg-term\]'     # the JSON alone
```

### What the trace does not hold

- The queries of the proposers are all `stage="proposal"`: the trace does not say which cut,
  or whether a query belongs to the invariant search or to a rank.
- The replays of single entries are not traced; only the witness the analysis ended with.
- `rlimit` is the limit that was set. What a query used of it is not reported by the backend.
- The scripts themselves are not in the trace, only their digests. The checker's scripts are
  in the JSON with `--print-scripts`.

## 9. The SV-COMP 2026 termination run (gemm-opt as a termination verifier)

Separate from Table 6. What follows was measured on one machine (Intel Core i7-9700KF, 8 cores,
29.4 GB, Ubuntu 26.04.1, Linux 7.0.0-44) on 2026-12-23 and 2026-12-24. The scripts are in
`research/generalized-gemm/scripts/svcomp/`; its `README.md` says what each record holds.

### Dependencies

Versions are those the run of the release candidate (tag `v0.5-svcomp26-rc1`) recorded in its
`provenance/manifest.json`; another version is not known to give the same answers.

| | |
|---|---|
| C++ compiler, build | g++ 15.2.0, cmake 4.2.3, ninja 1.11.1 |
| LLVM / MLIR | 24.0.0git, commit `40546308d47115861f2b068297667827ba33f7f9` (`mlir-opt` and the CMake packages) |
| Z3 | 4.13.3 (the library the driver links, `libz3.so.4`) |
| C front end of `convert.py` | clang 18.1.8 |
| Python | 3.13.9 with pyyaml 6.0.4 |
| benchmark | sv-benchmarks at `7efe28dd29576b46927b7a34e8f742bd90966a75` (tag `svcomp26`) |
| official results | the 100 files `*.xml.bz2` of SV-COMP 2026, C.Termination (25 tools, 4 sub-categories); `score/tables/official-results.sha256` of a run lists their hashes |
| witness validator | UAutomizer 0.3.2 (`Ultimate.py`), with a JDK 21 (Temurin 21.0.13.1+2 was used) |
| limits of the validator | Linux with cgroup v2 and a systemd user session that delegates the `cpu`, `memory` and `pids` controllers (`limited.py`; systemd 259 was used) |

Neither the benchmark, the official result files nor the validator is in this repository.

### Build and tests

```
cmake -S research/generalized-gemm -B build-rc -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DLLVM_DIR=$LLVM_BUILD/lib/cmake/llvm -DMLIR_DIR=$LLVM_BUILD/lib/cmake/mlir
ninja -C build-rc -j4 all polynomial-recurrence/all      # the second target: 9 of the tests need it
(cd build-rc && GG_REQUIRE_LIMITS=1 ctest -j2)           # 43 tests
```

Time: 43 tests, about 66 minutes with `-j4`. With `-j4` three tests with a time limit of their
own (`generalized-gemm-synthesis` 900 s, `-termination-replay` 600 s, and one file of
`-lit`) did not pass on 2026-12-23 and passed alone with `-j2` (735 s, 525 s, 331 s). Since
2026-12-31 the limit of `-termination-replay` is 1200 s. The tests of the scripts only:
`ctest -R svcomp` (3 tests, under 15 s).

### Smoke test

```
SV_BENCHMARKS=... OFFICIAL_RESULTS=... MLIR_OPT=$LLVM_BUILD/bin/mlir-opt ULTIMATE_DIR=... JAVA_BIN=... \
  research/generalized-gemm/scripts/svcomp/formal_run.sh . NEW_DIR --limit 1
```

The checkout has to be clean and `NEW_DIR` new. Measured: 19 min 11 s, the driver built again
included; 43 tasks (one of each directory that has a termination task). Expected at the end of
what it prints: the twelve items of the Provenance Protocol each `PRESENT`, the line
`SHA256SUMS: N files hashed again, all as listed`, `FORMAL: all twelve items present`, `exit 0`.
In `NEW_DIR/score/tables/summary.txt` of that run: by-verdict 9 true and 5 false correct, 0
wrong, 23 points. That was without the three options for recursion that the script gives since
2026-12-31. With `--recursion-stack=tabled` 10 true, 5 false and 25 points are expected, and
about 7 minutes more: of the 43 tasks 3 are converted that were refused, `afterrec-1` (proven),
`Ackermann01-1` and `Ackermann02` (unknown after 228 s and 204 s, one after the other because
the directories are). Run with it on 2026-12-31 were the 15 tasks that have an answer (10 true,
5 false, 0 wrong, 25 points); that the other 28 stay unknown, and the 7 minutes, are taken from
other runs. `--mutual-recursion=inline` and `--recursion-returns=slice` change none of the 43. The
validator's answers depend on its time limit and may differ by a task on another machine; a
wrong answer (`wrong true`, `wrong false`) may not appear.

### The whole run

The same command without `--limit`: 1044 tasks in 49 directories, 4 at a time, 900 s of CPU
time a task. The run of the release candidate took 5 h 54 min (21228 s of wall time for the
analyses and validations). It was made before `formal_run.sh` existed, with the same options
but the three for recursion that the script gives since 2026-12-31 (`--mutual-recursion=inline
--recursion-returns=slice --recursion-stack=tabled`), and a validator script outside this
repository; a whole run with those three has not been made.

With `TASK_MEMORY=15GB` (and `TASK_CORES`, default 2) in the environment each analysis runs in a
control group of its own, as the validator does: 900 s of CPU time, that memory and those CPUs
for the driver and everything it starts, and the CPU time and peak memory recorded are the
group's. `JOBS` times `TASK_CORES` CPUs are needed, and `JOBS` times `TASK_MEMORY` must be within the memory of the machine
(the run is refused otherwise; on a machine of 28 GiB that is `JOBS=1` for 15 GB). `formal_run.sh` refuses to start
where a variable `GG_*` is set or `termination.prp` has not the SHA-256 it names (`PROPERTY_SHA256`), lists the property
file with its hash in `provenance/manifest.json` (`hashed_files`), and keeps in `OUT.launch/kernel-oom.txt` what the
kernel ended for lack of memory during the run: its exit code is 3 where that was for lack of memory in the machine
and not by the limit of a group, or where the kernel's log could not be read. The run of the release candidate did not
use this (`RLIMIT_CPU` of the driver process, no limit of memory). Before it starts,
`formal_run.sh` checks that the first line of a small converted program names every option of the conversion,
that the validator is there and that the limits can be put in place.

With `TASK_BUDGET=1` (needs `TASK_MEMORY`) the 900 s are those of a task's conversion (C to MLIR) and analysis
together: each program is converted in a control group of its own and its analysis gets what is left
(`run_termination.py --task-budget`; the README of the scripts says what is recorded). Without it, as in the runs of
the release candidates, the conversion has no limit and its time is not recorded: on 2026-12-28 a run of the
directory `product-lines` was stopped after 3 h 49 min of CPU time in the conversion of its first 19 files.
`SUBSETS=other` runs the 9 directories of ECA, Floats, ProductLines and Sequentialized (1104 tasks of the official
sub-category Other) instead of the 49; `SV_BENCHMARKS` has to hold them.
`SUBSETS=all` runs both, the 2148 tasks, in one run. Since 2026-12-29 `TASK_BUDGET=1` holds for the writing of the
witness, too (the README of the scripts): for an answer false of a program with several loops the exporter
compiles and runs the C program (`cycle.py`; `clang -m32 --rtlib=compiler-rt`, so the 32-bit C library has to be
installed, `libc6-dev-i386` on Ubuntu, and clang's `libclang_rt.builtins-i386.a`). `--witness-no-run` after `OUT_DIR`
leaves that out: no C program is run, and those answers have no witness.

### Validation again, with limits on the whole process tree

```
V="python3 $S/validate_uautomizer.py --ultimate $ULTIMATE_DIR --java-bin $JAVA_BIN"
python3 $S/revalidate.py RUN_DIR NEW_DIR --property $SV_BENCHMARKS/c/properties/termination.prp \
  --validator "$V" --describe-cmd "$V describe" --jobs 3 \
  --score-cmd "python3 $S/score.py all $OFFICIAL_RESULTS {scored} {out}"
```

Measured on the 509 witnesses of the run of the release candidate: 1 h 22 min. `RUN_DIR` is
only read.

### Checking a result directory

```
python3 $S/provenance.py verify RUN_DIR --read-only     # hashes every listed file again
(cd REVALIDATED_DIR && sha256sum -c --quiet SHA256SUMS)
```

### Where each number is

| quantity | file of a run directory |
|---|---|
| tasks run, answer and outcome of each | `scored.tsv`; tasks not run: `left-out.tsv` |
| correct, wrong and unknown answers and the points, under each of the three rules | `score/tables/summary.txt` |
| meta-category score and rank among the official tools | `score/by-verdict/`, `score/official-rule/`, `score/all-validated/` (`rank_meta.log`, line `gemm-opt*`) |
| reasons of the answers that are not a proof | column `bucket` of `scored.tsv` |
| witnesses confirmed, per kind | column `validation` of `scored.tsv`; after a validation again: `validations.tsv` |
| CPU time, wall time, peak memory of each task | `provenance/tasks.tsv` |
| versions, machine, options | `provenance/manifest.json` |

The numbering of the paper's tables is not known in this repository (its text is kept
elsewhere), so this table is by quantity and not by table number.

### Results so far

| | by-verdict | official-rule | all-validated |
|---|---|---|---|
| release candidate, validator limited per process (`ulimit -t`) | 978 points, meta 2206 | 913, meta 2080 | 675, meta 1663 |
| the same answers and witnesses, validator limited per process tree (2 CPUs, 7 GB, 90 s / 300 s) | 978, meta 2206 | 913, meta 2080 | 673, meta 1662 |

1043 tasks scored, 0 wrong answers in both. Under the limits on the tree 14 validations of
correctness witnesses ended at 300 s of CPU time; one of them (`loop-simple/nested_5.c`) had
confirmed its witness before, after 482 s. The 80 violation witnesses gave the same results
(55 confirmed). `official-rule` is the rule of SV-COMP 2026 for this category and asks for no
correctness witness; it did not change. The official score of AProVE there is 2074.

### Limits

- The run was not made with BenchExec, nor on the competition's machines; the time limit is
  CPU time of the driver process, and its memory is recorded and not limited.
- One validator (UAutomizer 0.3.2). The competition's validation uses several.
- `limited.py` needs the delegation named above; without it nothing is validated (`NOT_LIMITED`).
