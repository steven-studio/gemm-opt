#!/usr/bin/env python3
"""End-to-end single MoE FFN layer: CP padding-free grouped GEMMs vs padded batched cuBLAS
vs per-expert cuBLAS loops, eager and under CUDA-graph replay.

  python3 bench_moe_e2e.py [RECORD.json] [--out results] [--configs large,small]
                           [--tokens 1,8,32,128,512] [--graph-tokens 1,8,32]
                           [--rounds 6] [--iters 10] [--warmup 3]

The layer (fp32, like the generated kernels), E = 64 experts, top_k = 6, SwiGLU experts:
    logits = x @ Wr + bias;  (idx, g) = top-k, g = softmax over the k logits
    h      = x_t @ Wgu[e]            [d_model -> 2 * d_ff]   (gate | up, one GEMM)
    a      = silu(h[:, :d_ff]) * h[:, d_ff:]
    y      = a @ Wd[e]               [d_ff -> d_model]
    out_t  = sum_j g[t, j] * y[t, j]
  configs: large d_model = 2048, d_ff = 1408 (gate|up width 2816); small d_model = d_ff = 1024.

Six stages, timed with CUDA events at the stage boundaries (the span between two events
includes the host work in between, so the six stages add up to the event total; the host
wall clock of the same iteration is recorded too):
  S1 router GEMM + top-k + softmax          (the same code in every implementation)
  S2 dispatch (sort by expert, counts, offsets, worklist; B: + pad)
  S3 gate & up projection   S4 SwiGLU   S5 down projection
  S6 combine (weighted, back in token order; B: + unpad)

Implementations, on the same inputs and the same routing. "host syncs" = device-to-host
readbacks the control flow depends on; an implementation with one cannot be captured in
a CUDA graph (the launches of a graph are fixed at capture) and blocks the host.

  no host sync (capturable):
  ours_nosync  the generated CP kernels (default buckets BLOCK_M 16/64/128, generated with
               --skip-empty-items), compact rows, no padding. The worklist of each bucket
               is built on the device with a fixed length (an upper bound from N and
               top_k); unused items are parked past every group and return at once. Guards:
               memory disjointness on the host (pointer arithmetic, no readback), the id
               range and the row counts as a device flag read after the layer (deferred).
  B_static     padded batched cuBLAS, static worst-case capacity CAP = N tokens.
  A_nosync     a loop over all 64 experts on all N tokens (2 cuBLAS SGEMMs per expert),
               the result weighted by a dense gate matrix that is 0 off the top-k.

  with host syncs (not capturable as written):
  B_dynamic    padded batched cuBLAS, capacity = max_p M_p: 1 readback to size the buffers.
  ours         the generator's own dispatcher with its run-time guards: 1 readback per
               grouped GEMM (row counts, offsets, id range), a host worklist. An expert
               with more than 128 rows (the record's scope) is run as ceil(M_p/128) calls.
  ours_ng      ours with check_inputs=False.
  A_oracle_host_sync  rows sorted by expert, one SGEMM per non-empty expert: 1 readback of
               the 64 counts, then data-dependent launches. Shown as an oracle only.

CUDA graph: each capturable implementation is captured once per (config, routing, N) with
torch.cuda.graph and replayed. B_dynamic is captured with the capacity of the measured
routing (an oracle: a real deployment needs the readback, or one graph per capacity).

Run-time guard, measured directly: CUDA events (and the host clock) around the generated
module's own check_disjoint + id-range readback + check_token_ids, with the arguments of
each grouped GEMM; and around ours_nosync's deferred guard.

The kernels' shape (E, N, K) is set through the generator's API as bench_large.py does;
no record exists at this size, so this is performance evidence, not verification.
Routing: the router is real; its bias is 0 (uniform) or log p_e with p_e ~ rank^-1.2
(Zipf), so the top-k picks follow that load.
"""

import argparse
import csv
import dataclasses
import json
import os
import statistics
import sys
import time

import torch
import triton
import triton.language as tl

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import grouped_gemm_triton as gen  # noqa: E402
from bench_block_m import load  # noqa: E402

E, TOPK = 64, 6
CONFIGS = {"large": (2048, 1408), "small": (1024, 1024)}
STAGES = ("router", "dispatch", "gemm1", "act", "gemm2", "combine")
DEV = "cuda"
PARKED = 1 << 30      # First row of an unused work item: past every group.
SYNCS = {"ours_nosync": 0, "B_static": 0, "A_nosync": 0, "B_dynamic": 1, "ours": 2, "ours_ng": 2,
         "A_oracle_host_sync": 1}
MAIN = ("ours_nosync", "B_static", "B_dynamic", "A_nosync")
ORDER = ("ours_nosync", "B_static", "B_dynamic", "A_nosync", "ours", "ours_ng", "A_oracle_host_sync")


@triton.jit
def combine_csr_kernel(out_ptr, y_ptr, src_ptr, g_ptr, stride_om, stride_on, stride_ym, stride_yn,
                       N: tl.constexpr, TOPK: tl.constexpr, BLOCK_N: tl.constexpr):
    """out[t, :] = sum_j g[t, j] * y[src[t, j], :]: one program per (output row, column
    block), the row's bucket added in slot order, each cell written once."""
    t = tl.program_id(0)
    offs_n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs_n < N
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for j in tl.static_range(TOPK):
        s = tl.load(src_ptr + t * TOPK + j)
        g = tl.load(g_ptr + t * TOPK + j)
        acc += g * tl.load(y_ptr + s.to(tl.int64) * stride_ym + offs_n * stride_yn, mask=mask, other=0.0)
    tl.store(out_ptr + t.to(tl.int64) * stride_om + offs_n * stride_on, acc, mask=mask)


def generate_kernels(record, kdir, tag, n, k, skip_empty_items):
    """The generator's module for (E, n, k): everything but the shape from the record."""
    with open(record) as f:
        g0 = gen.read_record(json.load(f))
    g = dataclasses.replace(g0, groups=E, n=n, k=k, buckets=[])
    g.buckets = gen.make_buckets(g, [16, 64], None)
    mode = (f"\n# SHAPE OVERRIDE (bench_moe_e2e.py): E = {E}, N = {n}, K = {k} replace the record's "
            f"E = {g0.groups}, N = {g0.n}, K = {g0.k}.\n# This shape is NOT covered by the record: "
            f"performance only. Everything else is the record's.")
    if skip_empty_items:
        mode += "\n# --skip-empty-items: an item past its group's rows returns at once."
    path = os.path.join(kdir, f"kernels_{tag}.py")
    with open(path, "w") as f:
        f.write(gen.generate(g, mode, skip_empty_items))
    return load(path, f"k_{tag}")


class Layer:
    def __init__(self, d, dff, seed, zipf_s):
        self.d, self.dff = d, dff
        g = torch.Generator().manual_seed(seed)
        self.wr = (torch.randn(d, E, generator=g) / d ** 0.5).to(DEV)
        self.wgu = (torch.randn(E, d, 2 * dff, generator=g) / d ** 0.5).to(DEV)
        self.wd = (torch.randn(E, dff, d, generator=g) / dff ** 0.5).to(DEV)
        rank = torch.randperm(E, generator=g).double() + 1
        p = rank ** -zipf_s
        self.bias_zipf = torch.log(p / p.sum()).float().to(DEV)
        self.bias_uniform = torch.zeros(E, device=DEV)
        self.bias = self.bias_uniform

    def router(self, x):
        logits = torch.addmm(self.bias, x, self.wr)
        topv, topi = torch.topk(logits, TOPK, dim=1)
        return topi, torch.softmax(topv, dim=1)

    def swiglu(self, h):
        return torch.nn.functional.silu(h[..., :self.dff]) * h[..., self.dff:]


def sort_by_expert(topi):
    """Rows (t, j) sorted by expert, stable: perm, the token of each sorted row, counts.
    No readback (index_add instead of bincount, which reads the maximum back)."""
    flat = topi.reshape(-1)
    perm = torch.sort(flat, stable=True).indices
    counts = torch.zeros(E, dtype=torch.int64, device=DEV).index_add_(0, flat, torch.ones_like(flat))
    return flat, perm, torch.div(perm, TOPK, rounding_mode="floor"), counts


class LoopOracle:
    name = "A_oracle_host_sync"

    def __init__(self, layer):
        self.l = layer

    def run(self, x, mark):
        l = self.l
        topi, g = l.router(x)
        mark()
        _, perm, tok, counts = sort_by_expert(topi)
        rows = counts.tolist()
        xs = x.index_select(0, tok)
        gs = g.reshape(-1)[perm]
        mark()
        R = xs.shape[0]
        h = torch.empty(R, 2 * l.dff, device=DEV)
        o = 0
        for e, m in enumerate(rows):
            if m:
                torch.matmul(xs[o:o + m], l.wgu[e], out=h[o:o + m])
                o += m
        mark()
        a = l.swiglu(h)
        mark()
        y = torch.empty(R, l.d, device=DEV)
        o = 0
        for e, m in enumerate(rows):
            if m:
                torch.matmul(a[o:o + m], l.wd[e], out=y[o:o + m])
                o += m
        mark()
        out = torch.zeros(x.shape[0], l.d, device=DEV).index_add_(0, tok, y * gs[:, None])
        mark()
        return out


class LoopNoSync:
    """Every expert on every token; the gate is 0 where the expert was not picked."""
    name = "A_nosync"

    def __init__(self, layer):
        self.l = layer

    def run(self, x, mark):
        l = self.l
        topi, g = l.router(x)
        mark()
        gd = torch.zeros(x.shape[0], E, device=DEV).scatter_(1, topi, g)
        mark()
        h = [torch.matmul(x, l.wgu[e]) for e in range(E)]
        mark()
        a = [l.swiglu(v) for v in h]
        mark()
        y = [torch.matmul(v, l.wd[e]) for e, v in enumerate(a)]
        mark()
        out = torch.zeros(x.shape[0], l.d, device=DEV)
        for e, v in enumerate(y):
            out.addcmul_(v, gd[:, e:e + 1])
        mark()
        return out


class PaddedCublas:
    """B_static (capacity N), B_dynamic (capacity max_p M_p, read back; or `cap` given)."""

    def __init__(self, layer, static):
        self.l, self.static = layer, static
        self.name = "B_static" if static else "B_dynamic"
        self.cap = None      # B_dynamic under a graph: the capacity fixed at capture.

    def run(self, x, mark):
        l = self.l
        topi, g = l.router(x)
        mark()
        flat, perm, tok, counts = sort_by_expert(topi)
        if self.static:
            cap = x.shape[0]
        else:
            cap = self.cap if self.cap is not None else int(counts.max().item())
        R = perm.numel()
        grp = flat[perm]
        start = torch.cumsum(counts, 0) - counts
        dst = grp * cap + (torch.arange(R, device=DEV) - start[grp])
        xp = torch.zeros(E * cap, l.d, device=DEV)
        xp.index_copy_(0, dst, x.index_select(0, tok))
        gs = g.reshape(-1)[perm]
        mark()
        h = torch.bmm(xp.view(E, cap, l.d), l.wgu)
        mark()
        a = l.swiglu(h)
        mark()
        y = torch.bmm(a, l.wd)
        mark()
        out = torch.zeros(x.shape[0], l.d, device=DEV).index_add_(
            0, tok, y.view(E * cap, l.d).index_select(0, dst) * gs[:, None])
        mark()
        return out


def combine(l, x, y, src, g):
    out = torch.empty(x.shape[0], l.d, device=DEV)
    combine_csr_kernel[(x.shape[0], triton.cdiv(l.d, 256))](
        out, y, src, g, out.stride(0), out.stride(1), y.stride(0), y.stride(1),
        N=l.d, TOPK=TOPK, BLOCK_N=256)
    return out


class Ours:
    """CP compact kernels through the generator's dispatcher (host readbacks) + CSR combine."""

    def __init__(self, layer, k1, k2, guards):
        self.l, self.k1, self.k2, self.guards = layer, k1, k2, guards
        self.name = "ours" if guards else "ours_ng"
        self.hi = k1.M_SCOPE[1]
        assert k2.M_SCOPE == k1.M_SCOPE
        self.passes = 1

    def dispatch(self, x, topi):
        hi = self.hi
        # Layer 1 (expert -> rows): counts, offsets, the tokens sorted by expert.
        # Layer 2 (token -> rows): where each (t, j) went, for the combine.
        _, perm, tok, counts = sort_by_expert(topi)
        R = perm.numel()
        ar = torch.arange(R, device=DEV, dtype=torch.int32)
        ids = tok.to(torch.int32)
        offs = (torch.cumsum(counts, 0) - counts).to(torch.int32)
        rows = counts.to(torch.int32)
        src = torch.empty(R, device=DEV, dtype=torch.int32)
        src[perm] = ar
        # M_p <= N (a token picks distinct experts): past the scope only when N > hi.
        passes = 1 if x.shape[0] <= hi else -(-int(rows.max().item()) // hi)
        self.passes = passes
        chunks = [(offs, rows)] if passes == 1 else [
            (offs + j * hi, torch.clamp(rows - j * hi, 0, hi)) for j in range(passes)]
        return R, ar, ids, src, chunks

    def run(self, x, mark):
        l = self.l
        topi, g = l.router(x)
        mark()
        R, ar, ids, src, chunks = self.dispatch(x, topi)
        mark()
        h = torch.zeros(R, 2 * l.dff, device=DEV)
        for o, r in chunks:
            self.k1.grouped_gemm(x, l.wgu, h, ids, o, r, check_inputs=self.guards)
        mark()
        a = l.swiglu(h)
        mark()
        y = torch.zeros(R, l.d, device=DEV)
        for o, r in chunks:
            self.k2.grouped_gemm(a, l.wd, y, ar, o, r, check_inputs=self.guards)
        mark()
        out = combine(l, x, y, src, g)
        mark()
        return out

    def guard_only(self, x):
        """The dispatcher's optional guards alone, with each grouped GEMM's arguments:
        (event us, host us) summed over both GEMMs and all calls."""
        l = self.l
        topi, _ = l.router(x)
        R, ar, ids, src, chunks = self.dispatch(x, topi)
        h = torch.zeros(R, 2 * l.dff, device=DEV)
        a = torch.zeros(R, l.dff, device=DEV)
        y = torch.zeros(R, l.d, device=DEV)
        calls = []
        for mod, xx, w, c, ii in ((self.k1, x, l.wgu, h, ids), (self.k2, a, l.wd, y, ar)):
            for o, r in chunks:
                spans = sorted((p, p + m) for p, m in zip(o.tolist(), r.tolist()) if m > 0)
                calls.append((mod, xx, w, c, ii, o, r, spans))
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        t0 = time.perf_counter()
        s.record()
        for mod, xx, w, c, ii, o, r, spans in calls:
            whole = torch.stack(torch.aminmax(ii)).tolist()
            mod.check_disjoint(c, (("X", xx), ("W", w), ("sorted_token_ids", ii),
                                   ("group_offsets", o), ("group_rows", r)))
            mod.check_token_ids(ii, spans, xx.shape[0], whole)
        e.record()
        e.synchronize()
        return s.elapsed_time(e) * 1e3, (time.perf_counter() - t0) * 1e6


class OursNoSync:
    """The same kernels (generated with --skip-empty-items) without any host readback:
    fixed-length worklists built on the device, deferred guard flag."""
    name = "ours_nosync"

    def __init__(self, layer, k1, k2):
        self.l, self.k1, self.k2 = layer, k1, k2
        assert [b[1:4] for b in k1.BUCKETS] == [b[1:4] for b in k2.BUCKETS]
        self.plans = {}
        self.flag = None

    def plan(self, n_tokens):
        """Per bucket: the candidate items (p, first row) and the launch length, from N
        and top_k alone. M_p <= N. The last bucket takes every M_p above its lower bound:
        its items are rows [r0, r0 + BLOCK_M) of one group, BLOCK_M = the scope's 128, the
        work items of ceil(M_p / 128) calls inside the scope."""
        if n_tokens not in self.plans:
            R = n_tokens * TOPK
            out = []
            for i, (name, lo, hi, bm, _, _, _) in enumerate(self.k1.BUCKETS):
                last = i == len(self.k1.BUCKETS) - 1
                top = n_tokens if last else min(hi, n_tokens)
                if top < lo:
                    out.append(None)
                    continue
                r0 = torch.arange(0, top, bm, device=DEV)
                cp = torch.arange(E, device=DEV).repeat_interleave(r0.numel())
                cr = r0.repeat(E)
                length = min(cp.numel(), R // bm + min(E, R // lo))
                out.append((cp, cr, lo, (1 << 40) if last else hi, length))
            self.plans[n_tokens] = out
        return self.plans[n_tokens]

    def worklists(self, counts, n_tokens):
        lists = []
        for pl in self.plan(n_tokens):
            if pl is None:
                lists.append(None)
                continue
            cp, cr, lo, hi, length = pl
            m = counts[cp]
            alive = (m >= lo) & (m <= hi) & (cr < m)
            order = torch.sort((~alive).to(torch.uint8), stable=True).indices[:length]
            wg = cp[order].to(torch.int32)
            wr = torch.where(alive[order], cr[order], PARKED).to(torch.int32)
            lists.append((wg, wr))
        return lists

    def guard(self, x, h, a, y, ids, ar, offs, rows):
        """Deferred guard: buffers disjoint (host pointers, no readback; under a graph the
        buffers are fixed at capture, so the capture-time check holds for every replay),
        ids rows of X and row counts within N as one device flag."""
        l = self.l
        self.k1.check_disjoint(h, (("X", x), ("W", l.wgu), ("sorted_token_ids", ids),
                                   ("group_offsets", offs), ("group_rows", rows)))
        self.k2.check_disjoint(y, (("X", a), ("W", l.wd), ("sorted_token_ids", ar),
                                   ("group_offsets", offs), ("group_rows", rows)))
        lo, hi = torch.aminmax(ids)
        return (lo < 0) | (hi >= x.shape[0]) | (rows.max() > x.shape[0]) | (rows.sum() != ids.numel())

    def launch(self, mod, lists, x, w, c, ids, offs, rows):
        for (name, _, _, bm, bn, bk, warps), wl in zip(mod.BUCKETS, lists):
            if wl is None:
                continue
            wg, wr = wl
            mod.KERNELS[name][(wg.numel(), triton.cdiv(mod.N, bn))](
                x, w, c, ids, offs, wg, wr, rows,
                x.stride(0), x.stride(1), w.stride(0), w.stride(1), w.stride(2),
                c.stride(0), c.stride(1),
                N=mod.N, K=mod.K, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, num_warps=warps)

    def prepare(self, x, topi):
        l = self.l
        _, perm, tok, counts = sort_by_expert(topi)
        R = perm.numel()
        ar = torch.arange(R, device=DEV, dtype=torch.int32)
        ids = tok.to(torch.int32)
        offs = (torch.cumsum(counts, 0) - counts).to(torch.int32)
        rows = counts.to(torch.int32)
        src = torch.empty(R, device=DEV, dtype=torch.int32)
        src[perm] = ar
        lists = self.worklists(counts, x.shape[0])
        h = torch.zeros(R, 2 * l.dff, device=DEV)
        a = torch.empty(R, l.dff, device=DEV)
        y = torch.zeros(R, l.d, device=DEV)
        return ar, ids, offs, rows, src, lists, h, a, y

    def run(self, x, mark):
        l = self.l
        topi, g = l.router(x)
        mark()
        ar, ids, offs, rows, src, lists, h, a, y = self.prepare(x, topi)
        self.flag = self.guard(x, h, a, y, ids, ar, offs, rows)
        mark()
        self.launch(self.k1, lists, x, l.wgu, h, ids, offs, rows)
        mark()
        a.copy_(l.swiglu(h))
        mark()
        self.launch(self.k2, lists, a, l.wd, y, ar, offs, rows)
        mark()
        out = combine(l, x, y, src, g)
        mark()
        return out

    def guard_only(self, x):
        topi, _ = self.l.router(x)
        ar, ids, offs, rows, src, lists, h, a, y = self.prepare(x, topi)
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        t0 = time.perf_counter()
        s.record()
        self.guard(x, h, a, y, ids, ar, offs, rows)
        e.record()
        e.synchronize()
        return s.elapsed_time(e) * 1e3, (time.perf_counter() - t0) * 1e6


def reference(layer, x):
    """float64, a literal per-expert loop over the fp32 router's picks. Also returns how
    many tokens' float64 top-k set differs (near ties) and the gate weights' error."""
    topi, g = layer.router(x)
    logits = torch.addmm(layer.bias.double(), x.double(), layer.wr.double())
    ref_set = torch.topk(logits, TOPK, dim=1).indices.sort(1).values
    flips = int((ref_set != topi.sort(1).values).any(1).sum())
    g64 = torch.softmax(logits.gather(1, topi), dim=1)
    out = torch.zeros(x.shape[0], layer.d, dtype=torch.float64, device=DEV)
    x64 = x.double()
    for e in range(E):
        t, j = torch.nonzero(topi == e, as_tuple=True)
        if t.numel():
            h = x64[t] @ layer.wgu[e].double()
            a = torch.nn.functional.silu(h[:, :layer.dff]) * h[:, layer.dff:]
            out.index_add_(0, t, (a @ layer.wd[e].double()) * g64[t, j][:, None])
    return out, topi, flips, (g.double() - g64).abs().max().item()


def run_once(impl, x):
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(7)]
    k = [1]

    def mark():
        ev[k[0]].record()
        k[0] += 1
    t0 = time.perf_counter()
    ev[0].record()
    out = impl.run(x, mark)
    ev[6].synchronize()
    wall = (time.perf_counter() - t0) * 1e3
    return out, [a.elapsed_time(b) for a, b in zip(ev, ev[1:])], ev[0].elapsed_time(ev[6]), wall


def med(v):
    return statistics.median(v)


def errors(out, ref, scale):
    d = out.double() - ref
    return {"max_abs_err": d.abs().max().item(), "rel_err": (d.norm() / ref.norm()).item(),
            "pass": bool(torch.allclose(out.double(), ref, rtol=1e-4, atol=1e-4 * scale))}


def bench_eager(impls, x, ref, scale, a):
    res = {}
    for im in impls:
        out = None
        for _ in range(a.warmup):
            out = run_once(im, x)[0]
        res[im.name] = {**errors(out, ref, scale), "stages": [[] for _ in STAGES], "total": [], "wall": []}
        del out
    for rnd in range(a.rounds):
        s = rnd % len(impls)
        for im in impls[s:] + impls[:s]:
            r = res[im.name]
            for _ in range(a.iters):
                _, st, tot, wall = run_once(im, x)
                for lst, v in zip(r["stages"], st):
                    lst.append(v)
                r["total"].append(tot)
                r["wall"].append(wall)
    for r in res.values():
        r["stage_ms"] = [med(v) for v in r["stages"]]
        r["total_ms"] = med(r["total"])
        r["wall_ms"] = med(r["wall"])
        r["total_p10"], r["total_p90"] = (sorted(r["total"])[int(q * len(r["total"]))] for q in (0.1, 0.9))
    return res


def bench_graph(impls, x, ref, scale, cap, a):
    """Capture each implementation once on a static input buffer, replay, check, time."""
    res, graphs = {}, []
    for im in impls:
        if isinstance(im, PaddedCublas) and not im.static:
            im.cap = cap
        xb = x.clone()
        for _ in range(3):                       # Compile and warm outside the capture.
            im.run(xb, lambda: None)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = im.run(xb, lambda: None)
        if isinstance(im, PaddedCublas):
            im.cap = None
        xb.copy_(x)
        out.zero_()
        for _ in range(a.warmup):
            g.replay()
        torch.cuda.synchronize()
        res[im.name] = {**errors(out, ref, scale), "total": [], "wall": []}
        if isinstance(im, OursNoSync):
            res[im.name]["guard_flag"] = bool(im.flag.item())
        graphs.append((im.name, g, out, xb))
    for rnd in range(a.rounds):
        s = rnd % len(graphs)
        for name, g, _, _ in graphs[s:] + graphs[:s]:
            r = res[name]
            for _ in range(a.iters):
                s0, e0 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                t0 = time.perf_counter()
                s0.record()
                g.replay()
                e0.record()
                e0.synchronize()
                r["wall"].append((time.perf_counter() - t0) * 1e3)
                r["total"].append(s0.elapsed_time(e0))
    for r in res.values():
        r["total_ms"], r["wall_ms"] = med(r["total"]), med(r["wall"])
    del graphs
    return res


def bench_guard(ours, nosync, x, a):
    out = {}
    for name, im in (("ours", ours), ("ours_nosync", nosync)):
        for _ in range(a.warmup):
            im.guard_only(x)
        s = [im.guard_only(x) for _ in range(a.rounds * a.iters)]
        out[name] = {"event_us": med([v[0] for v in s]), "host_us": med([v[1] for v in s]),
                     "event_p90_us": sorted(v[0] for v in s)[int(0.9 * len(s))]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("record", nargs="?", default=os.path.join(os.path.dirname(HERE), "test", "moe_grouped.record.json"))
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(HERE))), "results"))
    ap.add_argument("--configs", default="large,small")
    ap.add_argument("--tokens", default="1,8,32,128,512")
    ap.add_argument("--graph-tokens", default="1,8,32")
    ap.add_argument("--zipf", type=float, default=1.2)
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=3)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    kdir = os.path.join(a.out, "moe_e2e_generated")
    os.makedirs(kdir, exist_ok=True)
    gpu = torch.cuda.get_device_name()
    env = {"gpu": gpu, "torch": torch.__version__, "cuda": torch.version.cuda, "triton": triton.__version__,
           "python": sys.version.split()[0], "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / 2 ** 30, 1)}
    print(f"GPU {gpu}, torch {torch.__version__} (CUDA {torch.version.cuda}), triton {triton.__version__}, fp32 IEEE")
    print(f"timing: {a.rounds} interleaved rounds x {a.iters} iterations, medians; CUDA events\n")
    tokens = [int(t) for t in a.tokens.split(",")]
    gtokens = [int(t) for t in a.graph_tokens.split(",")]

    results = []
    buckets = scope = None
    for cname in a.configs.split(","):
        d, dff = CONFIGS[cname]
        k = {}
        for tag, n, kk in (("gate_up", 2 * dff, d), ("down", d, dff)):
            for skip in (False, True):
                k[tag, skip] = generate_kernels(a.record, kdir, f"{cname}_{tag}" + ("_skip" if skip else ""), n, kk, skip)
        buckets, scope = k["gate_up", False].BUCKETS, k["gate_up", False].M_SCOPE
        layer = Layer(d, dff, seed=2026, zipf_s=a.zipf)
        ours = Ours(layer, k["gate_up", False], k["down", False], True)
        nosync = OursNoSync(layer, k["gate_up", True], k["down", True])
        bdyn = PaddedCublas(layer, False)
        impls = [nosync, PaddedCublas(layer, True), bdyn, LoopNoSync(layer), ours,
                 Ours(layer, k["gate_up", False], k["down", False], False), LoopOracle(layer)]
        by = {i.name: i for i in impls}
        print(f"== config {cname}: E={E} top_k={TOPK} d_model={d} d_ff={dff} (gate|up {d}->{2 * dff}, down {dff}->{d}); "
              f"buckets {[(b[1], b[2], b[3]) for b in buckets]} (M_p lo, hi, BLOCK_M), scope {scope}")
        for dist in ("zipf", "uniform"):
            layer.bias = layer.bias_zipf if dist == "zipf" else layer.bias_uniform
            for N in tokens:
                x = torch.randn(N, d, generator=torch.Generator().manual_seed(1000 + N)).to(DEV)
                ref, topi, flips, gerr = reference(layer, x)
                counts = torch.bincount(topi.reshape(-1), minlength=E).tolist()
                scale = ref.abs().max().item()
                cfg = {"config": cname, "d_model": d, "d_ff": dff, "dist": dist, "N": N, "rows": N * TOPK,
                       "counts": counts, "max_rows": max(counts), "empty": counts.count(0),
                       "pad_factor": E * max(counts) / (N * TOPK), "pad_factor_static": E * N / (N * TOPK),
                       "topk_flips_vs_f64": flips, "gate_err": gerr, "ref_max_abs": scale}
                cfg["impl"] = bench_eager(impls, x, ref, scale, a)
                cfg["passes"] = ours.passes
                cfg["nosync_guard_flag"] = bool(nosync.flag.item())
                cfg["nosync_items"] = [None if pl is None else pl[4] for pl in nosync.plan(N)]
                cfg["guard"] = bench_guard(ours, nosync, x, a)
                if N in gtokens:
                    cfg["graph"] = bench_graph([by[n] for n in MAIN], x, ref, scale, max(counts), a)
                results.append(cfg)
                t = cfg["impl"]
                line = (f"[{cname} {dist:7s} N={N:4d}] max M_p={max(counts):4d} empty={counts.count(0):2d} | " +
                        " ".join(f"{n}={t[n]['total_ms']:.2f}" for n in ORDER) +
                        f" ms | guard {cfg['guard']['ours']['event_us']:.0f}us / nosync {cfg['guard']['ours_nosync']['event_us']:.0f}us")
                if "graph" in cfg:
                    line += " | graph " + " ".join(f"{n}={cfg['graph'][n]['total_ms']:.2f}" for n in MAIN)
                ok = all(v["pass"] for v in t.values()) and all(v["pass"] for v in cfg.get("graph", {}).values())
                print(line + f" | ok={ok}", flush=True)
                del x, ref
                torch.cuda.empty_cache()
        del layer, impls, by, ours, nosync, bdyn, k
        torch.cuda.empty_cache()

    os.makedirs(a.out, exist_ok=True)
    base = os.path.join(a.out, "moe_e2e_breakdown")
    with open(base + ".json", "w") as f:
        json.dump({"env": env, "config": {"E": E, "top_k": TOPK, "configs": CONFIGS, "zipf_s": a.zipf,
                                          "rounds": a.rounds, "iters": a.iters, "buckets": buckets, "scope": scope,
                                          "host_syncs": SYNCS, "main": MAIN, "order": ORDER},
                   "results": results}, f)
    import moe_e2e_report                                   # noqa: E402
    text = moe_e2e_report.write_all(base + ".json", a.out)
    print("\n" + text)
    print(f"wrote {base}.md, .csv, .json, moe_e2e_cudagraph.csv, moe_e2e_guard.csv")
    ok = all(v["pass"] for c in results for v in list(c["impl"].values()) + list(c.get("graph", {}).values()))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
